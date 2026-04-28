"""
nlp_engine.py  — Transformer-Based NLP Engine
===============================================
Pure spaCy + SentenceTransformer pipeline. No Claude fallback for parsing.

Pipeline:
  1. SentenceTransformer (all-MiniLM-L6-v2, 80 MB)
       → encodes query, cosine-similarity to per-intent exemplar centroids
       → intent + confidence score
  2. spaCy (en_core_web_trf → en_core_web_lg → en_core_web_sm fallback)
       + custom aviation EntityRuler injected BEFORE NER:
           CALLSIGN, ICAO24, SQUAWK, AIRCRAFT_TYPE, FLIGHT_PHASE, NATIONALITY
  3. Regex dep-parse slot filler
       → altitude, speed, vertical-rate, time-window, radius, coordinates
  4. Nationality → country resolution ("Russian" → "Russia")
  5. Populates ParsedQuery dataclass

Install:
    pip install spacy sentence-transformers scikit-learn
    python -m spacy download en_core_web_trf   # best (BERT-based)
    # OR: python -m spacy download en_core_web_lg
"""

from __future__ import annotations

import re
import json
import logging
import time
from dataclasses import dataclass, field, asdict
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# LAZY LOADERS
# ─────────────────────────────────────────────────────────────
_spacy_nlp   = None
_sent_model  = None


def _load_spacy():
    global _spacy_nlp
    if _spacy_nlp is not None:
        return _spacy_nlp
    import spacy, subprocess, sys
    for name in ["en_core_web_trf", "en_core_web_lg", "en_core_web_sm"]:
        try:
            _spacy_nlp = spacy.load(name)
            logger.info(f"spaCy loaded: {name}")
            break
        except OSError:
            try:
                subprocess.run(
                    [sys.executable, "-m", "spacy", "download", name],
                    check=True, capture_output=True, timeout=120,
                )
                _spacy_nlp = spacy.load(name)
                logger.info(f"spaCy downloaded+loaded: {name}")
                break
            except Exception:
                continue
    if _spacy_nlp is None:
        raise RuntimeError("No spaCy model could be loaded.")
    _inject_aviation_ruler(_spacy_nlp)
    return _spacy_nlp


def _load_sent_model():
    global _sent_model
    if _sent_model is not None:
        return _sent_model
    try:
        from sentence_transformers import SentenceTransformer
        _sent_model = SentenceTransformer("all-MiniLM-L6-v2")
        logger.info("SentenceTransformer: all-MiniLM-L6-v2 loaded")
    except ImportError:
        logger.warning("sentence-transformers not installed — using rule scorer fallback")
        _sent_model = False
    return _sent_model


# ─────────────────────────────────────────────────────────────
# DOMAIN DICTIONARIES
# ─────────────────────────────────────────────────────────────
NATIONALITY_MAP = {
    "russian":"Russia","american":"United States","us":"United States",
    "german":"Germany","french":"France","british":"United Kingdom",
    "uk":"United Kingdom","chinese":"China","indian":"India",
    "japanese":"Japan","korean":"South Korea","italian":"Italy",
    "spanish":"Spain","dutch":"Netherlands","turkish":"Turkey",
    "canadian":"Canada","australian":"Australia","brazilian":"Brazil",
    "polish":"Poland","swedish":"Sweden","norwegian":"Norway",
    "danish":"Denmark","swiss":"Switzerland","austrian":"Austria",
    "greek":"Greece","portuguese":"Portugal","romanian":"Romania",
    "hungarian":"Hungary","czech":"Czechia","ukrainian":"Ukraine",
    "emirati":"United Arab Emirates","uae":"United Arab Emirates",
    "saudi":"Saudi Arabia","iranian":"Iran","israeli":"Israel",
    "pakistani":"Pakistan","indonesian":"Indonesia","malaysian":"Malaysia",
    "thai":"Thailand","vietnamese":"Vietnam","filipino":"Philippines",
    "singaporean":"Singapore","mexican":"Mexico","argentinian":"Argentina",
    "colombian":"Colombia","chilean":"Chile","south african":"South Africa",
    "egyptian":"Egypt","nigerian":"Nigeria","kenyan":"Kenya",
}

AIRCRAFT_TYPE_ALIASES = {
    "airliner":"Commercial Airliner","commercial":"Commercial Airliner",
    "passenger jet":"Commercial Airliner","widebody":"Long-Haul / Wide-body",
    "wide-body":"Long-Haul / Wide-body","wide body":"Long-Haul / Wide-body",
    "long-haul":"Long-Haul / Wide-body","narrowbody":"Commercial Airliner",
    "cargo":"Cargo / Freighter","freighter":"Cargo / Freighter",
    "military":"Military / High-Performance","fighter":"Military / High-Performance",
    "helicopter":"Helicopter / Ultralight","chopper":"Helicopter / Ultralight",
    "rotorcraft":"Helicopter / Ultralight","helo":"Helicopter / Ultralight",
    "private":"Small / Private GA","general aviation":"Small / Private GA",
    "ga":"Small / Private GA","business jet":"Small / Private GA",
    "regional":"Regional Jet / Turboprop","turboprop":"Regional Jet / Turboprop",
    "commuter":"Regional Jet / Turboprop","ground":"Ground / Taxiing",
    "taxiing":"Ground / Taxiing",
}

PHASE_ALIASES = {
    "taking off":"TAKEOFF","takeoff":"TAKEOFF","departing":"TAKEOFF",
    "landing":"LANDING","approach":"LANDING","final approach":"LANDING",
    "descending":"DESCENDING","descent":"DESCENDING","coming down":"DESCENDING",
    "climbing":"CLIMBING","ascending":"CLIMBING","climb":"CLIMBING",
    "cruising":"CRUISE","cruise":"CRUISE","level flight":"CRUISE",
    "on the ground":"GROUND","ground":"GROUND","parked":"GROUND",
    "taxiing":"GROUND","low level":"LOW_LEVEL","low altitude":"LOW_LEVEL",
    "transition":"TRANSITION",
}

_REGION_MAP = {
    "europe":(54.0,15.0),"asia":(35.0,100.0),
    "north america":(40.0,-95.0),"south america":(-15.0,-60.0),
    "africa":(0.0,20.0),"middle east":(27.0,45.0),
    "pacific":(0.0,160.0),"oceania":(-25.0,135.0),"atlantic":(30.0,-35.0),
}


# ─────────────────────────────────────────────────────────────
# AVIATION ENTITY RULER
# ─────────────────────────────────────────────────────────────
def _inject_aviation_ruler(nlp):
    if "aviation_ruler" in nlp.pipe_names:
        return
    ruler = nlp.add_pipe("entity_ruler", name="aviation_ruler", before="ner")
    patterns = []

    # Callsign: 2-3 uppercase letters + 1-4 digits + optional letter
    patterns.append({"label":"CALLSIGN","pattern":[
        {"TEXT":{"REGEX":r"^[A-Z]{2,3}$"}},
        {"TEXT":{"REGEX":r"^\d{1,4}[A-Z]?$"}},
    ]})
    # ICAO24 hex
    patterns.append({"label":"ICAO24","pattern":[
        {"TEXT":{"REGEX":r"^[a-fA-F0-9]{6}$"}}
    ]})
    # Squawk codes
    for code in ("7700","7600","7500","7000"):
        patterns.append({"label":"SQUAWK","pattern":[
            {"LOWER":"squawk"},{"TEXT":code}
        ]})
    # Aircraft types
    for alias in AIRCRAFT_TYPE_ALIASES:
        patterns.append({"label":"AIRCRAFT_TYPE",
                          "pattern":[{"LOWER":t} for t in alias.split()]})
    # Flight phases
    for alias in PHASE_ALIASES:
        patterns.append({"label":"FLIGHT_PHASE",
                          "pattern":[{"LOWER":t} for t in alias.split()]})
    # Nationalities
    for nat in NATIONALITY_MAP:
        patterns.append({"label":"NATIONALITY",
                          "pattern":[{"LOWER":t} for t in nat.split()]})
    ruler.add_patterns(patterns)
    logger.debug(f"Aviation EntityRuler: {len(patterns)} patterns")


# ─────────────────────────────────────────────────────────────
# PARSED QUERY
# ─────────────────────────────────────────────────────────────
@dataclass
class ParsedQuery:
    raw_query: str = ""
    intent: str = "stats"
    intent_scores: dict = field(default_factory=dict)
    confidence: float = 0.0
    parse_method: str = "rules"

    countries: list = field(default_factory=list)
    callsigns: list = field(default_factory=list)
    icao24s:   list = field(default_factory=list)
    squawks:   list = field(default_factory=list)

    min_altitude_ft:   Optional[float] = None
    max_altitude_ft:   Optional[float] = None
    min_velocity_kmh:  Optional[float] = None
    max_velocity_kmh:  Optional[float] = None
    min_vertical_rate: Optional[float] = None
    max_vertical_rate: Optional[float] = None

    time_window_minutes: Optional[int]  = None
    on_ground:           Optional[bool] = None

    near_lat:    Optional[float] = None
    near_lon:    Optional[float] = None
    radius_km:   Optional[float] = None
    region_name: Optional[str]   = None

    top_n:               int  = 10
    cluster_filter:      Optional[str] = None
    phase_filter:        Optional[str] = None
    comparison_entities: list = field(default_factory=list)
    alert_conditions:    list = field(default_factory=list)
    route_filter:        Optional[str] = None   # country/airline for route mining

    viz_type: Optional[str] = None

    def to_dict(self): return asdict(self)

    def active_filters(self) -> list[str]:
        f = []
        if self.countries:        f.append(f"🌍 {', '.join(self.countries)}")
        if self.callsigns:        f.append(f"✈ {', '.join(self.callsigns)}")
        if self.min_altitude_ft:  f.append(f"⬆ alt ≥ {self.min_altitude_ft:.0f} ft")
        if self.max_altitude_ft:  f.append(f"⬇ alt ≤ {self.max_altitude_ft:.0f} ft")
        if self.min_velocity_kmh: f.append(f"⚡ spd ≥ {self.min_velocity_kmh:.0f} km/h")
        if self.max_velocity_kmh: f.append(f"🐢 spd ≤ {self.max_velocity_kmh:.0f} km/h")
        if self.on_ground is True:  f.append("🛬 on ground")
        if self.on_ground is False: f.append("🛫 airborne")
        if self.time_window_minutes: f.append(f"⏱ last {self.time_window_minutes} min")
        if self.phase_filter:     f.append(f"🔄 {self.phase_filter}")
        if self.cluster_filter:   f.append(f"🏷 {self.cluster_filter}")
        if self.squawks:          f.append(f"📡 squawk {', '.join(self.squawks)}")
        return f


# ─────────────────────────────────────────────────────────────
# NUMERIC CONSTRAINT EXTRACTOR
# ─────────────────────────────────────────────────────────────
_ALT_RE = re.compile(
    r'(?P<dir>above|below|over|under|higher than|lower than|at least|at most|'
    r'more than|less than|exceeding|beneath)?\s*'
    r'(?P<num>[\d,]+(?:\.\d+)?)\s*'
    r'(?P<unit>ft|feet|foot|m\b|meters?)',re.I)
_VEL_RE = re.compile(
    r'(?P<dir>above|below|over|under|faster than|slower than|at least|at most|'
    r'more than|less than|exceeding|reaching)?\s*'
    r'(?P<num>[\d,]+(?:\.\d+)?)\s*'
    r'(?P<unit>km/?h|kmh|knots?|kts?|mph|mach\s*[\d.]+)',re.I)
_VR_RE  = re.compile(
    r'(?:vertical rate|climb rate|descent rate|vsi)[^\d]*'
    r'(?P<num>[\d.]+)\s*(?P<unit>m/?s|fpm|ft/?min)',re.I)
_TIME_WIN_RE = re.compile(
    r'(?:last|past|in the last|within|over the last)\s+'
    r'(?P<n>\d+)\s+(?P<unit>minute|hour|day)s?',re.I)
_TOP_N_RE = re.compile(
    r'\btop\s+(?P<n>\d+)\b|\b(?P<n2>\d+)\s+(?:worst|best|most|highest|anomalous)',re.I)
_RADIUS_RE = re.compile(
    r'(?P<n>\d+(?:\.\d+)?)\s*(?P<unit>km|kilometers?|miles?|nm|nautical miles?)',re.I)
_COORD_RE = re.compile(
    r'(?P<lat>-?\d{1,2}(?:\.\d+)?)\s*[°,]\s*(?P<lon>-?\d{1,3}(?:\.\d+)?)',re.I)


def _upper_dir(d): return d is None or d.lower() in {
    "above","over","higher than","at least","more than","exceeding"}


def _extract_numeric(text: str) -> dict:
    out = {}
    for m in _ALT_RE.finditer(text):
        num = float(m.group("num").replace(",",""))
        unit= m.group("unit").lower()
        if unit in ("m","meter","meters"): num *= 3.28084
        key = "min_altitude_ft" if _upper_dir(m.group("dir")) else "max_altitude_ft"
        out[key] = num
    for m in _VEL_RE.finditer(text):
        num = float(m.group("num").replace(",",""))
        u   = m.group("unit").lower()
        if "knot" in u or "kt" in u: num *= 1.852
        elif "mph" in u: num *= 1.60934
        elif "mach" in u:
            mn = re.search(r"[\d.]+",u)
            num = float(mn.group())*1234.8 if mn else num*1234.8
        key = "min_velocity_kmh" if _upper_dir(m.group("dir")) else "max_velocity_kmh"
        out[key] = num
    m = _VR_RE.search(text)
    if m:
        val = float(m.group("num"))
        if "fpm" in m.group("unit").lower() or "ft" in m.group("unit").lower():
            val *= 0.00508
        out["min_vertical_rate"] = val
    m = _TIME_WIN_RE.search(text)
    if m:
        n,u = int(m.group("n")), m.group("unit").lower()
        out["time_window_minutes"] = n*(1 if "minute" in u else 60 if "hour" in u else 1440)
    m = _TOP_N_RE.search(text)
    if m: out["top_n"] = int(m.group("n") or m.group("n2"))
    m = _RADIUS_RE.search(text)
    if m:
        val=float(m.group("n")); u=m.group("unit").lower()
        if "mile" in u: val*=1.60934
        elif "nm" in u or "nautical" in u: val*=1.852
        out["radius_km"]=val
    m = _COORD_RE.search(text)
    if m:
        out["near_lat"]=float(m.group("lat"))
        out["near_lon"]=float(m.group("lon"))
    return out


# ─────────────────────────────────────────────────────────────
# INTENT CLASSIFICATION — SENTENCE TRANSFORMER
# ─────────────────────────────────────────────────────────────
INTENT_EXEMPLARS = {
    "anomaly":[
        "which planes are behaving unusually","detect anomalies in the fleet",
        "flag suspicious aircraft","find dangerous flights",
        "show irregular flight behavior","emergency squawk 7700",
        "anything unsafe or abnormal","outliers in speed or altitude",
        "which aircraft look wrong right now","strange behavior detected",
    ],
    "trajectory":[
        "where is this plane heading","predict the trajectory of flight",
        "where will this aircraft be in 10 minutes","show me the flight path",
        "extrapolate current heading","destination prediction",
        "where are planes going","next position forecast",
    ],
    "route_mining":[
        "what routes are most common","which airline flies this route",
        "show me flight patterns","route analysis for aircraft",
        "common flight corridors","airline route patterns",
        "which flights repeat the same path","busiest routes right now",
        "flight corridor analysis","origin destination pairs",
    ],
    "alert":[
        "alert me when a plane exceeds altitude","notify me of emergencies",
        "set a threshold for speed","watch for squawk 7700",
        "trigger alarm for dangerous conditions","monitor for real-time warnings",
        "flag any planes breaking limits","real time alert setup",
    ],
    "phase":[
        "what phase are these flights in","show me all landing aircraft",
        "which planes are taking off","find cruising aircraft",
        "how many flights are climbing","aircraft in descent phase",
    ],
    "country_risk":[
        "which countries have unusual fleet behavior","country risk assessment",
        "most dangerous nations","fleet anomaly by country",
    ],
    "cluster":[
        "what types of aircraft are flying","show me cargo planes",
        "breakdown of aircraft categories","military planes in the air",
        "how many helicopters","private jets versus commercial",
    ],
    "comparison":[
        "compare Germany versus France","difference between US and UK fleet",
        "how does Russia compare to China","side by side fleet statistics",
    ],
    "specific_flight":[
        "where is flight BAW123","find aircraft with ICAO 3c6444",
        "tell me about this specific plane","look up callsign UAL456",
        "status of this flight","details about callsign",
    ],
    "stats":[
        "how many planes are airborne","total aircraft count",
        "average speed of the fleet","summary of current flights",
        "overall statistics","overview of traffic",
    ],
}

_EXEMPLAR_EMBS: Optional[dict] = None


def _build_exemplar_embeddings(model) -> dict:
    global _EXEMPLAR_EMBS
    if _EXEMPLAR_EMBS: return _EXEMPLAR_EMBS
    _EXEMPLAR_EMBS = {}
    for intent, examples in INTENT_EXEMPLARS.items():
        embs = model.encode(examples, convert_to_numpy=True, show_progress_bar=False)
        _EXEMPLAR_EMBS[intent] = embs.mean(axis=0)
    logger.info("Intent exemplar centroids computed.")
    return _EXEMPLAR_EMBS


def _classify_transformer(query: str) -> tuple[str,float,dict]:
    from sklearn.metrics.pairwise import cosine_similarity
    model     = _load_sent_model()
    centroids = _build_exemplar_embeddings(model)
    q_emb     = model.encode([query], convert_to_numpy=True, show_progress_bar=False)
    scores    = {i: float(cosine_similarity(q_emb, c.reshape(1,-1))[0][0])
                 for i, c in centroids.items()}
    best      = max(scores, key=scores.get)
    vals      = np.array(list(scores.values()))
    softmax   = np.exp(vals-vals.max()) / np.exp(vals-vals.max()).sum()
    sm_map    = dict(zip(scores.keys(), softmax.tolist()))
    return best, round(float(sm_map[best]),3), {k:round(v,4) for k,v in scores.items()}


def _classify_rules(query: str) -> tuple[str,float,dict]:
    q = query.lower()
    rules = {
        "anomaly":     ["anomal","weird","unusual","dangerous","suspicious",
                        "irregular","abnormal","emergency","squawk 7","mayday","wrong"],
        "trajectory":  ["trajectory","where.*going","heading to","destination",
                        "predict","flight path","where will","next position"],
        "route_mining":["route","corridor","pattern","airline","frequent","common",
                        "repeat","busiest route","between.*and","origin.*dest"],
        "alert":       ["alert","alarm","notify","threshold","trigger","warn",
                        "when.*exceed","monitor","flag.*when"],
        "phase":       ["phase","takeoff","landing","cruise","climb",
                        "descend","ground","low level"],
        "country_risk":["risk","risky","country","countries","fleet","worst","safest"],
        "cluster":     ["type","kind","cluster","cargo","military","helicopter",
                        "private","regional","commercial","airliner"],
        "comparison":  ["compare","vs","versus","difference","between","both"],
        "specific_flight":["find","where is","look up","callsign","icao",
                           "tell me about","details"],
        "stats":       ["how many","count","total","average","summary",
                        "overview","statistics","stats"],
    }
    scores = {}
    for intent, kws in rules.items():
        hit = sum(1 for kw in kws if re.search(r'\b'+re.escape(kw)+r'\b', q))
        if hit: scores[intent] = hit
    if not scores: return "stats", 0.3, {}
    total = sum(scores.values())
    norm  = {k: round(v/total,4) for k,v in scores.items()}
    best  = max(norm, key=norm.get)
    return best, norm[best], norm


# ─────────────────────────────────────────────────────────────
# SPACY ENTITY EXTRACTION
# ─────────────────────────────────────────────────────────────
def _extract_entities(query: str, known_countries: list) -> dict:
    nlp   = _load_spacy()
    doc   = nlp(query)
    q_low = query.lower()

    out = {
        "countries":[],"callsigns":[],"icao24s":[],"squawks":[],
        "on_ground":None,"cluster_filter":None,"phase_filter":None,
        "region_name":None,"near_lat":None,"near_lon":None,
        "comparison_entities":[],"viz_type":None,
        "alert_conditions":[],"route_filter":None,
    }

    for ent in doc.ents:
        label, text = ent.label_, ent.text.strip()
        if label == "CALLSIGN":
            out["callsigns"].append(text.upper())
        elif label == "ICAO24":
            out["icao24s"].append(text.lower())
        elif label == "SQUAWK":
            code = re.search(r"\d{4}", text)
            if code: out["squawks"].append(code.group())
        elif label == "AIRCRAFT_TYPE":
            out["cluster_filter"] = AIRCRAFT_TYPE_ALIASES.get(text.lower(), text)
        elif label == "FLIGHT_PHASE":
            out["phase_filter"] = PHASE_ALIASES.get(text.lower(), text.upper())
        elif label == "NATIONALITY":
            c = NATIONALITY_MAP.get(text.lower())
            if c and c not in out["countries"]: out["countries"].append(c)
        elif label in ("GPE","LOC"):
            matched = next((c for c in known_countries
                            if c.lower() == text.lower()), None)
            if matched and matched not in out["countries"]:
                out["countries"].append(matched)

    # Safety net: known countries substring match
    for c in known_countries:
        if c not in out["countries"] and re.search(r'\b'+re.escape(c)+r'\b', query, re.I):
            out["countries"].append(c)

    # Nationality words missed by ruler
    for nat, country in NATIONALITY_MAP.items():
        if country not in out["countries"] and re.search(r'\b'+re.escape(nat)+r'\b', q_low):
            out["countries"].append(country)

    # On-ground / airborne
    if re.search(r'\b(on\s+ground|taxiing|parked|landed|stationary)\b', q_low):
        out["on_ground"] = True
    elif re.search(r'\b(airborne|in\s+(the\s+)?air|flying|aloft)\b', q_low):
        out["on_ground"] = False

    # Region
    for region,(lat,lon) in _REGION_MAP.items():
        if region in q_low:
            out["region_name"] = region.title()
            out["near_lat"] = lat; out["near_lon"] = lon
            break

    # Viz hint
    if "heatmap" in q_low or "heat map" in q_low or "density" in q_low:
        out["viz_type"] = "heatmap"
    elif re.search(r'\b(map|plot)\b', q_low): out["viz_type"] = "map"
    elif re.search(r'\b(chart|bar|graph)\b', q_low): out["viz_type"] = "bar"
    elif "timeline" in q_low or "over time" in q_low: out["viz_type"] = "timeline"

    # Comparison
    cm = re.search(r'(.+?)\s+(?:vs?\.?|versus|compared?\s+(?:to|with))\s+(.+)', q_low)
    if cm:
        out["comparison_entities"] = [cm.group(1).strip().title(),
                                       cm.group(2).strip().split()[0].title()]

    # Alert conditions
    for pat, fmt in [
        (r'(altitude|alt)\s*(?:above|exceeds?|>)\s*([\d,]+)\s*(?:ft|feet)?',
         lambda m: f"altitude>{m.group(2).replace(',','')}ft"),
        (r'speed\s*(?:above|exceeds?|>)\s*([\d,]+)\s*(?:km/?h)?',
         lambda m: f"speed>{m.group(1)}kmh"),
        (r'squawk\s*(7[0-9]{3})',
         lambda m: f"squawk={m.group(1)}"),
    ]:
        for m in re.finditer(pat, q_low):
            out["alert_conditions"].append(fmt(m))

    # Route filter: country or airline for route mining
    if out["countries"]:
        out["route_filter"] = out["countries"][0]

    return out


# ─────────────────────────────────────────────────────────────
# MAIN PARSE FUNCTION
# ─────────────────────────────────────────────────────────────
def parse_query(query: str, known_countries: Optional[list] = None) -> ParsedQuery:
    t0 = time.perf_counter()
    known_countries = known_countries or []
    pq = ParsedQuery(raw_query=query)

    # 1. Intent
    model = _load_sent_model()
    if model:
        intent, conf, scores = _classify_transformer(query)
        pq.parse_method = "transformer"
    else:
        intent, conf, scores = _classify_rules(query)
        pq.parse_method = "rules"
    pq.intent = intent; pq.confidence = conf; pq.intent_scores = scores

    # 2. spaCy entities
    ents = _extract_entities(query, known_countries)
    for k, v in ents.items():
        if hasattr(pq, k): setattr(pq, k, v)

    # 3. Numeric constraints
    nums = _extract_numeric(query)
    for k, v in nums.items():
        if hasattr(pq, k): setattr(pq, k, v)

    ms = round((time.perf_counter()-t0)*1000, 1)
    logger.debug(f"parse_query intent={pq.intent} conf={pq.confidence:.2f} "
                 f"method={pq.parse_method} ({ms}ms)")
    return pq


# ─────────────────────────────────────────────────────────────
# NARRATION PROMPT
# ─────────────────────────────────────────────────────────────
def build_narration_prompt(pq: ParsedQuery, ml_result: dict) -> str:
    filters = "; ".join(pq.active_filters()) or "none"
    result  = json.dumps(ml_result, indent=2, default=str)[:4000]
    return f"""You are a flight intelligence analyst. User asked:
"{pq.raw_query}"

NLP: intent={pq.intent} (conf {pq.confidence:.0%}, {pq.parse_method})
Active filters: {filters}

Analytics result:
{result}

Write a 4-7 sentence analyst briefing:
- Answer directly with specific numbers
- Highlight the single most critical finding
- Flag anything urgent
- Mention any filters applied
- Tone: confident, factual, like a real air traffic intelligence officer
- Synthesise — do NOT list all raw data
"""

__all__ = ["parse_query", "ParsedQuery", "build_narration_prompt"]