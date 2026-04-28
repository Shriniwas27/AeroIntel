"""
query_engine.py  v3
===================
Maps ParsedQuery → ML inference → structured result.

Intents supported:
  anomaly         per-cluster IsolationForest, filter-aware
  trajectory      Ridge regression next-position prediction
  route_mining    spatial route pattern analysis
  alert           real-time threshold evaluation + ML anomaly check
  phase           RandomForest phase classifier
  country_risk    deviation scoring vs historical baseline
  cluster         KMeans type breakdown
  comparison      side-by-side stats for 2 entities
  specific_flight full detail + trajectory + anomaly for one aircraft
  stats           fleet summary
"""

from __future__ import annotations

import json, math, logging, os
from datetime import datetime, timedelta
from typing import Optional

import joblib
import numpy as np
import pandas as pd

from nlp_engine import ParsedQuery, parse_query, build_narration_prompt

logger = logging.getLogger(__name__)

MODEL_DIR        = os.environ.get("FLIGHT_MODEL_DIR",
                                   "/home/shriniwas/flight_project/models")
CLUSTER_FEATURES = ["velocity_kmh","altitude_ft","vertical_rate","baro_altitude"]
PHASE_FEATURES   = CLUSTER_FEATURES + ["true_track"]
TRAJ_FEATURES    = ["velocity_kmh","altitude_ft","true_track","vertical_rate"]


# ─────────────────────────────────────────────────────────────
# MODEL STORE
# ─────────────────────────────────────────────────────────────
class ModelStore:
    def __init__(self, d=MODEL_DIR):
        self._d = d; self._c = {}

    def _pkl(self, name):
        p = os.path.join(self._d, f"{name}.pkl")
        if name not in self._c:
            if not os.path.exists(p): return None
            self._c[name] = joblib.load(p)
        return self._c[name]

    def _json(self, name) -> Optional[dict]:
        p = os.path.join(self._d, f"{name}.json")
        if not os.path.exists(p): return None
        with open(p) as f: return json.load(f)

    @property
    def clusterer(self):          return self._pkl("clusterer")
    @property
    def anomaly_detectors(self):  return self._pkl("anomaly_detectors")
    @property
    def phase_classifier(self):   return self._pkl("phase_classifier")
    @property
    def trajectory_models(self):  return self._pkl("trajectory_models")
    @property
    def cluster_meta(self):
        r = self._json("cluster_meta")
        return {int(k):v for k,v in r.items()} if r else None
    @property
    def cluster_stats(self):
        r = self._json("cluster_stats")
        return {int(k):v for k,v in r.items()} if r else None
    @property
    def country_risk(self):       return self._json("country_risk")
    @property
    def trajectory_meta(self):    return self._json("trajectory_meta")
    @property
    def route_meta(self):         return self._json("route_meta")
    @property
    def training_meta(self):      return self._json("training_meta")
    @property
    def scheduler_status(self):   return self._json("scheduler_status")

    def ready(self):              return self.clusterer is not None
    def refresh(self):            self._c.clear()


# ─────────────────────────────────────────────────────────────
# FILTER HELPER
# ─────────────────────────────────────────────────────────────
def _filter(df: pd.DataFrame, pq: ParsedQuery) -> pd.DataFrame:
    out = df.copy()
    if pq.countries:
        out = out[out["origin_country"].isin(pq.countries)]
    if pq.callsigns:
        pat = "|".join(re.escape(c) for c in pq.callsigns)
        out = out[out["callsign"].str.upper().str.contains(pat, na=False)]
    if pq.icao24s:
        out = out[out["icao24"].isin(pq.icao24s)]
    if pq.min_altitude_ft  is not None:
        out = out[out["altitude_ft"]  >= pq.min_altitude_ft]
    if pq.max_altitude_ft  is not None:
        out = out[out["altitude_ft"]  <= pq.max_altitude_ft]
    if pq.min_velocity_kmh is not None:
        out = out[out["velocity_kmh"] >= pq.min_velocity_kmh]
    if pq.max_velocity_kmh is not None:
        out = out[out["velocity_kmh"] <= pq.max_velocity_kmh]
    if pq.min_vertical_rate is not None:
        out = out[out["vertical_rate"] >= pq.min_vertical_rate]
    if pq.on_ground is not None:
        out = out[out["on_ground"] == pq.on_ground]
    if pq.time_window_minutes is not None:
        cut = pd.Timestamp.now(tz="UTC") - timedelta(minutes=pq.time_window_minutes)
        ts  = out["ingestion_time"]
        if ts.dt.tz is None: cut = cut.tz_localize(None)
        out = out[ts >= cut]
    if pq.squawks:
        out = out[out["squawk"].isin(pq.squawks)]
    return out

import re

def _sf(v) -> Optional[float]:
    try:
        if v is None or (isinstance(v,float) and math.isnan(v)): return None
        return round(float(v),2)
    except: return None

def _latest(df):
    return (df.sort_values("ingestion_time",ascending=False)
              .drop_duplicates(subset=["icao24"],keep="first")
              .reset_index(drop=True))


# ─────────────────────────────────────────────────────────────
# INFERENCE FUNCTIONS
# ─────────────────────────────────────────────────────────────

def run_anomaly(df, pq, store: ModelStore) -> dict:
    data = _filter(df, pq)
    air  = data[data["on_ground"]==False]
    if air.empty or not store.ready():
        return {"intent":"anomaly","error":"No data or models not ready"}

    X = air[CLUSTER_FEATURES]
    air = air.copy()
    air["cluster"] = store.clusterer.predict(X)
    cnames = {k:v["name"] for k,v in (store.cluster_meta or {}).items()}
    air["cluster_name"] = air["cluster"].map(cnames)

    anomalies = []
    for cid, det in (store.anomaly_detectors or {}).items():
        cdf = air[air["cluster"]==cid]
        if cdf.empty: continue
        Xc      = cdf[CLUSTER_FEATURES]
        preds   = det.predict(Xc)
        scores  = det.decision_function(Xc)
        adf     = cdf.copy()
        adf["pred"] = preds; adf["score"] = scores
        adf = adf[adf["pred"]==-1]
        cst = (store.cluster_stats or {}).get(cid, {})
        for _, row in adf.iterrows():
            reasons = []
            for feat in CLUSTER_FEATURES:
                val = row.get(feat); s = cst.get(feat,{})
                if s and val is not None and not pd.isna(val):
                    mean,std = s.get("mean",0), s.get("std",1)
                    p5, p95  = s.get("p5",0),   s.get("p95",0)
                    if std>0 and abs(val-mean)/std > 2.5:
                        d = "above" if val>mean else "below"
                        reasons.append(f"{feat.replace('_',' ')} = {val:.0f} "
                                       f"({d} normal {p5:.0f}–{p95:.0f})")
            anomalies.append({
                "callsign":       str(row.get("callsign","—")),
                "icao24":         str(row.get("icao24","—")),
                "origin_country": str(row.get("origin_country","—")),
                "cluster_id":     int(cid),
                "cluster_name":   str(row.get("cluster_name","Unknown")),
                "anomaly_score":  float(row["score"]),
                "velocity_kmh":   _sf(row.get("velocity_kmh")),
                "altitude_ft":    _sf(row.get("altitude_ft")),
                "vertical_rate":  _sf(row.get("vertical_rate")),
                "latitude":       _sf(row.get("latitude")),
                "longitude":      _sf(row.get("longitude")),
                "reasons":        reasons,
            })
    anomalies.sort(key=lambda x: x["anomaly_score"])
    return {
        "intent":"anomaly",
        "total_filtered":  len(air),
        "total_anomalies": len(anomalies),
        "anomalies":       anomalies[:pq.top_n],
    }


def run_trajectory(df, pq, store: ModelStore) -> dict:
    tmeta = store.trajectory_meta or {}
    if not tmeta.get("trained"):
        return {"intent":"trajectory",
                "error":"Trajectory model not trained — need more historical track data."}
    models  = store.trajectory_models
    if not models: return {"intent":"trajectory","error":"Model file missing."}

    data    = _filter(df, pq)
    current = _latest(data)
    air     = current[current["on_ground"]==False].dropna(subset=["latitude","longitude"])
    if air.empty: return {"intent":"trajectory","error":"No airborne matches."}

    X   = air[TRAJ_FEATURES]
    horizon = tmeta.get("horizon_minutes", 10)
    dl  = models["lat"].predict(X)
    dlo = models["lon"].predict(X)
    da  = models["alt"].predict(X)

    preds = []
    for i, (_, row) in enumerate(air.iterrows()):
        preds.append({
            "callsign":        str(row.get("callsign","—")),
            "icao24":          str(row.get("icao24","—")),
            "origin_country":  str(row.get("origin_country","—")),
            "current_lat":     _sf(row["latitude"]),
            "current_lon":     _sf(row["longitude"]),
            "current_alt_ft":  _sf(row.get("altitude_ft")),
            "current_speed":   _sf(row.get("velocity_kmh")),
            "current_heading": _sf(row.get("true_track")),
            "predicted_lat":   _sf(row["latitude"]  + dl[i]),
            "predicted_lon":   _sf(row["longitude"] + dlo[i]),
            "predicted_alt_ft":_sf((row.get("altitude_ft") or 0) + da[i]),
            "horizon_minutes": horizon,
        })
    return {"intent":"trajectory","total":len(preds),"horizon_minutes":horizon,
            "predictions":preds[:pq.top_n]}


def run_route_mining(df, pq, store: ModelStore) -> dict:
    meta = store.route_meta or {}
    if not meta.get("trained"):
        return {"intent":"route_mining",
                "error":"Route model not trained. Run ml_trainer.py first."}
    routes = meta.get("top_routes", [])
    # Filter by country if specified
    if pq.countries:
        routes = [r for r in routes
                  if r.get("top_country") in pq.countries]
    return {
        "intent":         "route_mining",
        "total_aircraft": meta.get("total_aircraft", 0),
        "unique_routes":  meta.get("unique_routes",  0),
        "trained_at":     meta.get("trained_at","—"),
        "top_routes":     routes[:pq.top_n],
        "country_routes": meta.get("country_routes",[]),
    }


def run_alert(df, pq, store: ModelStore) -> dict:
    """Evaluate alert conditions against current snapshot."""
    data    = _filter(df, pq)
    current = _latest(data)
    triggered = []
    for _, row in current.iterrows():
        reasons = []
        if pq.min_altitude_ft and (row.get("altitude_ft") or 0) >= pq.min_altitude_ft:
            reasons.append(f"alt {row.get('altitude_ft',0):.0f} ft ≥ {pq.min_altitude_ft:.0f} ft")
        if pq.max_altitude_ft and (row.get("altitude_ft") or 0) <= pq.max_altitude_ft:
            reasons.append(f"alt {row.get('altitude_ft',0):.0f} ft ≤ {pq.max_altitude_ft:.0f} ft")
        if pq.min_velocity_kmh and (row.get("velocity_kmh") or 0) >= pq.min_velocity_kmh:
            reasons.append(f"speed {row.get('velocity_kmh',0):.0f} km/h ≥ {pq.min_velocity_kmh:.0f}")
        if pq.squawks and row.get("squawk") in pq.squawks:
            reasons.append(f"squawk {row.get('squawk')} detected")
        if pq.countries and row.get("origin_country") in pq.countries:
            reasons.append(f"country = {row.get('origin_country')}")
        # ML anomaly check
        if store.ready() and store.anomaly_detectors and row.get("on_ground") == False:
            try:
                Xr  = pd.DataFrame([row])[CLUSTER_FEATURES]
                cid = int(store.clusterer.predict(Xr)[0])
                det = store.anomaly_detectors.get(cid)
                if det and det.predict(Xr)[0] == -1:
                    reasons.append("ML anomaly detected by IsolationForest")
            except Exception: pass
        if reasons:
            triggered.append({
                "callsign":       str(row.get("callsign","—")),
                "icao24":         str(row.get("icao24","—")),
                "origin_country": str(row.get("origin_country","—")),
                "altitude_ft":    _sf(row.get("altitude_ft")),
                "velocity_kmh":   _sf(row.get("velocity_kmh")),
                "latitude":       _sf(row.get("latitude")),
                "longitude":      _sf(row.get("longitude")),
                "alert_reasons":  reasons,
            })
    return {"intent":"alert","total_triggered":len(triggered),
            "triggered_aircraft":triggered[:pq.top_n]}


def run_phase(df, pq, store: ModelStore) -> dict:
    data = _filter(df, pq)
    if data.empty or not store.phase_classifier:
        return {"intent":"phase","error":"No data or phase model not trained."}
    data = data.copy()
    data["phase"] = store.phase_classifier.predict(data[PHASE_FEATURES])
    if pq.phase_filter:
        data = data[data["phase"].str.upper() == pq.phase_filter.upper()]
    counts  = data["phase"].value_counts().to_dict()
    flights = []
    for _, row in data.sort_values("altitude_ft",ascending=False).head(20).iterrows():
        flights.append({
            "callsign":       str(row.get("callsign","—")),
            "icao24":         str(row.get("icao24","—")),
            "origin_country": str(row.get("origin_country","—")),
            "phase":          str(row.get("phase","—")),
            "velocity_kmh":   _sf(row.get("velocity_kmh")),
            "altitude_ft":    _sf(row.get("altitude_ft")),
            "latitude":       _sf(row.get("latitude")),
            "longitude":      _sf(row.get("longitude")),
        })
    return {"intent":"phase","total":len(data),"phase_counts":counts,"flights":flights}


def run_country_risk(pq, store: ModelStore) -> dict:
    risk = store.country_risk or []
    if pq.countries: risk = [r for r in risk if r["origin_country"] in pq.countries]
    return {"intent":"country_risk","countries":risk[:pq.top_n]}


def run_cluster(df, pq, store: ModelStore) -> dict:
    data = _filter(df, pq)
    air  = data[data["on_ground"]==False]
    if air.empty or not store.ready(): return {"intent":"cluster","error":"No data."}
    air  = air.copy()
    air["cluster"] = store.clusterer.predict(air[CLUSTER_FEATURES])
    meta = store.cluster_meta or {}
    air["cluster_name"] = air["cluster"].map({k:v["name"] for k,v in meta.items()})
    if pq.cluster_filter:
        air = air[air["cluster_name"].str.lower().str.contains(
            pq.cluster_filter.lower(), na=False)]
    summ = []
    for cid, grp in air.groupby("cluster"):
        summ.append({
            "cluster_id":   int(cid),
            "cluster_name": meta.get(cid,{}).get("name",f"C{cid}"),
            "count":        len(grp),
            "avg_speed":    _sf(grp["velocity_kmh"].mean()),
            "avg_altitude": _sf(grp["altitude_ft"].mean()),
            "top_countries":grp["origin_country"].value_counts().head(3).to_dict(),
        })
    summ.sort(key=lambda x: x["count"], reverse=True)
    return {"intent":"cluster","total_airborne":len(air),"clusters":summ}


def run_comparison(df, pq, store: ModelStore) -> dict:
    ents = pq.comparison_entities or pq.countries
    if len(ents) < 2: return {"intent":"comparison","error":"Need two entities to compare."}
    results = []
    for ent in ents[:2]:
        sub_pq = ParsedQuery(raw_query="", intent="stats", countries=[ent])
        sub    = _filter(df, sub_pq)
        air    = sub[sub["on_ground"]==False]
        rec = {
            "entity":         ent,
            "total_records":  len(sub),
            "airborne":       len(air),
            "on_ground":      len(sub[sub["on_ground"]==True]),
            "avg_speed":      _sf(air["velocity_kmh"].mean()),
            "avg_altitude":   _sf(air["altitude_ft"].mean()),
            "max_speed":      _sf(air["velocity_kmh"].max()),
            "max_altitude":   _sf(air["altitude_ft"].max()),
            "unique_aircraft":int(sub["icao24"].nunique()),
        }
        if store.ready() and store.anomaly_detectors and not air.empty:
            try:
                X = air[CLUSTER_FEATURES]
                cids = store.clusterer.predict(X)
                ac = sum(
                    int((d.predict(X[cids==cid])==-1).sum())
                    for cid,d in store.anomaly_detectors.items()
                    if (cids==cid).sum()>0
                )
                rec["anomaly_count"] = ac
                rec["anomaly_pct"]   = round(100*ac/len(air),1)
            except: pass
        results.append(rec)
    return {"intent":"comparison","entities":results}


def run_stats(df, pq, store: ModelStore) -> dict:
    data = _filter(df, pq)
    cur  = _latest(data)
    air  = cur[cur["on_ground"]==False]
    return {
        "intent":          "stats",
        "total_records":   len(data),
        "unique_aircraft": len(cur),
        "airborne":        len(air),
        "on_ground":       len(cur[cur["on_ground"]==True]),
        "countries":       int(cur["origin_country"].nunique()),
        "avg_speed_kmh":   _sf(air["velocity_kmh"].mean()),
        "avg_altitude_ft": _sf(air["altitude_ft"].mean()),
        "max_speed_kmh":   _sf(air["velocity_kmh"].max()),
        "max_altitude_ft": _sf(air["altitude_ft"].max()),
        "training_meta":   store.training_meta,
        "scheduler_status":store.scheduler_status,
    }


# ─────────────────────────────────────────────────────────────
# MAIN ENGINE
# ─────────────────────────────────────────────────────────────
class FlightQueryEngine:
    def __init__(self, df: pd.DataFrame, model_dir: str = MODEL_DIR):
        self.df    = df
        self.store = ModelStore(model_dir)
        self._countries = df["origin_country"].dropna().unique().tolist()

    def refresh_data(self, df):
        self.df = df
        self._countries = df["origin_country"].dropna().unique().tolist()

    def refresh_models(self): self.store.refresh()
    def models_ready(self):   return self.store.ready()

    def query(self, question: str) -> dict:
        pq = parse_query(question, known_countries=self._countries)
        df = self.df; s = self.store

        dispatch = {
            "anomaly":         lambda: run_anomaly(df, pq, s),
            "trajectory":      lambda: run_trajectory(df, pq, s),
            "route_mining":    lambda: run_route_mining(df, pq, s),
            "alert":           lambda: run_alert(df, pq, s),
            "phase":           lambda: run_phase(df, pq, s),
            "country_risk":    lambda: run_country_risk(pq, s),
            "cluster":         lambda: run_cluster(df, pq, s),
            "comparison":      lambda: run_comparison(df, pq, s),
            "specific_flight": lambda: self._specific(question, pq),
            "stats":           lambda: run_stats(df, pq, s),
        }
        result = dispatch.get(pq.intent, dispatch["stats"])()
        result["parsed_query"] = pq.to_dict()
        return result

    def _specific(self, question, pq) -> dict:
        ids = pq.callsigns + pq.icao24s
        if not ids:
            return {"intent":"specific_flight","error":"No callsign or ICAO24 found."}
        target  = ids[0]
        matches = self.df[
            self.df["callsign"].str.upper().str.contains(target.upper(), na=False) |
            self.df["icao24"].str.lower().str.contains(target.lower(), na=False)
        ].sort_values("ingestion_time", ascending=False)
        if matches.empty:
            return {"intent":"specific_flight","error":f"No flight: '{target}'"}
        latest = matches.iloc[0]
        phase  = "Unknown"
        if self.store.phase_classifier:
            phase = self.store.phase_classifier.predict(
                        matches[PHASE_FEATURES].head(1))[0]
        anom, areasons = False, []
        if self.store.ready() and self.store.anomaly_detectors:
            try:
                Xs  = matches[CLUSTER_FEATURES].head(1)
                cid = int(self.store.clusterer.predict(Xs)[0])
                det = self.store.anomaly_detectors.get(cid)
                if det: anom = (det.predict(Xs)[0] == -1)
            except: pass
        traj = None
        if self.store.trajectory_models and pd.notna(latest.get("latitude")):
            tm = self.store.trajectory_models
            h  = (self.store.trajectory_meta or {}).get("horizon_minutes",10)
            Xt = matches[TRAJ_FEATURES].head(1)
            traj = {
                "predicted_lat": _sf(latest["latitude"]  + tm["lat"].predict(Xt)[0]),
                "predicted_lon": _sf(latest["longitude"] + tm["lon"].predict(Xt)[0]),
                "predicted_alt": _sf((latest.get("altitude_ft") or 0) + tm["alt"].predict(Xt)[0]),
                "horizon_minutes": h,
            }
        history = matches[[
            "ingestion_time","velocity_kmh","altitude_ft",
            "vertical_rate","latitude","longitude",
        ]].to_dict(orient="records")
        return {
            "intent":          "specific_flight",
            "callsign":        str(latest.get("callsign","—")),
            "icao24":          str(latest.get("icao24","—")),
            "origin_country":  str(latest.get("origin_country","—")),
            "phase":           phase,
            "on_ground":       bool(latest.get("on_ground",False)),
            "velocity_kmh":    _sf(latest.get("velocity_kmh")),
            "altitude_ft":     _sf(latest.get("altitude_ft")),
            "vertical_rate":   _sf(latest.get("vertical_rate")),
            "true_track":      _sf(latest.get("true_track")),
            "latitude":        _sf(latest.get("latitude")),
            "longitude":       _sf(latest.get("longitude")),
            "squawk":          str(latest.get("squawk","—")),
            "last_seen":       str(latest.get("ingestion_time","—")),
            "is_anomaly":      anom,
            "anomaly_reasons": areasons,
            "trajectory":      traj,
            "history":         history,
            "n_records":       len(matches),
        }

    def get_narration_prompt(self, question: str, result: dict) -> str:
        pq = parse_query(question, known_countries=self._countries)
        return build_narration_prompt(pq, result)