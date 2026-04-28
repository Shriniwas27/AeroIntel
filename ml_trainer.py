"""
ml_trainer.py  v3 — Time-Based Automated Training + Extended Analytics
=======================================================================
What's new:
  • TimeBasedScheduler — runs in a daemon thread, retrains every
    RETRAIN_INTERVAL_MINUTES (default 30). Configurable from config.py or env.
  • Improved KMeans — auto-selects K via silhouette (4-9), saves best K
  • Improved Isolation Forest — adaptive contamination per cluster
  • NEW: Trajectory Predictor — Ridge regression on (t → t+H) track pairs
  • NEW: Route Pattern Miner — finds common origin→destination patterns
    using DBSCAN spatial clustering on takeoff/landing zones
  • All models versioned (.bak kept before overwrite)
  • Scheduler writes status JSON every cycle for dashboard to consume

Run modes:
  1. python ml_trainer.py              → train once immediately
  2. From dashboard / pipeline:
       from ml_trainer import start_scheduler
       sched = start_scheduler(lambda: load_silver_df())
       # runs as daemon; call sched.stop() on shutdown
"""

from __future__ import annotations

import os, json, math, shutil, logging, threading, time
from datetime import datetime
from pathlib import Path
from typing import Optional, Callable

import joblib
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans, DBSCAN
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
CATALOG_NAME            = "flight_catalog"
WAREHOUSE_PATH          = "file:///home/shriniwas/flight_project/warehouse"
SPARK_PACKAGES          = "org.apache.iceberg:iceberg-spark-runtime-3.5_2.12:1.10.1"
MODEL_DIR               = Path(os.environ.get(
                            "FLIGHT_MODEL_DIR",
                            "/home/shriniwas/flight_project/models"))
RANDOM_STATE            = 42
RETRAIN_INTERVAL_MINUTES= int(os.environ.get("RETRAIN_INTERVAL_MINUTES", 30))
MIN_RECORDS             = 200
TRAJECTORY_HORIZON_MIN  = 10    # predict position N minutes ahead
ROUTE_GRID_DEG          = 2.0   # degrees — spatial bin size for route clustering
CLUSTER_FEATURES        = ["velocity_kmh","altitude_ft","vertical_rate","baro_altitude"]
PHASE_FEATURES          = CLUSTER_FEATURES + ["true_track"]
TRAJ_FEATURES           = ["velocity_kmh","altitude_ft","true_track","vertical_rate"]


# ─────────────────────────────────────────────────────────────
# I/O HELPERS
# ─────────────────────────────────────────────────────────────
def _ensure():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

def _save(obj, name: str):
    path = MODEL_DIR / f"{name}.pkl"
    if path.exists(): shutil.copy2(path, MODEL_DIR / f"{name}.bak.pkl")
    joblib.dump(obj, path)
    logger.info(f"  Saved  {path}")

def _save_json(obj, name: str):
    path = MODEL_DIR / f"{name}.json"
    if path.exists(): shutil.copy2(path, MODEL_DIR / f"{name}.bak.json")
    with open(path,"w") as f: json.dump(obj, f, indent=2, default=str)
    logger.info(f"  Saved  {path}")

def _load_json(name: str) -> Optional[dict]:
    path = MODEL_DIR / f"{name}.json"
    return json.load(open(path)) if path.exists() else None

def _sf(v) -> Optional[float]:
    try:
        if v is None or (isinstance(v,float) and math.isnan(v)): return None
        return round(float(v),3)
    except: return None

def _latest(df: pd.DataFrame) -> pd.DataFrame:
    return (df.sort_values("ingestion_time",ascending=False)
              .drop_duplicates(subset=["icao24"],keep="first")
              .reset_index(drop=True))


# ─────────────────────────────────────────────────────────────
# CLUSTER NAMER
# ─────────────────────────────────────────────────────────────
def _name_cluster(c: dict) -> str:
    vel = c.get("velocity_kmh",0) or 0
    alt = c.get("altitude_ft", 0) or 0
    if vel <  50  and alt <    500: return "Ground / Taxiing"
    if vel < 200  and alt <  8_000: return "Helicopter / Ultralight"
    if vel < 400  and alt < 15_000: return "Small / Private GA"
    if vel < 650  and alt < 25_000: return "Regional Jet / Turboprop"
    if vel < 850  and alt < 42_000: return "Commercial Airliner"
    if vel >= 850:                   return "Long-Haul / Wide-body"
    if alt >= 45_000:                return "Military / High-Performance"
    return "Cargo / Freighter"


# ─────────────────────────────────────────────────────────────
# MODEL 1 — Auto-K KMeans
# ─────────────────────────────────────────────────────────────
def train_clusterer(df: pd.DataFrame) -> tuple:
    logger.info("[1/4] KMeans Clusterer (auto-K)…")
    air = df[df["on_ground"]==False].copy()
    X_raw = air[CLUSTER_FEATURES]

    # Pre-process once for silhouette selection
    pre = Pipeline([("imp",SimpleImputer(strategy="median")),
                    ("sca",StandardScaler())])
    X   = pre.fit_transform(X_raw)
    samp = X[np.random.choice(len(X), min(6000,len(X)), replace=False)]

    best_k, best_sil = 5, -1.0
    for k in range(4, 10):
        km  = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=8, max_iter=200)
        lbl = km.fit_predict(samp)
        sil = silhouette_score(samp, lbl, sample_size=min(3000,len(samp)))
        logger.info(f"    K={k}  silhouette={sil:.4f}")
        if sil > best_sil: best_sil, best_k = sil, k

    logger.info(f"  Best K={best_k}  sil={best_sil:.4f}")
    pipe = Pipeline([
        ("imp",   SimpleImputer(strategy="median")),
        ("sca",   StandardScaler()),
        ("kmeans",KMeans(n_clusters=best_k, random_state=RANDOM_STATE,
                         n_init=10, max_iter=300)),
    ])
    pipe.fit(X_raw)
    labels    = pipe.named_steps["kmeans"].labels_
    centroids = pipe.named_steps["sca"].inverse_transform(
                    pipe.named_steps["kmeans"].cluster_centers_)
    meta = {}
    for i,c in enumerate(centroids):
        cd = {f:float(c[j]) for j,f in enumerate(CLUSTER_FEATURES)}
        meta[i] = {"centroid":cd,"name":_name_cluster(cd),
                   "count":int((labels==i).sum()),"silhouette":round(best_sil,4)}
        logger.info(f"    C{i}: {meta[i]['name']}  n={meta[i]['count']:,}")
    _save(pipe,"clusterer"); _save_json(meta,"cluster_meta")
    return pipe, meta, best_k


# ─────────────────────────────────────────────────────────────
# MODEL 2 — Per-Cluster Isolation Forest (improved)
# ─────────────────────────────────────────────────────────────
def train_anomaly(df: pd.DataFrame, clusterer, n_clusters: int) -> tuple:
    logger.info("[2/4] Per-Cluster Isolation Forest…")
    air = df[df["on_ground"]==False].copy()
    air["cluster"] = clusterer.predict(air[CLUSTER_FEATURES])
    detectors, stats = {}, {}
    for cid in range(n_clusters):
        cdf = air[air["cluster"]==cid]
        if len(cdf) < 20:
            logger.info(f"    C{cid}: too small ({len(cdf)}), skip"); continue
        Xc = cdf[CLUSTER_FEATURES]
        # Adaptive contamination: more data = more confident about what's normal
        contam = max(0.01, min(0.08, 15/len(cdf)))
        p = Pipeline([
            ("imp",SimpleImputer(strategy="median")),
            ("sca",StandardScaler()),
            ("iso",IsolationForest(n_estimators=150, contamination=contam,
                                    random_state=RANDOM_STATE)),
        ])
        p.fit(Xc); detectors[cid] = p
        filled = Xc.fillna(Xc.median())
        stats[cid] = {
            feat: {"mean":float(filled[feat].mean()), "std":float(filled[feat].std()),
                   "p5":float(filled[feat].quantile(.05)),
                   "p95":float(filled[feat].quantile(.95))}
            for feat in CLUSTER_FEATURES
        }
        nanom = int((p.predict(Xc)==-1).sum())
        logger.info(f"    C{cid}: n={len(cdf):,}  anom={nanom} ({100*nanom/len(cdf):.1f}%)  "
                    f"contam={contam:.3f}")
    _save(detectors,"anomaly_detectors"); _save_json(stats,"cluster_stats")
    return detectors, stats


# ─────────────────────────────────────────────────────────────
# MODEL 3 — Flight Phase Classifier (unchanged logic, better features)
# ─────────────────────────────────────────────────────────────
def _label_phase(row) -> str:
    if row.get("on_ground",False): return "GROUND"
    alt = row.get("altitude_ft",0) or 0
    vr  = row.get("vertical_rate",0) or 0
    if alt < 3000 and vr >  3: return "TAKEOFF"
    if alt < 5000 and vr < -3: return "LANDING"
    if vr >  3 and alt < 30000: return "CLIMBING"
    if vr < -3 and alt >  5000: return "DESCENDING"
    if alt > 20000 and -2<=vr<=2: return "CRUISE"
    if alt < 8000 and -2<=vr<=2:  return "LOW_LEVEL"
    return "TRANSITION"

def train_phase_classifier(df: pd.DataFrame):
    logger.info("[3/4 partial] Phase Classifier…")
    df = df.copy(); df["phase"] = df.apply(_label_phase, axis=1)
    X  = df[PHASE_FEATURES]; y = df["phase"]
    pipe = Pipeline([
        ("imp",SimpleImputer(strategy="median")),
        ("sca",StandardScaler()),
        ("clf",RandomForestClassifier(n_estimators=150, max_depth=12,
                                       class_weight="balanced",
                                       random_state=RANDOM_STATE, n_jobs=-1)),
    ])
    pipe.fit(X,y)
    acc = (pipe.predict(X)==y).mean()
    logger.info(f"  Phase accuracy: {acc:.3f}  dist: {y.value_counts().to_dict()}")
    _save(pipe,"phase_classifier")
    _save_json({"phases":y.value_counts().to_dict(),"accuracy":round(acc,4)},"phase_meta")
    return pipe


# ─────────────────────────────────────────────────────────────
# MODEL 4 — Trajectory Predictor (Ridge on track history)
# ─────────────────────────────────────────────────────────────
def train_trajectory(df: pd.DataFrame) -> Optional[dict]:
    logger.info("[3/4 partial] Trajectory Predictor…")
    df = df.copy().sort_values(["icao24","ingestion_time"])
    df["ingestion_time"] = pd.to_datetime(df["ingestion_time"])

    pairs = []
    for _, grp in df.groupby("icao24"):
        grp = grp.reset_index(drop=True)
        for i in range(len(grp)-1):
            now  = grp.iloc[i]; nxt = grp.iloc[i+1]
            dt   = (nxt["ingestion_time"] - now["ingestion_time"]).total_seconds()/60
            if dt<=0 or dt>60: continue
            scale = TRAJECTORY_HORIZON_MIN / dt
            pairs.append({
                **{f: now.get(f) for f in TRAJ_FEATURES},
                "dlat": (nxt.get("latitude",0)  - now.get("latitude",0))  * scale,
                "dlon": (nxt.get("longitude",0) - now.get("longitude",0)) * scale,
                "dalt": ((nxt.get("altitude_ft",0) or 0) -
                          (now.get("altitude_ft",0) or 0)) * scale,
            })

    if len(pairs) < 50:
        logger.warning("  Not enough track pairs — skipping trajectory model")
        _save_json({"trained":False,"reason":"insufficient_pairs"},"trajectory_meta")
        return None

    tdf = pd.DataFrame(pairs).dropna(subset=TRAJ_FEATURES+["dlat","dlon","dalt"])
    X   = tdf[TRAJ_FEATURES].values

    def _fit(y):
        p = Pipeline([("imp",SimpleImputer(strategy="median")),
                      ("sca",StandardScaler()),("rdg",Ridge(alpha=1.0))])
        p.fit(X,y); return p

    models = {"lat":_fit(tdf["dlat"].values),
              "lon":_fit(tdf["dlon"].values),
              "alt":_fit(tdf["dalt"].values)}
    _save(models,"trajectory_models")
    _save_json({"trained":True,"horizon_minutes":TRAJECTORY_HORIZON_MIN,
                "n_pairs":len(tdf),"trained_at":datetime.now().isoformat()},
               "trajectory_meta")
    logger.info(f"  Trajectory: {len(tdf):,} pairs → +{TRAJECTORY_HORIZON_MIN}min model")
    return models


# ─────────────────────────────────────────────────────────────
# MODEL 5 — Route Pattern Miner
# ─────────────────────────────────────────────────────────────
def train_route_patterns(df: pd.DataFrame) -> Optional[dict]:
    """
    Identifies common flight routes by:
    1. Finding each aircraft's first observed position (approximate origin)
       and last observed position (approximate destination)
    2. Snapping lat/lon to ROUTE_GRID_DEG degree grid cells
    3. Counting (origin_cell → dest_cell) frequency
    4. Ranking routes by frequency and annotating with dominant country/airline

    This is honest about what's available: we don't have airport codes
    in OpenSky data, so we approximate with spatial grid cells.
    """
    logger.info("[4/4] Route Pattern Miner…")
    df = df.copy().sort_values(["icao24","ingestion_time"])
    df["ingestion_time"] = pd.to_datetime(df["ingestion_time"])

    def _grid(v, step=ROUTE_GRID_DEG):
        return round(round(v/step)*step, 1) if v is not None and not math.isnan(v) else None

    routes = []
    for icao, grp in df.groupby("icao24"):
        grp = grp.dropna(subset=["latitude","longitude"]).reset_index(drop=True)
        if len(grp) < 2: continue
        first = grp.iloc[0]; last = grp.iloc[-1]

        # Only count if the aircraft moved meaningfully (> 50 km)
        dlat = abs((last.get("latitude") or 0) - (first.get("latitude") or 0))
        dlon = abs((last.get("longitude") or 0) - (first.get("longitude") or 0))
        if dlat < 0.5 and dlon < 0.5: continue

        origin_lat  = _grid(first.get("latitude"))
        origin_lon  = _grid(first.get("longitude"))
        dest_lat    = _grid(last.get("latitude"))
        dest_lon    = _grid(last.get("longitude"))
        if None in (origin_lat, origin_lon, dest_lat, dest_lon): continue

        routes.append({
            "icao24":         icao,
            "callsign":       str(first.get("callsign","—")),
            "origin_country": str(first.get("origin_country","—")),
            "origin_cell":    f"{origin_lat},{origin_lon}",
            "dest_cell":      f"{dest_lat},{dest_lon}",
            "origin_lat":     origin_lat,
            "origin_lon":     origin_lon,
            "dest_lat":       dest_lat,
            "dest_lon":       dest_lon,
            "track_len":      len(grp),
        })

    if not routes:
        logger.warning("  No routes extracted")
        _save_json({"trained":False,"reason":"no_routes"},"route_meta")
        return None

    rdf = pd.DataFrame(routes)
    rdf["route_key"] = rdf["origin_cell"] + " → " + rdf["dest_cell"]

    # Aggregate: count flights per route
    agg = (rdf.groupby("route_key").agg(
        flight_count=("icao24","count"),
        origin_lat=("origin_lat","first"),
        origin_lon=("origin_lon","first"),
        dest_lat=("dest_lat","first"),
        dest_lon=("dest_lon","first"),
        top_country=("origin_country",lambda x: x.value_counts().index[0]),
        sample_callsigns=("callsign",lambda x: list(x.value_counts().head(3).index)),
    ).reset_index()
     .sort_values("flight_count",ascending=False)
     .head(50))

    top_routes = agg.to_dict(orient="records")

    # Country-level route summary
    country_routes = (
        rdf.groupby(["origin_country","route_key"])
           .size().reset_index(name="count")
           .sort_values("count",ascending=False)
           .groupby("origin_country")
           .head(3)
           .to_dict(orient="records")
    )

    result = {
        "trained":        True,
        "trained_at":     datetime.now().isoformat(),
        "total_aircraft": len(rdf),
        "unique_routes":  int(rdf["route_key"].nunique()),
        "top_routes":     top_routes,
        "country_routes": country_routes,
    }
    _save_json(result, "route_meta")
    logger.info(f"  Routes: {len(rdf):,} aircraft → {result['unique_routes']} unique routes")
    return result


# ─────────────────────────────────────────────────────────────
# COUNTRY RISK
# ─────────────────────────────────────────────────────────────
def _compute_country_risk(df: pd.DataFrame, gold_df: Optional[pd.DataFrame]):
    cur = _latest(df)
    air = cur[cur["on_ground"]==False]
    cc  = (air.groupby("origin_country")
              .agg(cur_vel=("velocity_kmh","mean"),
                   cur_alt=("altitude_ft","mean"),
                   cur_cnt=("icao24","count"))
              .reset_index())
    if gold_df is not None:
        merged = cc.merge(
            gold_df[["origin_country","avg_velocity_kmh","avg_altitude_ft"]],
            on="origin_country", how="left")
        merged["vel_dev"] = (
            (merged["cur_vel"] - merged["avg_velocity_kmh"]).abs()
            / merged["avg_velocity_kmh"].replace(0,np.nan)
        ).fillna(0)
        merged["alt_dev"] = (
            (merged["cur_alt"] - merged["avg_altitude_ft"]).abs()
            / merged["avg_altitude_ft"].replace(0,np.nan)
        ).fillna(0)
        merged["risk_score"] = (merged["vel_dev"]*0.5 + merged["alt_dev"]*0.5).round(4)
        merged["risk_label"] = pd.cut(
            merged["risk_score"],bins=[-np.inf,.05,.15,.30,np.inf],
            labels=["NORMAL","ELEVATED","HIGH","CRITICAL"]).astype(str)
        _save_json(merged[["origin_country","risk_score","risk_label","cur_cnt",
                            "cur_vel","avg_velocity_kmh","cur_alt","avg_altitude_ft"]]
                   .sort_values("risk_score",ascending=False)
                   .to_dict(orient="records"), "country_risk")


# ─────────────────────────────────────────────────────────────
# MAIN TRAIN
# ─────────────────────────────────────────────────────────────
def train_all(df: pd.DataFrame, gold_df: Optional[pd.DataFrame] = None) -> dict:
    _ensure()
    if len(df) < MIN_RECORDS:
        msg = f"Only {len(df)} records (need ≥{MIN_RECORDS})"
        logger.warning(msg); return {"error":msg}

    logger.info(f"\n{'='*55}")
    logger.info(f"TRAINING  {len(df):,} records  {datetime.now():%Y-%m-%d %H:%M}")
    logger.info(f"{'='*55}")

    clusterer, cluster_meta, best_k = train_clusterer(df)
    detectors, cluster_stats        = train_anomaly(df, clusterer, best_k)
    phase_pipe                      = train_phase_classifier(df)
    traj_models                     = train_trajectory(df)
    route_patterns                  = train_route_patterns(df)
    if gold_df is not None: _compute_country_risk(df, gold_df)

    meta = {
        "trained_at":       datetime.now().isoformat(),
        "total_records":    len(df),
        "unique_aircraft":  int(df["icao24"].nunique()),
        "unique_countries": int(df["origin_country"].nunique()),
        "n_clusters":       len(cluster_meta),
        "silhouette":       cluster_meta[0].get("silhouette","—"),
        "cluster_names":    {str(k):v["name"] for k,v in cluster_meta.items()},
        "models":           ["clusterer","anomaly_detectors","phase_classifier",
                             "trajectory_models","route_meta"],
        "retrain_interval_minutes": RETRAIN_INTERVAL_MINUTES,
    }
    _save_json(meta,"training_meta")
    logger.info(f"\n✅ Done — {best_k} clusters, {len(detectors)} anomaly detectors")
    return meta


# ─────────────────────────────────────────────────────────────
# TIME-BASED SCHEDULER
# ─────────────────────────────────────────────────────────────
class TimeBasedScheduler:
    """
    Daemon thread — retrains every RETRAIN_INTERVAL_MINUTES minutes.
    No drift detection: pure clock-based, simple and reliable.

    Usage:
        sched = TimeBasedScheduler(get_silver_fn, get_gold_fn)
        sched.start()
        # ... later ...
        sched.stop()
    """

    def __init__(self,
                 get_silver_fn: Callable[[], pd.DataFrame],
                 get_gold_fn:   Optional[Callable[[], pd.DataFrame]] = None,
                 interval_minutes: int = RETRAIN_INTERVAL_MINUTES):
        self.get_silver = get_silver_fn
        self.get_gold   = get_gold_fn
        self.interval   = interval_minutes
        self._stop      = threading.Event()
        self._thread    = threading.Thread(
            target=self._loop, daemon=True, name="MLScheduler")
        self.last_trained: Optional[datetime] = None
        self.next_train:   Optional[datetime] = None
        self._load_last()

    def _load_last(self):
        meta = _load_json("training_meta")
        if meta and meta.get("trained_at"):
            try: self.last_trained = datetime.fromisoformat(meta["trained_at"])
            except: pass

    def _write_status(self, state: str, extra: dict = None):
        obj = {
            "state":        state,
            "interval_min": self.interval,
            "last_trained": str(self.last_trained) if self.last_trained else "—",
            "next_train":   str(self.next_train)   if self.next_train   else "—",
            "updated_at":   datetime.now().isoformat(),
        }
        if extra: obj.update(extra)
        _save_json(obj, "scheduler_status")

    def _seconds_until_next(self) -> float:
        if self.last_trained is None: return 0.0
        elapsed = (datetime.now() - self.last_trained).total_seconds()
        return max(0.0, self.interval*60 - elapsed)

    def start(self):
        logger.info(f"TimeBasedScheduler started — interval={self.interval}min")
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=15)
        logger.info("TimeBasedScheduler stopped.")

    def force_retrain_now(self):
        """Can be called from dashboard to trigger immediate retrain."""
        self.last_trained = None

    def _loop(self):
        while not self._stop.is_set():
            wait = self._seconds_until_next()
            if wait > 0:
                self.next_train = datetime.fromtimestamp(
                    datetime.now().timestamp() + wait)
                self._write_status("idle")
                # Sleep in 5-second ticks so stop() is responsive
                for _ in range(int(wait // 5) + 1):
                    if self._stop.is_set(): return
                    time.sleep(min(5, wait))
                    wait = self._seconds_until_next()
                    if wait <= 0: break
                continue

            # Retrain
            self._write_status("retraining")
            logger.info(f"[Scheduler] Retraining at {datetime.now():%H:%M:%S}")
            try:
                df      = self.get_silver()
                gold_df = self.get_gold() if self.get_gold else None
                result  = train_all(df, gold_df)
                if "error" not in result:
                    self.last_trained = datetime.now()
                    self.next_train   = datetime.fromtimestamp(
                        self.last_trained.timestamp() + self.interval*60)
                    self._write_status("idle",{"last_result":"success",
                                               "records_trained":result.get("total_records")})
                    logger.info(f"[Scheduler] Done — next at {self.next_train:%H:%M:%S}")
                else:
                    self._write_status("error",{"error":result["error"]})
            except Exception as e:
                logger.error(f"[Scheduler] Training failed: {e}", exc_info=True)
                self._write_status("error",{"error":str(e)})
                time.sleep(60)   # backoff on error


def start_scheduler(
    get_silver_fn:  Callable,
    get_gold_fn:    Optional[Callable] = None,
    interval_minutes: int = RETRAIN_INTERVAL_MINUTES,
) -> TimeBasedScheduler:
    """
    Convenience one-liner for dashboard startup:
        from ml_trainer import start_scheduler
        sched = start_scheduler(lambda: load_silver_pandas())
    """
    sched = TimeBasedScheduler(get_silver_fn, get_gold_fn, interval_minutes)
    sched.start()
    return sched


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s  %(levelname)-8s  %(message)s")
    from pyspark.sql import SparkSession
    spark = (SparkSession.builder.appName("FlightMLTrainer").master("local[*]")
             .config("spark.jars.packages",SPARK_PACKAGES)
             .config(f"spark.sql.catalog.{CATALOG_NAME}","org.apache.iceberg.spark.SparkCatalog")
             .config(f"spark.sql.catalog.{CATALOG_NAME}.type","hadoop")
             .config(f"spark.sql.catalog.{CATALOG_NAME}.warehouse",WAREHOUSE_PATH)
             .config("spark.driver.memory","1g").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    try:
        df = spark.sql(f"SELECT * FROM {CATALOG_NAME}.silver.flights").toPandas()
        try:   gold = spark.sql(f"SELECT * FROM {CATALOG_NAME}.gold.flights_by_country").toPandas()
        except: gold = None
    finally:
        spark.stop()
    meta = train_all(df, gold)
    if "error" not in meta:
        print(f"\n✅  {meta['total_records']:,} records  "
              f"{meta['n_clusters']} clusters  saved → {MODEL_DIR}")
    else:
        print(f"\n❌  {meta['error']}"); sys.exit(1)