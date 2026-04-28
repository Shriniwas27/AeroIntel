"""
dashboard.py  (v3 — fully integrated with AI Intelligence v3)
==============================================================
Pages:
  🌍 Live Map
  ✈  Plane Details
  📜 Historical Data
  📍 Nearby Flights
  🤖 AI Intelligence  ← v3: spaCy NLP, trajectory, routes, alerts, comparison
"""

import math
import time
import json
import os
import subprocess

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from pyspark.sql import SparkSession

# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────
CATALOG_NAME    = "flight_catalog"
WAREHOUSE_PATH  = "file:///home/shriniwas/flight_project/warehouse"
SPARK_PACKAGES  = "org.apache.iceberg:iceberg-spark-runtime-3.5_2.12:1.10.1"
REFRESH_SECONDS = 60
MODEL_DIR       = "/home/shriniwas/flight_project/models"

# ──────────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Flight Intel",
    page_icon="✈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
# STYLES
# ──────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=Syne:wght@400;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
    background-color: #07090f;
    color: #d0dbe8;
}
h1,h2,h3 { font-family: 'IBM Plex Mono', monospace; }

section[data-testid="stSidebar"] {
    background: #040609;
    border-right: 1px solid #16253a;
}

div[data-testid="stMetric"] {
    background: linear-gradient(145deg,#0b1420,#0d1e30);
    border: 1px solid #1a3050;
    border-radius: 8px;
    padding: 14px 18px 10px;
}
div[data-testid="stMetric"] label {
    color: #4a7aa0 !important;
    font-size: .68rem !important;
    letter-spacing: .14em;
    text-transform: uppercase;
    font-family: 'IBM Plex Mono', monospace !important;
}
div[data-testid="stMetric"] [data-testid="metric-container"] > div:nth-child(2) {
    color: #00d4ff;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.55rem;
}

.sh {
    font-family: 'IBM Plex Mono', monospace;
    font-size: .7rem;
    letter-spacing: .22em;
    text-transform: uppercase;
    color: #00d4ff;
    border-bottom: 1px solid #16253a;
    padding-bottom: 6px;
    margin-bottom: 14px;
    margin-top: 4px;
}

.status-bar {
    display: flex; align-items: center; gap: 18px; flex-wrap: wrap;
    background: #0b1420; border: 1px solid #16253a;
    border-radius: 8px; padding: 10px 20px; margin-bottom: 18px;
    font-family: 'IBM Plex Mono', monospace; font-size: .75rem;
}
.status-bar .lbl { color: #4a7aa0; letter-spacing: .1em; }
.status-bar .val { color: #00d4ff; }
.pulse {
    display:inline-block; width:7px; height:7px; border-radius:50%;
    background:#00ff99; box-shadow:0 0 7px #00ff99;
    animation: pa 1.6s infinite;
}
@keyframes pa { 0%,100%{opacity:1} 50%{opacity:.25} }

/* Chat bubbles */
.msg-user {
    background: #0d1e30;
    border: 1px solid #1a3050;
    border-radius: 12px 12px 4px 12px;
    padding: 12px 16px;
    margin: 8px 0;
    font-family: 'Syne', sans-serif;
    font-size: .9rem;
    color: #d0dbe8;
    max-width: 85%;
    margin-left: auto;
}
.msg-ai {
    background: linear-gradient(135deg,#071828,#0a2240);
    border: 1px solid #1a4a6a;
    border-radius: 12px 12px 12px 4px;
    padding: 14px 18px;
    margin: 8px 0;
    font-family: 'Syne', sans-serif;
    font-size: .9rem;
    color: #c8dff0;
    max-width: 90%;
    line-height: 1.6;
}
.msg-ai .ai-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: .65rem;
    color: #00d4ff;
    letter-spacing: .15em;
    margin-bottom: 6px;
}

/* Anomaly card */
.anomaly-card {
    background: #0f0a14;
    border: 1px solid #3a1a2a;
    border-left: 3px solid #ff4c6a;
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 8px;
}
.anomaly-card .cs { font-family:'IBM Plex Mono',monospace; color:#ff4c6a; font-size:.95rem; font-weight:600; }
.anomaly-card .meta { color:#8a9ab0; font-size:.78rem; margin-top:4px; }
.anomaly-card .reason { color:#ffaa00; font-size:.8rem; margin-top:6px; }

/* Cluster badge */
.badge {
    display:inline-block;
    background:#0d2a45;
    border:1px solid #1a4a6a;
    border-radius:20px;
    padding:3px 12px;
    font-family:'IBM Plex Mono',monospace;
    font-size:.7rem;
    color:#00d4ff;
    margin:3px;
}

/* Phase pill */
.phase-CRUISE      { background:#0a2a0a; border-color:#00aa44; color:#00ff88; }
.phase-CLIMBING    { background:#0a1a2a; border-color:#0088ff; color:#00aaff; }
.phase-DESCENDING  { background:#2a1a0a; border-color:#ff8800; color:#ffaa00; }
.phase-TAKEOFF     { background:#0a2a0a; border-color:#00ff44; color:#00ff88; }
.phase-LANDING     { background:#2a0a0a; border-color:#ff4c6a; color:#ff4c6a; }
.phase-GROUND      { background:#1a1a1a; border-color:#555;    color:#888;    }
.phase-LOW_LEVEL   { background:#2a1a00; border-color:#ffaa00; color:#ffcc44; }
.phase-TRANSITION  { background:#1a1a2a; border-color:#8888cc; color:#aaaaee; }

/* Chat container */
.chat-container {
    display: flex;
    flex-direction: column;
    gap: 4px;
    padding: 8px 0;
}
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# SPARK
# ──────────────────────────────────────────────
@st.cache_resource
def get_spark():
    spark = (
        SparkSession.builder
        .appName("FlightDashboard")
        .master("local[*]")
        .config("spark.jars.packages", SPARK_PACKAGES)
        .config(f"spark.sql.catalog.{CATALOG_NAME}", "org.apache.iceberg.spark.SparkCatalog")
        .config(f"spark.sql.catalog.{CATALOG_NAME}.type", "hadoop")
        .config(f"spark.sql.catalog.{CATALOG_NAME}.warehouse", WAREHOUSE_PATH)
        .config("spark.driver.memory", "1g")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark

# ──────────────────────────────────────────────
# DATA LOADERS
# ──────────────────────────────────────────────
@st.cache_data(ttl=REFRESH_SECONDS)
def load_all_silver(_spark) -> pd.DataFrame:
    return _spark.sql(f"""
        SELECT icao24, callsign, origin_country,
               latitude, longitude,
               velocity_kmh, altitude_ft, baro_altitude,
               vertical_rate, true_track,
               on_ground, position_source, squawk,
               ingestion_time
        FROM {CATALOG_NAME}.silver.flights
    """).toPandas()

@st.cache_data(ttl=REFRESH_SECONDS)
def load_country(_spark) -> pd.DataFrame:
    return _spark.sql(f"""
        SELECT * FROM {CATALOG_NAME}.gold.flights_by_country
        ORDER BY total_flights DESC
    """).toPandas()

@st.cache_data(ttl=REFRESH_SECONDS)
def load_active(_spark) -> pd.DataFrame:
    return _spark.sql(f"""
        SELECT * FROM {CATALOG_NAME}.gold.active_aircraft
    """).toPandas()

def latest_snapshot(df: pd.DataFrame) -> pd.DataFrame:
    return (df.sort_values("ingestion_time", ascending=False)
              .drop_duplicates(subset=["icao24"], keep="first")
              .reset_index(drop=True))

def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2-lat1); dl = math.radians(lon2-lon1)
    a = math.sin(dp/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))

# ──────────────────────────────────────────────
# CLAUDE API NARRATION
# ──────────────────────────────────────────────
def narrate_with_claude(prompt: str) -> str:
    """Call Claude API to narrate ML results in plain English."""
    try:
        response = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={"Content-Type": "application/json"},
            json={
                "model": "claude-sonnet-4-20250514",
                "max_tokens": 1000,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=30,
        )
        data = response.json()
        texts = [b["text"] for b in data.get("content", []) if b.get("type") == "text"]
        return " ".join(texts).strip()
    except Exception as e:
        return f"(Narration unavailable: {e})"

# ──────────────────────────────────────────────
# PLOTLY BASE LAYOUT
# ──────────────────────────────────────────────
LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(11,20,32,.7)",
    font=dict(family="IBM Plex Mono, monospace", color="#d0dbe8"),
    margin=dict(l=0, r=0, t=28, b=0),
    xaxis=dict(gridcolor="#16253a", zerolinecolor="#16253a"),
    yaxis=dict(gridcolor="#16253a", zerolinecolor="#16253a"),
)

# ──────────────────────────────────────────────
# LOAD DATA + SCHEDULER STARTUP
# ──────────────────────────────────────────────
try:
    spark = get_spark()

    # ── Auto-retraining scheduler ──────────────────────────────
    if "sched" not in st.session_state:
        try:
            import sys
            sys.path.insert(0, "/home/shriniwas/flight_project")
            from ml_trainer import start_scheduler
            st.session_state.sched = start_scheduler(
                lambda: load_all_silver(spark),
                lambda: load_country(spark),
                interval_minutes=int(os.environ.get("RETRAIN_INTERVAL_MINUTES", 30)),
            )
        except Exception as sched_err:
            st.warning(f"⚠ Scheduler could not start: {sched_err}")

    with st.spinner("Syncing Iceberg tables…"):
        all_silver = load_all_silver(spark)
        country    = load_country(spark)
        active_df  = load_active(spark)
except Exception as e:
    st.error(f" Data load failed: {e}")
    st.stop()

all_silver["callsign"]        = all_silver["callsign"].fillna("—").str.strip()
all_silver["on_ground_label"] = all_silver["on_ground"].map({True:"On Ground", False:"Airborne"})

current    = latest_snapshot(all_silver)
airborne   = current[current["on_ground"] == False]
on_ground  = current[current["on_ground"] == True]
last_seen  = all_silver["ingestion_time"].max()

# ──────────────────────────────────────────────
# STATUS BAR
# ──────────────────────────────────────────────
try:
    age   = (pd.Timestamp.now() - pd.Timestamp(last_seen)).total_seconds()
    stale = age > 180
except Exception:
    stale = False

st.markdown(f"""
<div class="status-bar">
  <span class="pulse"></span>
  <span class="lbl">STATUS</span>
  <span class="val" style="color:{'#ffaa00' if stale else '#00ff99'};">{'STALE' if stale else 'LIVE'}</span>
  &nbsp;|&nbsp;
  <span class="lbl">LAST INGESTION</span><span class="val">{last_seen}</span>
  &nbsp;|&nbsp;
  <span class="lbl">UNIQUE AIRCRAFT</span><span class="val">{len(current):,}</span>
  &nbsp;|&nbsp;
  <span class="lbl">TOTAL RECORDS</span><span class="val">{len(all_silver):,}</span>
</div>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# SIDEBAR  — model trained block REMOVED
# ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ✈ FLIGHT INTEL")
    st.markdown("---")
    page = st.radio("Navigate", [
        " Live Map",
        " Plane Details",
        " Historical Data",
        " Nearby Flights",
        " AI Intelligence",
    ], label_visibility="collapsed")

    st.markdown("---")
    st.markdown(f"<span class='pulse'></span> Refreshes every {REFRESH_SECONDS}s",
                unsafe_allow_html=True)
    st.components.v1.html(f"""
    <div style="font-family:'IBM Plex Mono',monospace;font-size:.75rem;color:#4a7aa0;margin-top:6px;">
        Next in: <span id="cd" style="color:#00d4ff;">--</span>s
    </div>
    <script>
    var s={REFRESH_SECONDS};var el=document.getElementById('cd');
    function t(){{el.textContent=s;el.style.color=s<=5?'#ff4c6a':'#00d4ff';if(s>0)s--;setTimeout(t,1000);}}
    t();
    </script>
    """, height=30)

# ══════════════════════════════════════════════
# PAGE: LIVE MAP
# ══════════════════════════════════════════════
if page == " Live Map":
    st.markdown("# LIVE AIRCRAFT MAP")
    st.caption(f"**{len(current):,} unique aircraft** — latest position per ICAO24 as of `{last_seen}`")

    k1,k2,k3,k4,k5 = st.columns(5)
    k1.metric("Unique Aircraft",  f"{len(current):,}")
    k2.metric("Airborne",         f"{len(airborne):,}")
    k3.metric("On Ground",        f"{len(on_ground):,}")
    k4.metric("Countries",        f"{current['origin_country'].nunique():,}")
    k5.metric("Avg Speed (km/h)", f"{airborne['velocity_kmh'].mean():.0f}" if not airborne.empty else "—")

    st.divider()

    c1,c2 = st.columns([2,2])
    with c1:
        map_mode = st.radio("View", ["Scatter","Density"], horizontal=True)
    with c2:
        fsf = st.radio("Filter", ["All","Airborne","On Ground"], horizontal=True)

    pdf = current.dropna(subset=["latitude","longitude"]).copy()
    if fsf == "Airborne":   pdf = pdf[pdf["on_ground"]==False]
    if fsf == "On Ground":  pdf = pdf[pdf["on_ground"]==True]

    if map_mode == "Scatter":
        fig = px.scatter_map(pdf, lat="latitude", lon="longitude",
            color="on_ground_label",
            color_discrete_map={"Airborne":"#00d4ff","On Ground":"#ff4c6a"},
            hover_name="callsign",
            hover_data={"origin_country":True,"velocity_kmh":":.1f",
                        "altitude_ft":":.0f","squawk":True,
                        "latitude":False,"longitude":False,"on_ground_label":False},
            zoom=1.5, height=580, map_style="carto-darkmatter")
        fig.update_traces(marker=dict(size=5, opacity=0.8))
    else:
        fig = px.density_map(pdf, lat="latitude", lon="longitude",
            radius=8, zoom=1.5, height=580,
            map_style="carto-darkmatter", color_continuous_scale="Plasma")

    fig.update_layout(margin=dict(l=0,r=0,t=0,b=0), paper_bgcolor="rgba(0,0,0,0)", legend_title_text="")
    st.plotly_chart(fig, use_container_width=True)

    c1,c2 = st.columns(2)
    with c1:
        st.markdown("<div class='sh'>TOP 15 COUNTRIES</div>", unsafe_allow_html=True)
        top15 = country.head(15).sort_values("total_flights")
        fig2 = px.bar(top15, x="total_flights", y="origin_country", orientation="h",
                      color="total_flights", color_continuous_scale=["#0a2240","#00d4ff"], height=400)
        fig2.update_layout(**LAYOUT, coloraxis_showscale=False)
        st.plotly_chart(fig2, use_container_width=True)

    with c2:
        st.markdown("<div class='sh'>SPEED vs ALTITUDE</div>", unsafe_allow_html=True)
        sc = airborne.dropna(subset=["velocity_kmh","altitude_ft"]).sample(min(1500,len(airborne)), random_state=42)
        fig3 = px.scatter(sc, x="velocity_kmh", y="altitude_ft",
                          color="origin_country", opacity=0.55, height=400,
                          hover_name="callsign",
                          labels={"velocity_kmh":"Speed (km/h)","altitude_ft":"Altitude (ft)"})
        fig3.update_layout(**LAYOUT, showlegend=False)
        st.plotly_chart(fig3, use_container_width=True)

# ══════════════════════════════════════════════
# PAGE: PLANE DETAILS  — charts REMOVED
# ══════════════════════════════════════════════
elif page == " Plane Details":
    st.markdown("# PLANE DETAILS — CURRENT TELEMETRY")

    s1,s2,s3 = st.columns([2,2,2])
    with s1: cs_in = st.text_input("Search Callsign / ICAO24", placeholder="BAW123")
    with s2:
        clist = ["All"] + sorted(current["origin_country"].dropna().unique().tolist())
        sel_c = st.selectbox("Country", clist)
    with s3:
        sf = st.selectbox("Status", ["All","Airborne","On Ground"])

    filt = current.copy()
    if cs_in:
        m = (filt["callsign"].str.upper().str.contains(cs_in.upper(), na=False) |
             filt["icao24"].str.lower().str.contains(cs_in.lower(), na=False))
        filt = filt[m]
    if sel_c != "All":  filt = filt[filt["origin_country"] == sel_c]
    if sf == "Airborne":   filt = filt[filt["on_ground"]==False]
    elif sf == "On Ground":filt = filt[filt["on_ground"]==True]

    st.caption(f"**{len(filt):,}** aircraft")
    dcols = ["callsign","icao24","origin_country","on_ground_label",
             "velocity_kmh","altitude_ft","vertical_rate","true_track",
             "latitude","longitude","squawk","ingestion_time"]
    st.dataframe(filt[dcols].rename(columns={
        "on_ground_label":"Status","velocity_kmh":"Speed (km/h)",
        "altitude_ft":"Alt (ft)","vertical_rate":"V.Rate (m/s)","true_track":"Heading°"
    }).reset_index(drop=True), use_container_width=True, height=280)

    st.divider()
    valid = filt[filt["callsign"]!="—"]["callsign"].unique().tolist()
    if valid:
        sel = st.selectbox("Deep-dive aircraft", valid)
        f   = filt[filt["callsign"]==sel].iloc[0]

        d1,d2,d3,d4 = st.columns(4)
        d1.metric("Callsign", f["callsign"]); d2.metric("ICAO24", f["icao24"])
        d3.metric("Country",  f["origin_country"]); d4.metric("Status", f["on_ground_label"])
        d5,d6,d7,d8 = st.columns(4)
        d5.metric("Speed",   f"{f['velocity_kmh']:.1f} km/h" if pd.notna(f["velocity_kmh"]) else "—")
        d6.metric("Altitude",f"{f['altitude_ft']:.0f} ft"    if pd.notna(f["altitude_ft"])   else "—")
        d7.metric("V.Rate",  f"{f['vertical_rate']:.1f} m/s" if pd.notna(f["vertical_rate"]) else "—")
        d8.metric("Heading", f"{f['true_track']:.1f}°"        if pd.notna(f["true_track"])    else "—")

        if pd.notna(f["latitude"]) and pd.notna(f["longitude"]):
            fig_s = px.scatter_map(pd.DataFrame([f]),
                lat="latitude", lon="longitude", hover_name="callsign",
                zoom=5, height=320, map_style="carto-darkmatter",
                color_discrete_sequence=["#00d4ff"])
            fig_s.update_traces(marker=dict(size=16))
            fig_s.update_layout(margin=dict(l=0,r=0,t=0,b=0), paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_s, use_container_width=True)

# ══════════════════════════════════════════════
# PAGE: HISTORICAL DATA  — "FLIGHT PATH" → "TRACKING"
# ══════════════════════════════════════════════
elif page == " Historical Data":
    st.markdown("# HISTORICAL FLIGHT DATA")

    h1,h2 = st.columns([2,2])
    with h1: hs = st.text_input("Search Callsign / ICAO24", key="hcs")
    with h2: hc = st.selectbox("Country", ["All"]+sorted(all_silver["origin_country"].dropna().unique().tolist()))

    hf = all_silver.copy()
    if hs:
        m = (hf["callsign"].str.upper().str.contains(hs.upper(),na=False) |
             hf["icao24"].str.lower().str.contains(hs.lower(),na=False))
        hf = hf[m]
    if hc != "All": hf = hf[hf["origin_country"]==hc]

    st.caption(f"**{len(hf):,}** records — **{hf['icao24'].nunique():,}** unique aircraft")

    st.dataframe(latest_snapshot(hf)[
        ["callsign","icao24","origin_country","on_ground_label",
         "velocity_kmh","altitude_ft","ingestion_time"]
    ].rename(columns={"on_ground_label":"Status","velocity_kmh":"Speed","altitude_ft":"Alt (ft)"}
    ).reset_index(drop=True), use_container_width=True, height=220)

    st.divider()
    valid_icaos = hf["icao24"].dropna().unique().tolist()
    if valid_icaos:
        sel_icao   = st.selectbox("Select ICAO24 for history", sorted(valid_icaos))
        plane_hist = all_silver[all_silver["icao24"]==sel_icao].sort_values("ingestion_time")
        st.caption(f"**{len(plane_hist)} records** | {plane_hist['ingestion_time'].min()} → {plane_hist['ingestion_time'].max()}")

        if len(plane_hist) > 1:
            tc1,tc2 = st.columns(2)
            with tc1:
                st.markdown("<div class='sh'>ALTITUDE OVER TIME</div>", unsafe_allow_html=True)
                ah = plane_hist.dropna(subset=["altitude_ft"])
                if not ah.empty:
                    fa = px.line(ah, x="ingestion_time", y="altitude_ft", markers=True, height=240)
                    fa.update_traces(line_color="#00d4ff", marker_color="#00d4ff")
                    fa.update_layout(**LAYOUT)
                    st.plotly_chart(fa, use_container_width=True)
            with tc2:
                st.markdown("<div class='sh'>SPEED OVER TIME</div>", unsafe_allow_html=True)
                sh = plane_hist.dropna(subset=["velocity_kmh"])
                if not sh.empty:
                    fs = px.line(sh, x="ingestion_time", y="velocity_kmh", markers=True, height=240)
                    fs.update_traces(line_color="#ff7c00", marker_color="#ff7c00")
                    fs.update_layout(**LAYOUT)
                    st.plotly_chart(fs, use_container_width=True)

            path_df = plane_hist.dropna(subset=["latitude","longitude"])
            if not path_df.empty:
                # ── renamed from "FLIGHT PATH" to "TRACKING" ──
                st.markdown("<div class='sh'>TRACKING</div>", unsafe_allow_html=True)
                fp = go.Figure()
                fp.add_trace(go.Scattermap(
                    lat=path_df["latitude"].tolist(), lon=path_df["longitude"].tolist(),
                    mode="lines+markers", line=dict(color="#00d4ff",width=2),
                    marker=dict(size=6,color="#00ff99"), name=sel_icao,
                    text=path_df["ingestion_time"].astype(str),
                    hovertemplate="<b>%{text}</b><br>Lat:%{lat:.4f} Lon:%{lon:.4f}<extra></extra>",
                ))
                fp.update_layout(
                    map_style="carto-darkmatter",
                    map=dict(center=dict(lat=path_df["latitude"].mean(),
                                         lon=path_df["longitude"].mean()), zoom=3),
                    margin=dict(l=0,r=0,t=0,b=0), paper_bgcolor="rgba(0,0,0,0)",
                    height=380, showlegend=False,
                )
                st.plotly_chart(fp, use_container_width=True)

# ══════════════════════════════════════════════
# PAGE: NEARBY FLIGHTS  — "Sorted by distance" table REMOVED, radius slider REMOVED
# ══════════════════════════════════════════════
elif page == " Nearby Flights":
    st.markdown("# NEARBY FLIGHTS")

    nc1,nc2 = st.columns([2,2])
    with nc1: user_lat  = st.number_input("Your Latitude",  value=17.0, format="%.6f", step=.001)
    with nc2: user_lon  = st.number_input("Your Longitude", value=74.0, format="%.6f", step=.001)
    # radius slider removed — fixed at 300 km
    radius_km = 300

    mdf = current.dropna(subset=["latitude","longitude"]).copy()
    mdf["distance_km"] = mdf.apply(
        lambda r: haversine(user_lat,user_lon,r["latitude"],r["longitude"]), axis=1
    )
    nearby = mdf[mdf["distance_km"]<=radius_km].sort_values("distance_km").reset_index(drop=True)

    nk1,nk2,nk3,nk4 = st.columns(4)
    nk1.metric("Your Location", f"{user_lat:.4f}, {user_lon:.4f}")
    nk2.metric("Radius",        f"{radius_km} km")
    nk3.metric("Nearby",        f"{len(nearby):,}")
    nk4.metric("Airborne",      f"{len(nearby[nearby['on_ground']==False]):,}")

    st.divider()

    if nearby.empty:
        st.warning(f"No aircraft within {radius_km} km.")
    else:
        upt = pd.DataFrame([{"latitude":user_lat,"longitude":user_lon,
                              "callsign":"YOU","on_ground_label":"Your Location",
                              "distance_km":0,"origin_country":"—",
                              "velocity_kmh":None,"altitude_ft":None}])
        pnear = pd.concat([nearby, upt], ignore_index=True)
        cm = {"Airborne":"#00d4ff","On Ground":"#ff4c6a","Your Location":"#00ff99"}

        fig_n = px.scatter_map(pnear, lat="latitude", lon="longitude",
            color="on_ground_label", color_discrete_map=cm,
            size=[8 if s=="Your Location" else 4 for s in pnear["on_ground_label"]],
            hover_name="callsign",
            hover_data={"origin_country":True,"distance_km":":.1f",
                        "velocity_kmh":":.1f","altitude_ft":":.0f",
                        "latitude":False,"longitude":False,"on_ground_label":False},
            zoom=5, height=480, map_style="carto-darkmatter",
            center={"lat":user_lat,"lon":user_lon})

        # Radius ring
        clats, clons = [], []
        for angle in range(0,361,4):
            r = math.radians(angle)
            dlat = (radius_km/6371)*math.cos(r)
            dlon = (radius_km/6371)*math.sin(r)/(math.cos(math.radians(user_lat)) or 1)
            clats.append(user_lat+math.degrees(dlat))
            clons.append(user_lon+math.degrees(dlon))
        fig_n.add_trace(go.Scattermap(lat=clats, lon=clons, mode="lines",
            line=dict(color="#00ff99",width=1.5), opacity=0.45,
            name=f"{radius_km}km radius", hoverinfo="skip"))
        fig_n.update_layout(margin=dict(l=0,r=0,t=0,b=0), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_n, use_container_width=True)

        # ── "Sorted by distance" table REMOVED ──

        st.divider()
        st.markdown("<div class='sh'>CLICK TO INSPECT</div>", unsafe_allow_html=True)
        vn = nearby[nearby["callsign"]!="—"]["callsign"].unique().tolist()
        if vn:
            sn   = st.selectbox("Select nearby aircraft", vn)
            fn   = nearby[nearby["callsign"]==sn].iloc[0]
            fa1,fa2,fa3,fa4 = st.columns(4)
            fa1.metric("Callsign",  fn["callsign"])
            fa2.metric("Distance",  f"{fn['distance_km']:.1f} km")
            fa3.metric("Speed",     f"{fn['velocity_kmh']:.1f} km/h" if pd.notna(fn["velocity_kmh"]) else "—")
            fa4.metric("Altitude",  f"{fn['altitude_ft']:.0f} ft"    if pd.notna(fn["altitude_ft"])   else "—")
            fa5,fa6,fa7,fa8 = st.columns(4)
            fa5.metric("Status",    fn["on_ground_label"])
            fa6.metric("V.Rate",    f"{fn['vertical_rate']:.1f} m/s" if pd.notna(fn["vertical_rate"]) else "—")
            fa7.metric("Heading",   f"{fn['true_track']:.1f}°"        if pd.notna(fn["true_track"])    else "—")
            fa8.metric("Squawk",    fn["squawk"] if pd.notna(fn["squawk"]) else "—")

# ══════════════════════════════════════════════
# PAGE: AI INTELLIGENCE  (v3)
# Model Management section REMOVED
# Chat layout improved — full conversational UI
# ══════════════════════════════════════════════
elif page == " AI Intelligence":

    import sys
    sys.path.insert(0, "/home/shriniwas/flight_project")
    from nlp_engine   import parse_query, build_narration_prompt
    from query_engine import FlightQueryEngine

    st.markdown("# AI FLIGHT INTELLIGENCE")
    st.caption(
        "Transformer-based NLP (spaCy + SentenceTransformer all-MiniLM-L6-v2) "
        "· Time-based auto-retraining · ML anomaly, trajectory, route & alert analytics"
    )

    models_ready = os.path.exists(os.path.join(MODEL_DIR, "clusterer.pkl"))

    # ── Scheduler status ───────────────────────────────────────
    sched_path = os.path.join(MODEL_DIR, "scheduler_status.json")
    sched_status = {}
    if os.path.exists(sched_path):
        with open(sched_path) as f:
            sched_status = json.load(f)

    sched_state = sched_status.get("state", "—")
    color = {"idle":"#00ff99","retraining":"#ffaa00","error":"#ff4c6a"}.get(
        sched_state.split()[0], "#888")

    st.markdown(f"""
    <div class='status-bar'>
        <span class='pulse' style='background:{color};box-shadow:0 0 7px {color};'></span>
        <span class='lbl'>SCHEDULER</span>
        <span class='val' style='color:{color};'>{sched_state.upper()}</span>
        &nbsp;|&nbsp;
        <span class='lbl'>INTERVAL</span>
        <span class='val'>{sched_status.get('interval_min','—')} min</span>
    </div>
    """, unsafe_allow_html=True)

    if not models_ready:
        st.warning("⚠ Models not trained yet — run `python ml_trainer.py` first.")
        st.stop()

    # Load metadata
    with open(os.path.join(MODEL_DIR, "training_meta.json")) as f:
        tmeta = json.load(f)
    with open(os.path.join(MODEL_DIR, "cluster_meta.json")) as f:
        cluster_meta = {int(k): v for k, v in json.load(f).items()}

    st.divider()

    # ── Quick query buttons ────────────────────────────────────
    st.markdown("<div class='sh'>QUICK QUERIES</div>", unsafe_allow_html=True)
    suggested = {
        " Anomalies":      "Which planes are behaving unusually right now?",
        " Trajectory":     "Where are the top 10 fastest planes heading in 10 minutes?",
        " Routes":         "What are the most common flight routes right now?",
        " Alert":          "Alert me to any planes flying above 45000 feet",
        " Phases":          "What phase are most flights in right now?",
        " Country Risk":   "Which countries have the most unusual fleet behavior?",
        " Aircraft Types": "Show me a breakdown of cargo aircraft in the air",
        " Compare":        "Compare United States vs Germany fleet behavior",
        " Filtered":       "Show me Russian airborne planes faster than 800 km/h",
        " Stats":          "Give me a summary of the current fleet",
    }
    qcols = st.columns(5)
    preset_q = None
    for i, (label, query) in enumerate(suggested.items()):
        if qcols[i % 5].button(label, use_container_width=True):
            preset_q = query

    st.divider()

    # ── NLP debug toggle ──────────────────────────────────────
    show_nlp = st.toggle("Show NLP parse details", value=False)

    # ── Chat session state ─────────────────────────────────────
    if "chat_v3" not in st.session_state:
        st.session_state.chat_v3 = []

    # ── Render full chat history ───────────────────────────────
    chat_area = st.container()
    with chat_area:
        for msg in st.session_state.chat_v3:
            if msg["role"] == "user":
                with st.chat_message("user"):
                    st.markdown(msg["content"])
            else:
                with st.chat_message("assistant", avatar="✈"):
                    st.markdown(
                        f"<div style='font-family:IBM Plex Mono,monospace;font-size:.65rem;"
                        f"color:#00d4ff;letter-spacing:.15em;margin-bottom:6px;'>"
                        f"✦ FLIGHT INTELLIGENCE ENGINE</div>",
                        unsafe_allow_html=True,
                    )
                    st.markdown(msg["content"])
                    # Re-render stored visuals if any
                    if "visuals" in msg:
                        for vis in msg["visuals"]:
                            st.plotly_chart(vis, use_container_width=True)

    # ── Chat input ─────────────────────────────────────────────
    user_input = st.chat_input(
        "Try: 'Russian military planes above 35000 ft' or "
        "'alert me to squawk 7700' or 'common routes from Germany'"
    )
    if preset_q:
        user_input = preset_q

    # ── Process new query ──────────────────────────────────────
    if user_input:
        # Show user message immediately
        with chat_area:
            with st.chat_message("user"):
                st.markdown(user_input)
        st.session_state.chat_v3.append({"role": "user", "content": user_input})

        with st.spinner(" Parsing with spaCy + SentenceTransformer…"):
            known_countries = all_silver["origin_country"].dropna().unique().tolist()
            pq = parse_query(user_input, known_countries=known_countries)

        # ── NLP Debug Panel ────────────────────────────────────
        if show_nlp:
            with st.expander(" NLP Parse Details", expanded=True):
                nd1,nd2,nd3,nd4 = st.columns(4)
                nd1.metric("Intent",     pq.intent)
                nd2.metric("Confidence", f"{pq.confidence:.0%}")
                nd3.metric("Method",     pq.parse_method)
                nd4.metric("Filters",    len(pq.active_filters()))

                if pq.intent_scores:
                    isdf = pd.DataFrame(
                        list(pq.intent_scores.items()), columns=["Intent","Score"]
                    ).sort_values("Score", ascending=False)
                    fig_is = px.bar(isdf, x="Intent", y="Score",
                                    color="Score",
                                    color_continuous_scale=["#0a2240","#00d4ff"],
                                    height=200)
                    fig_is.update_layout(**LAYOUT, coloraxis_showscale=False,
                                         margin=dict(l=0,r=0,t=10,b=0))
                    st.plotly_chart(fig_is, use_container_width=True)

                filters = pq.active_filters()
                if filters:
                    chips = "".join(f"<span class='badge'>{f}</span>" for f in filters)
                    st.markdown("**Filters detected:** " + chips, unsafe_allow_html=True)
                else:
                    st.info("No specific filters — running on full dataset.")

                ent_rows = []
                if pq.countries:        ent_rows.append(("Countries",    str(pq.countries)))
                if pq.callsigns:        ent_rows.append(("Callsigns",    str(pq.callsigns)))
                if pq.squawks:          ent_rows.append(("Squawks",      str(pq.squawks)))
                if pq.cluster_filter:   ent_rows.append(("Aircraft type",pq.cluster_filter))
                if pq.phase_filter:     ent_rows.append(("Phase",        pq.phase_filter))
                if pq.min_altitude_ft:  ent_rows.append(("Min alt",      f"{pq.min_altitude_ft:.0f} ft"))
                if pq.min_velocity_kmh: ent_rows.append(("Min speed",    f"{pq.min_velocity_kmh:.0f} km/h"))
                if ent_rows:
                    edf = pd.DataFrame(ent_rows, columns=["Entity","Value"])
                    st.dataframe(edf, use_container_width=True, hide_index=True)

        with st.spinner("⚙ Running ML inference…"):
            engine    = FlightQueryEngine(all_silver, model_dir=MODEL_DIR)
            result    = engine.query(user_input)
            intent    = result.get("intent", "stats")
            narration = narrate_with_claude(build_narration_prompt(pq, result))

        # ── Render AI response as a proper chat bubble ─────────
        with chat_area:
            with st.chat_message("assistant", avatar="✈"):
                st.markdown(
                    f"<div style='font-family:IBM Plex Mono,monospace;font-size:.65rem;"
                    f"color:#00d4ff;letter-spacing:.15em;margin-bottom:6px;'>"
                    f"✦ FLIGHT INTELLIGENCE ENGINE</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(narration)

                # ── VISUALISATIONS BY INTENT ──────────────────

                # ANOMALY
                if intent == "anomaly" and "anomalies" in result:
                    anom  = result["anomalies"]
                    total = result.get("total_anomalies", 0)
                    st.markdown(
                        f"<div class='sh'>⚠ {total} ANOMALIES — TOP {len(anom)} SHOWN</div>",
                        unsafe_allow_html=True)
                    for a in anom[:8]:
                        rhtml = "".join(f"<div class='reason'>• {r}</div>"
                                        for r in a.get("reasons", [])) or \
                                "<div class='reason'>• IsolationForest deviation detected</div>"
                        st.markdown(f"""
                        <div class='anomaly-card'>
                            <div class='cs'>✈ {a['callsign']}
                                <span style='font-size:.75rem;color:#8a9ab0;'>({a['icao24']})</span>
                            </div>
                            <div class='meta'>
                                {a['origin_country']} | {a['cluster_name']} |
                                Score: {a['anomaly_score']:.3f} |
                                Speed: {a.get('velocity_kmh') or '—'} km/h |
                                Alt: {a.get('altitude_ft') or '—'} ft
                            </div>
                            {rhtml}
                        </div>""", unsafe_allow_html=True)
                    adf = pd.DataFrame(anom).dropna(subset=["latitude","longitude"])
                    if not adf.empty:
                        fig_a = px.scatter_map(adf, lat="latitude", lon="longitude",
                            hover_name="callsign",
                            hover_data={"cluster_name":True,"velocity_kmh":True,
                                        "altitude_ft":True,"latitude":False,"longitude":False},
                            zoom=1, height=360, map_style="carto-darkmatter",
                            color_discrete_sequence=["#ff4c6a"])
                        fig_a.update_traces(marker=dict(size=10))
                        fig_a.update_layout(margin=dict(l=0,r=0,t=0,b=0),
                                            paper_bgcolor="rgba(0,0,0,0)")
                        st.plotly_chart(fig_a, use_container_width=True)

                # TRAJECTORY
                elif intent == "trajectory" and "predictions" in result:
                    preds   = result["predictions"]
                    horizon = result.get("horizon_minutes", 10)
                    st.markdown(
                        f"<div class='sh'>PREDICTED POSITIONS +{horizon} MIN</div>",
                        unsafe_allow_html=True)
                    rows = []
                    for p in preds:
                        rows += [
                            {"cs":p["callsign"],"type":"Now",
                             "lat":p.get("current_lat"),"lon":p.get("current_lon")},
                            {"cs":p["callsign"],"type":f"+{horizon}m",
                             "lat":p.get("predicted_lat"),"lon":p.get("predicted_lon")},
                        ]
                    tdf = pd.DataFrame(rows).dropna(subset=["lat","lon"])
                    if not tdf.empty:
                        fig_t = go.Figure()
                        for cs, grp in tdf.groupby("cs"):
                            cur  = grp[grp["type"] == "Now"]
                            pred = grp[grp["type"] != "Now"]
                            if cur.empty or pred.empty:
                                continue
                            fig_t.add_trace(go.Scattermap(
                                lat=[cur.iloc[0]["lat"], pred.iloc[0]["lat"]],
                                lon=[cur.iloc[0]["lon"], pred.iloc[0]["lon"]],
                                mode="lines", line=dict(color="#00d4ff", width=1.5),
                                opacity=0.5, hoverinfo="skip"))
                            fig_t.add_trace(go.Scattermap(
                                lat=[cur.iloc[0]["lat"]], lon=[cur.iloc[0]["lon"]],
                                mode="markers", marker=dict(size=8, color="#00d4ff"),
                                text=f"{cs} (now)",
                                hovertemplate="%{text}<extra></extra>"))
                            fig_t.add_trace(go.Scattermap(
                                lat=[pred.iloc[0]["lat"]], lon=[pred.iloc[0]["lon"]],
                                mode="markers", marker=dict(size=10, color="#ffaa00", symbol="star"),
                                text=f"{cs} +{horizon}min",
                                hovertemplate="%{text}<extra></extra>"))
                        fig_t.update_layout(
                            map_style="carto-darkmatter",
                            map=dict(center=dict(lat=tdf["lat"].mean(),
                                                 lon=tdf["lon"].mean()), zoom=2),
                            height=440, showlegend=False,
                            margin=dict(l=0,r=0,t=0,b=0),
                            paper_bgcolor="rgba(0,0,0,0)")
                        st.plotly_chart(fig_t, use_container_width=True)
                        st.caption("🔵 Current   ★ Predicted")

                # ROUTE MINING
                elif intent == "route_mining" and "top_routes" in result:
                    routes = result["top_routes"]
                    total  = result.get("unique_routes", 0)
                    st.markdown(
                        f"<div class='sh'>TOP FLIGHT ROUTES — {total} UNIQUE DISCOVERED</div>",
                        unsafe_allow_html=True)
                    if routes:
                        rdf = pd.DataFrame(routes)
                        fig_r = go.Figure()
                        for _, row in rdf.head(30).iterrows():
                            fig_r.add_trace(go.Scattermap(
                                lat=[row["origin_lat"], row["dest_lat"]],
                                lon=[row["origin_lon"], row["dest_lon"]],
                                mode="lines+markers",
                                line=dict(color="#00d4ff",
                                          width=max(1, int(row["flight_count"] / 3))),
                                marker=dict(size=6, color=["#00ff99","#ffaa00"]),
                                opacity=0.6,
                                text=(f"{row['route_key']}<br>"
                                      f"{row['flight_count']} flights | {row['top_country']}"),
                                hovertemplate="%{text}<extra></extra>",
                            ))
                        fig_r.update_layout(
                            map_style="carto-darkmatter",
                            map=dict(center=dict(lat=20, lon=0), zoom=1),
                            height=440, showlegend=False,
                            margin=dict(l=0,r=0,t=0,b=0),
                            paper_bgcolor="rgba(0,0,0,0)")
                        st.plotly_chart(fig_r, use_container_width=True)

                        st.markdown("<div class='sh'>TOP 10 ROUTES BY FREQUENCY</div>",
                                    unsafe_allow_html=True)
                        rdf_top = rdf.head(10)[["route_key","flight_count","top_country"]]
                        fig_rb  = px.bar(rdf_top, x="flight_count", y="route_key",
                                          orientation="h",
                                          color="flight_count",
                                          color_continuous_scale=["#0a2240","#00d4ff"],
                                          labels={"route_key":"Route","flight_count":"Flights"},
                                          height=320)
                        fig_rb.update_layout(**LAYOUT, coloraxis_showscale=False)
                        st.plotly_chart(fig_rb, use_container_width=True)

                # ALERT
                elif intent == "alert" and "triggered_aircraft" in result:
                    triggered = result["triggered_aircraft"]
                    total     = result.get("total_triggered", 0)
                    if total == 0:
                        st.success("✅ No aircraft currently violate the alert conditions.")
                    else:
                        st.error(f"🚨 {total} aircraft trigger your alert conditions!")
                        for ac in triggered[:10]:
                            rhtml = "".join(f"<div class='reason'>• {r}</div>"
                                            for r in ac.get("alert_reasons", []))
                            st.markdown(f"""
                            <div class='anomaly-card'>
                                <div class='cs'>✈ {ac['callsign']}</div>
                                <div class='meta'>
                                    {ac['origin_country']} |
                                    Alt: {ac.get('altitude_ft') or '—'} ft |
                                    Speed: {ac.get('velocity_kmh') or '—'} km/h
                                </div>
                                {rhtml}
                            </div>""", unsafe_allow_html=True)
                        adf2 = pd.DataFrame(triggered).dropna(subset=["latitude","longitude"])
                        if not adf2.empty:
                            fig_al = px.scatter_map(adf2, lat="latitude", lon="longitude",
                                hover_name="callsign", zoom=1, height=320,
                                map_style="carto-darkmatter",
                                color_discrete_sequence=["#ffaa00"])
                            fig_al.update_traces(marker=dict(size=10))
                            fig_al.update_layout(margin=dict(l=0,r=0,t=0,b=0),
                                                  paper_bgcolor="rgba(0,0,0,0)")
                            st.plotly_chart(fig_al, use_container_width=True)

                # PHASE
                elif intent == "phase" and "phase_counts" in result:
                    pc = result["phase_counts"]
                    phase_colors = {
                        "CRUISE":"#00ff88","CLIMBING":"#00aaff","DESCENDING":"#ffaa00",
                        "TAKEOFF":"#44ff44","LANDING":"#ff4c6a","GROUND":"#888888",
                        "LOW_LEVEL":"#ffcc44","TRANSITION":"#aaaaee",
                    }
                    pills = "".join(
                        f"<span class='badge phase-{ph}' "
                        f"style='border-color:{phase_colors.get(ph,'#fff')};"
                        f"color:{phase_colors.get(ph,'#fff')};'>"
                        f"{ph}: {cnt:,}</span>"
                        for ph, cnt in sorted(pc.items(), key=lambda x: -x[1])
                    )
                    st.markdown(pills, unsafe_allow_html=True)
                    pdf_p = pd.DataFrame(list(pc.items()), columns=["Phase","Count"])
                    fig_p = px.pie(pdf_p, values="Count", names="Phase",
                                   color_discrete_sequence=list(phase_colors.values()),
                                   height=300)
                    fig_p.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                                         font=dict(family="IBM Plex Mono", color="#d0dbe8"),
                                         margin=dict(l=0,r=0,t=20,b=0))
                    st.plotly_chart(fig_p, use_container_width=True)

                # COUNTRY RISK
                elif intent == "country_risk" and "countries" in result:
                    rdf2 = pd.DataFrame(result["countries"]).head(15)
                    cm_r = {"NORMAL":"#00ff88","ELEVATED":"#ffaa00",
                            "HIGH":"#ff7700","CRITICAL":"#ff4c6a"}
                    fig_cr = px.bar(rdf2, x="risk_score", y="origin_country",
                                     orientation="h", color="risk_label",
                                     color_discrete_map=cm_r, height=400)
                    fig_cr.update_layout(**LAYOUT)
                    st.plotly_chart(fig_cr, use_container_width=True)

                # CLUSTER
                # CLUSTER
                elif intent == "cluster" and "clusters" in result:
                    cdf2 = pd.DataFrame(result["clusters"])
                    if cdf2.empty or "cluster_name" not in cdf2.columns:
                        st.warning("No cluster data available. Ensure ML models are trained.")
                    else:
                        fig_cl = px.bar(cdf2, x="cluster_name", y="count",
                                        color="avg_speed",
                                        color_continuous_scale=["#0a2240","#00d4ff"],
                                        height=320)
                        fig_cl.update_layout(**LAYOUT, coloraxis_showscale=True)
                        st.plotly_chart(fig_cl, use_container_width=True)
                        for c in cdf2.to_dict(orient="records"):
                            top_cty = ", ".join(
                                f"{k}({v})" for k, v in c.get("top_countries", {}).items()
                            )
                            st.markdown(f"""
                            <div style="background:#0b1420;border:1px solid #16253a;border-radius:8px;
                                padding:10px 14px;margin-bottom:6px;">
                                <span style="font-family:'IBM Plex Mono',monospace;color:#00d4ff;">
                                    {c['cluster_name']}</span> &nbsp;
                                <span style="color:#8a9ab0;font-size:.8rem;">
                                    {c['count']:,} aircraft |
                                    Avg speed: {c.get('avg_speed') or '—'} km/h |
                                    Avg alt: {c.get('avg_altitude') or '—'} ft |
                                    Top: {top_cty}
                                </span>
                            </div>
                            """, unsafe_allow_html=True)

                # COMPARISON
                elif intent == "comparison" and "entities" in result:
                    ents = result["entities"]
                    if len(ents) >= 2:
                        metrics = ["avg_speed","avg_altitude","max_speed","airborne"]
                        labels  = {
                            "avg_speed":   "Avg Speed (km/h)",
                            "avg_altitude":"Avg Alt (ft)",
                            "max_speed":   "Max Speed (km/h)",
                            "airborne":    "Airborne Count",
                        }
                        fig_cmp = go.Figure()
                        for ei, ent in enumerate(ents[:2]):
                            fig_cmp.add_trace(go.Bar(
                                name=ent["entity"],
                                x=[labels[m] for m in metrics],
                                y=[ent.get(m, 0) or 0 for m in metrics],
                                marker_color=["#00d4ff","#ff4c6a"][ei],
                            ))
                        fig_cmp.update_layout(**LAYOUT, barmode="group", height=320)
                        st.plotly_chart(fig_cmp, use_container_width=True)

                # STATS (fallback)
                elif intent == "stats":
                    st.markdown("<div class='sh'>FLEET SNAPSHOT</div>", unsafe_allow_html=True)
                    s1,s2,s3,s4 = st.columns(4)
                    s1.metric("Total Records",   f"{result.get('total_records',0):,}")
                    s2.metric("Unique Aircraft", f"{result.get('unique_aircraft',0):,}")
                    s3.metric("Airborne",        f"{result.get('airborne',0):,}")
                    s4.metric("Countries",       f"{result.get('countries',0):,}")
                    s5,s6,s7,s8 = st.columns(4)
                    s5.metric("Avg Speed",    f"{result.get('avg_speed_kmh') or 0:.0f} km/h")
                    s6.metric("Avg Altitude", f"{result.get('avg_altitude_ft') or 0:.0f} ft")
                    s7.metric("Max Speed",    f"{result.get('max_speed_kmh') or 0:.0f} km/h")
                    s8.metric("Max Altitude", f"{result.get('max_altitude_ft') or 0:.0f} ft")

        st.session_state.chat_v3.append({"role": "assistant", "content": narration})

# ──────────────────────────────────────────────
# AUTO REFRESH
# ──────────────────────────────────────────────
time.sleep(REFRESH_SECONDS)
st.rerun()