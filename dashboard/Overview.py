import os
from datetime import date

import duckdb
import pandas as pd
import plotly.express as px
import streamlit as st

from common.gold_store import NoPublishedGold, current_gold, describe_version, table_uri

S3_HOST = os.getenv("S3_ENDPOINT", "http://localhost:9000").removeprefix("http://")

st.set_page_config(page_title="Chicago Crash Dashboard", layout="wide")


@st.cache_resource
def get_connection():
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")
    con.execute(f"""
        CREATE SECRET rustfs (
            TYPE s3, KEY_ID 'rustfsadmin', SECRET 'rustfsadmin',
            ENDPOINT '{S3_HOST}', URL_STYLE 'path',
            USE_SSL false, REGION 'us-east-1'
        );
    """)
    return con


# Re-read the _current.json pointer at most every 5 minutes, so a new publish shows up without a restart
@st.cache_data(ttl=300)
def published_gold():
    return current_gold()


# Keyed by the run's path: a new publish is a new cache entry, so tables from two Gold versions
# are never mixed. max_entries stops old versions piling up in memory.
@st.cache_data(max_entries=6)
def load(path, table):
    return get_connection().execute(f"SELECT * FROM read_parquet('{table_uri(path, table)}')").df()


try:
    gold = published_gold()
except NoPublishedGold:
    st.title("Chicago Traffic Crashes")
    st.info("No Gold data has been published yet. Run the pipeline (build, check and publish Gold) first.")
    st.stop()

features = load(gold["path"], "crash_features")
daily = load(gold["path"], "daily_summary")

DAYS = {1: "Sun", 2: "Mon", 3: "Tue", 4: "Wed", 5: "Thu", 6: "Fri", 7: "Sat"}

# Date filter. Gold keeps the full history, including old crashes whose reports were amended
# recently, so the default view starts in 2026 to keep the time-based charts readable.
DEFAULT_START = date(2026, 1, 1)
first_day = features["crash_date"].min().date()
last_day = max(date.today(), features["crash_date"].max().date())
total_crashes = len(features)

st.sidebar.header("Filters")
picked = st.sidebar.date_input(
    "Crash date range", value=(max(DEFAULT_START, first_day), last_day),
    min_value=first_day, max_value=last_day,
)
if len(picked) != 2:  # the picker returns one date while a range is being chosen
    st.info("Pick an end date to apply the date range.")
    st.stop()
start, end = picked
features = features[features["crash_date"].dt.date.between(start, end)]
daily = daily[pd.to_datetime(daily["day"]).dt.date.between(start, end)]

# Cause stats come from the filtered crashes: Gold's cause_summary covers all dates and can't be
# filtered after the fact. Same definition: injury rate = share of crashes with an injury.
causes = (
    features.groupby("prim_contributory_cause")
    .agg(crashes=("has_injury", "size"), injury_rate_pct=("has_injury", "mean"))
    .reset_index()
    .rename(columns={"prim_contributory_cause": "cause"})
    .sort_values("crashes", ascending=False)
)
causes["injury_rate_pct"] = (causes["injury_rate_pct"] * 100).round(1)

st.title("Chicago Traffic Crashes")
st.caption(
    f"{len(features):,} crashes from {start:%b %d, %Y} to {end:%b %d, %Y}. The date range defaults "
    f"to Jan 1, 2026 through today; change it in the sidebar. Gold holds {total_crashes:,} crashes "
    f"in total, back to {first_day:%b %Y}. {describe_version(gold)}."
)

if features.empty:
    st.warning("No crashes in this date range.")
    st.stop()

# KPI row
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total crashes", f"{len(features):,}")
c2.metric("Crashes with injuries", f"{features['has_injury'].mean():.1%}")
c3.metric("Total injuries", f"{int(daily['injuries'].sum()):,}")
c4.metric("Fatalities", f"{int(daily['fatalities'].sum()):,}")

st.divider()

# 1. Crashes over time
st.subheader("Crashes per day")
st.plotly_chart(px.line(daily, x="day", y="crashes"), width="stretch")

left, right = st.columns(2)

# 2. Top causes
with left:
    st.subheader("Top 10 causes")
    top = causes.head(10).sort_values("crashes")
    st.plotly_chart(
        px.bar(top, x="crashes", y="cause", orientation="h"),
        width="stretch",
    )

# 3. Injury rate by cause (causes with 500+ crashes)
with right:
    st.subheader("Injury rate by cause (500+ crashes)")
    risky = causes[causes["crashes"] >= 500].nlargest(10, "injury_rate_pct").sort_values("injury_rate_pct")
    st.plotly_chart(
        px.bar(risky, x="injury_rate_pct", y="cause", orientation="h",
               labels={"injury_rate_pct": "Injury rate (%)"}),
        width="stretch",
    )

left, right = st.columns(2)

# 4. By hour
with left:
    st.subheader("Crashes by hour of day")
    by_hour = features.groupby("crash_hour").size().reset_index(name="crashes")
    st.plotly_chart(px.bar(by_hour, x="crash_hour", y="crashes"), width="stretch")

# 5. By day of week
with right:
    st.subheader("Crashes by day of week")
    by_day = features.groupby("crash_day_of_week").size().reset_index(name="crashes")
    by_day["day"] = by_day["crash_day_of_week"].map(DAYS)
    st.plotly_chart(px.bar(by_day, x="day", y="crashes"), width="stretch")

left, right = st.columns(2)

# 6. Injury rate by lighting
with left:
    st.subheader("Injury rate by lighting")
    light = (features.groupby("lighting_condition")["has_injury"].mean() * 100).reset_index()
    st.plotly_chart(
        px.bar(light.sort_values("has_injury"), x="has_injury", y="lighting_condition",
               orientation="h", labels={"has_injury": "Injury rate (%)"}),
        width="stretch",
    )

# 7. Injury rate by weather
with right:
    st.subheader("Injury rate by weather")
    weather = features.groupby("weather_condition").agg(
        crashes=("has_injury", "size"), rate=("has_injury", "mean")
    ).reset_index()
    weather = weather[weather["crashes"] >= 100]
    weather["rate"] *= 100
    st.plotly_chart(
        px.bar(weather.sort_values("rate"), x="rate", y="weather_condition",
               orientation="h", labels={"rate": "Injury rate (%)"}),
        width="stretch",
    )

# 8. Map
located = features.dropna(subset=["latitude", "longitude"])
points = located.sample(min(10000, len(located)), random_state=42)
st.subheader(f"Where crashes happen ({len(points):,}-crash sample)")
st.map(points, latitude="latitude", longitude="longitude", size=20)