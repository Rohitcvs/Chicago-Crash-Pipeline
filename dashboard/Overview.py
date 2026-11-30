import os

import duckdb
import plotly.express as px
import streamlit as st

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


@st.cache_data
def load(table):
    return get_connection().execute(
        f"SELECT * FROM read_parquet('s3://gold/{table}.parquet')"
    ).df()


features = load("crash_features")
daily = load("daily_summary")
causes = load("cause_summary")

DAYS = {1: "Sun", 2: "Mon", 3: "Tue", 4: "Wed", 5: "Thu", 6: "Fri", 7: "Sat"}

st.title("Chicago Traffic Crashes")
st.caption(
    f"{len(features):,} crashes from {features['crash_date'].min():%b %d, %Y} "
    f"to {features['crash_date'].max():%b %d, %Y}, from the medallion pipeline's Gold layer"
)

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
st.subheader("Where crashes happen (10,000-crash sample)")
points = features.dropna(subset=["latitude", "longitude"]).sample(10000, random_state=42)
st.map(points, latitude="latitude", longitude="longitude", size=20)