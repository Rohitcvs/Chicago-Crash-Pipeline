import os
from datetime import date

import duckdb
import pandas as pd
import plotly.express as px
import streamlit as st

from common.gold_store import NoPublishedGold, current_gold, describe_version, table_uri

S3_HOST = os.getenv("S3_ENDPOINT", "http://localhost:9000").removeprefix("http://")

st.set_page_config(page_title="Deep Dive", layout="wide")


# Re-read the _current.json pointer at most every 5 minutes, so a new publish shows up without a restart
@st.cache_data(ttl=300)
def published_gold():
    return current_gold()


# Keyed by the run's path: a new publish is a new cache entry. max_entries limits memory use.
@st.cache_data(max_entries=6)
def load_features(path):
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")
    con.execute(f"""
        CREATE SECRET rustfs (
            TYPE s3, KEY_ID 'rustfsadmin', SECRET 'rustfsadmin',
            ENDPOINT '{S3_HOST}', URL_STYLE 'path',
            USE_SSL false, REGION 'us-east-1'
        );
    """)
    return con.execute(f"SELECT * FROM read_parquet('{table_uri(path, 'crash_features')}')").df()


DAYS = {1: "Sun", 2: "Mon", 3: "Tue", 4: "Wed", 5: "Thu", 6: "Fri", 7: "Sat"}
MONTHS = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
          7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"}

try:
    gold = published_gold()
except NoPublishedGold:
    st.title("Deep dive")
    st.info("No Gold data has been published yet. Run the pipeline (build, check and publish Gold) first.")
    st.stop()

df_all = load_features(gold["path"])

# Sidebar filters
st.sidebar.header("Filters")

# Gold keeps the full history (back to 2015 for amended old reports); default to 2026 so the
# time-based charts stay readable
DEFAULT_START = date(2026, 1, 1)
first_day = df_all["crash_date"].min().date()
last_day = max(date.today(), df_all["crash_date"].max().date())
picked = st.sidebar.date_input(
    "Crash date range", value=(max(DEFAULT_START, first_day), last_day),
    min_value=first_day, max_value=last_day,
)
if len(picked) != 2:  # the picker returns one date while a range is being chosen
    st.info("Pick an end date to apply the date range.")
    st.stop()
start, end = picked

month_range = st.sidebar.slider("Months", 1, 12, (1, 12))
weather_options = sorted(df_all["weather_condition"].dropna().unique())
weather = st.sidebar.multiselect("Weather", weather_options, placeholder="All weather")

df = df_all[df_all["crash_date"].dt.date.between(start, end)]
df = df[df["crash_month"].between(*month_range)]
if weather:
    df = df[df["weather_condition"].isin(weather)]

st.title("Deep dive")
st.caption(
    f"{len(df):,} crashes match the filters. The date range defaults to Jan 1, 2026 through today; "
    f"change it in the sidebar. {describe_version(gold)}."
)

if df.empty:
    st.warning("No crashes match these filters.")
    st.stop()


def rate_bar(col, title, min_crashes=200, top=10):
    """Horizontal bar of injury rate per category, for categories with enough crashes."""
    g = df.groupby(col).agg(crashes=("has_injury", "size"), rate=("has_injury", "mean")).reset_index()
    g = g[g["crashes"] >= min_crashes]
    g["rate"] *= 100
    g = g.sort_values("rate").tail(top)
    st.subheader(title)
    st.plotly_chart(
        px.bar(g, x="rate", y=col, orientation="h", hover_data=["crashes"],
               labels={"rate": "Injury rate (%)", col: ""}),
        width="stretch",
    )


# 1. When crashes happen: hour x day heatmap
st.subheader("When crashes happen (hour × day)")
heat = df.pivot_table(index="crash_day_of_week", columns="crash_hour",
                      values="crash_record_id", aggfunc="count", fill_value=0)
heat.index = heat.index.map(DAYS)
st.plotly_chart(
    px.imshow(heat, aspect="auto", color_continuous_scale="Blues",
              labels={"x": "Hour of day", "y": "", "color": "Crashes"}),
    width="stretch",
)

left, right = st.columns(2)

# 2. Crashes by month, split by injury
with left:
    st.subheader("Crashes by month")
    monthly = df.groupby(["crash_month", "has_injury"]).size().reset_index(name="crashes")
    monthly["month"] = monthly["crash_month"].map(MONTHS)
    monthly["outcome"] = monthly["has_injury"].map({0: "No injury", 1: "Injury"})
    st.plotly_chart(
        px.bar(monthly, x="month", y="crashes", color="outcome",
               category_orders={"month": list(MONTHS.values())}),
        width="stretch",
    )

# 3. Daily crashes with 7-day average
with right:
    st.subheader("Daily crashes (7-day average)")
    daily = df.groupby(df["crash_date"].dt.date).size().rename("crashes").to_frame()
    daily["7-day average"] = daily["crashes"].rolling(7).mean()
    daily = daily.reset_index(names="day")
    st.plotly_chart(
        px.line(daily, x="day", y=["crashes", "7-day average"], labels={"value": "Crashes", "variable": ""}),
        width="stretch",
    )

left, right = st.columns(2)

# 4. Injury rate by hour
with left:
    st.subheader("Injury rate by hour of day")
    by_hour = (df.groupby("crash_hour")["has_injury"].mean() * 100).reset_index()
    st.plotly_chart(
        px.line(by_hour, x="crash_hour", y="has_injury", markers=True,
                labels={"crash_hour": "Hour", "has_injury": "Injury rate (%)"}),
        width="stretch",
    )

# 5. Most common crash types
with right:
    st.subheader("Most common crash types")
    types = df["first_crash_type"].value_counts().head(10).sort_values().reset_index()
    types.columns = ["crash_type", "crashes"]
    st.plotly_chart(px.bar(types, x="crashes", y="crash_type", orientation="h",
                           labels={"crash_type": ""}), width="stretch")

left, right = st.columns(2)

# 6. Injury rate by crash type
with left:
    rate_bar("first_crash_type", "Injury rate by crash type")

# 7. Injury rate by speed limit
with right:
    st.subheader("Injury rate by posted speed limit")
    common = [15, 20, 25, 30, 35, 40, 45, 50, 55]
    spd = df[df["posted_speed_limit"].isin(common)]
    spd = spd.groupby("posted_speed_limit").agg(
        crashes=("has_injury", "size"), rate=("has_injury", "mean")).reset_index()
    spd["rate"] *= 100
    spd["speed"] = spd["posted_speed_limit"].astype(int).astype(str) + " mph"
    st.plotly_chart(
        px.bar(spd, x="speed", y="rate", hover_data=["crashes"],
               labels={"speed": "Speed limit", "rate": "Injury rate (%)"}),
        width="stretch",
    )

left, right = st.columns(2)

# 8. Injury rate by road surface
with left:
    rate_bar("roadway_surface_cond", "Injury rate by road surface", min_crashes=100)

# 9. Injury rate by traffic control
with right:
    rate_bar("traffic_control_device", "Injury rate by traffic control")

left, right = st.columns(2)

# 10. Injury rate by road type
with left:
    rate_bar("trafficway_type", "Injury rate by road type")

# 11. Vehicles involved
with right:
    st.subheader("Units involved per crash")
    units = df["num_units"].clip(upper=6).value_counts().sort_index().reset_index()
    units.columns = ["units", "crashes"]
    units["units"] = units["units"].astype(int).astype(str).replace({"6": "6+"})
    st.plotly_chart(px.bar(units, x="units", y="crashes",
                           labels={"units": "Vehicles / units involved"}), width="stretch")

# 12. Weekend and night vs the rest
st.subheader("Weekend and night crashes vs the rest")
compare = pd.DataFrame({
    "group": ["Weekday", "Weekend", "Daytime", "Night (10pm–4am)"],
    "rate": [
        df.loc[df["is_weekend"] == 0, "has_injury"].mean() * 100,
        df.loc[df["is_weekend"] == 1, "has_injury"].mean() * 100,
        df.loc[df["is_night"] == 0, "has_injury"].mean() * 100,
        df.loc[df["is_night"] == 1, "has_injury"].mean() * 100,
    ],
    "comparison": ["Day of week", "Day of week", "Time of day", "Time of day"],
})
st.plotly_chart(
    px.bar(compare, x="group", y="rate", color="comparison",
           labels={"group": "", "rate": "Injury rate (%)", "comparison": ""}),
    width="stretch",
)

# 13. Injury crash hotspots
st.subheader("Injury crash hotspots")
injury_points = df[(df["has_injury"] == 1)].dropna(subset=["latitude", "longitude"])
if len(injury_points) > 0:
    st.plotly_chart(
        px.density_map(injury_points, lat="latitude", lon="longitude", radius=6,
                       center={"lat": 41.84, "lon": -87.68}, zoom=9.5,
                       map_style="carto-darkmatter", height=600),
        width="stretch",
    )