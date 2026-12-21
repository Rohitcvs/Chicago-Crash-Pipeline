import json
import os
import tempfile

import boto3
import duckdb
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
from botocore.config import Config
from botocore.exceptions import ClientError

from common import model_store
from common.gold_store import NoPublishedGold, current_gold, describe_version, table_uri

S3_HOST = os.getenv("S3_ENDPOINT", "http://localhost:9000").removeprefix("http://")

st.set_page_config(page_title="Injury Model", layout="wide")


MODEL_BUCKET = "models"
MODEL_PREFIX = "injury_model/latest"  # fallback: the trainer copies each champion here too


@st.cache_resource
def get_s3():
    return boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT", "http://localhost:9000"),
        aws_access_key_id="rustfsadmin",
        aws_secret_access_key="rustfsadmin",
        region_name="us-east-1",
        config=Config(
            s3={"addressing_style": "path"},
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
        ),
    )


# ttl: re-check every 5 minutes so a promotion or rollback shows up without restarting the app
@st.cache_resource(ttl=300)
def load_model():
    """(model, metrics, source): the MLflow champion, or S3 latest/ if the registry has no champion.

    The champion alias is resolved once and the model is loaded by that version number, so the
    model and its metrics.json always come from the same version even if the alias moves meanwhile.
    """
    client = model_store.connect()
    champ = model_store.get_alias(client, model_store.CHAMPION)
    if champ is not None:
        model = model_store.mlflow.sklearn.load_model(f"models:/{model_store.MODEL_NAME}/{champ.version}")
        metrics = model_store.mlflow.artifacts.load_dict(f"runs:/{champ.run_id}/metrics.json")
        return model, metrics, (f"MLflow registry: models:/{model_store.MODEL_NAME}@{model_store.CHAMPION} "
                                f"(version {champ.version})")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "injury_model.joblib")
        get_s3().download_file(MODEL_BUCKET, f"{MODEL_PREFIX}/injury_model.joblib", path)
        model = joblib.load(path)
    obj = get_s3().get_object(Bucket=MODEL_BUCKET, Key=f"{MODEL_PREFIX}/metrics.json")
    return model, json.loads(obj["Body"].read()), (
        f"fallback s3://{MODEL_BUCKET}/{MODEL_PREFIX}/ (the MLflow registry has no champion yet)")


# Re-read the _current.json pointer at most every 5 minutes, so a new publish shows up without a restart
@st.cache_data(ttl=300)
def published_gold():
    return current_gold()


# Keyed by the run's path: a new publish is a new cache entry. max_entries limits memory use.
@st.cache_data(max_entries=6)
def load_options(path):
    """Most common values for each dropdown, from the published Gold feature table."""
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")
    con.execute(f"""
        CREATE SECRET rustfs (
            TYPE s3, KEY_ID 'rustfsadmin', SECRET 'rustfsadmin',
            ENDPOINT '{S3_HOST}', URL_STYLE 'path',
            USE_SSL false, REGION 'us-east-1'
        );
    """)
    df = con.execute(f"SELECT * FROM read_parquet('{table_uri(path, 'crash_features')}')").df()
    options = {}
    for col in CATEGORICAL:
        options[col] = df[col].fillna("MISSING").value_counts().head(15).index.tolist()
    return options


CATEGORICAL = ["weather_condition", "lighting_condition", "roadway_surface_cond",
               "traffic_control_device", "first_crash_type", "trafficway_type",
               "prim_contributory_cause"]
DAYS = {"Sunday": 1, "Monday": 2, "Tuesday": 3, "Wednesday": 4,
        "Thursday": 5, "Friday": 6, "Saturday": 7}

try:
    model, metrics, model_source = load_model()
except ClientError as e:
    # Only "not found" means the trainer hasn't run; other errors (e.g. bad credentials) should surface
    if e.response["Error"]["Code"] not in ("404", "NoSuchKey", "NoSuchBucket"):
        raise
    st.title("Injury prediction model")
    st.info(
        "No trained model found: the MLflow registry has no champion and "
        f"s3://{MODEL_BUCKET}/{MODEL_PREFIX}/ is empty. "
        "Run the trainer first: `docker compose run --rm trainer`"
    )
    st.stop()
try:
    gold = published_gold()
except NoPublishedGold:
    st.title("Injury prediction model")
    st.info("No Gold data has been published yet. Run the pipeline (build, check and publish Gold) first.")
    st.stop()

options = load_options(gold["path"])

st.title("Injury prediction model")
st.caption(
    f"Predicts whether a crash involves an injury. Trained on {metrics['train_rows']:,} older crashes, "
    f"tested on the {metrics['test_rows']:,} most recent ones. "
    f"Model trained on data version {metrics.get('gold_run_id', 'unknown (trained before lineage was recorded)')}; "
    f"dropdown options from {describe_version(gold)[0].lower() + describe_version(gold)[1:]}."
)
st.caption(f"Serving model from {model_source}.")

# Model scores
best = metrics["best_model"]
c1, c2, c3 = st.columns(3)
c1.metric("Best model", best)
c2.metric("ROC AUC", f"{metrics['results'][best]['roc_auc']:.3f}")
# Random guessing scores the test set's injury rate; older metrics files don't record it
baseline = metrics.get("test_positive_rate")
c3.metric("Average precision", f"{metrics['results'][best]['avg_precision']:.3f}",
          help=f"Random guessing would score about {baseline:.3f}" if baseline is not None
          else "Random guessing would score about the test set's injury rate")

left, right = st.columns(2)

with left:
    st.subheader("Model comparison")
    comparison = pd.DataFrame(metrics["results"]).T.reset_index(names="model")
    st.dataframe(comparison, hide_index=True, width="stretch")

with right:
    st.subheader("What drives injury risk")
    imp = pd.DataFrame(metrics["importance"]).head(8).sort_values("importance")
    st.plotly_chart(
        px.bar(imp, x="importance", y="feature", orientation="h",
               labels={"importance": "Drop in ROC AUC when shuffled"}),
        width="stretch",
    )

st.divider()

# Predictor
st.subheader("Try it: predict injury risk")

with st.form("predict"):
    a, b, c = st.columns(3)
    with a:
        first_crash_type = st.selectbox("Crash type", options["first_crash_type"])
        prim_cause = st.selectbox("Primary cause", options["prim_contributory_cause"])
        num_units = st.number_input("Vehicles / units involved", 1, 10, 2)
    with b:
        weather = st.selectbox("Weather", options["weather_condition"])
        lighting = st.selectbox("Lighting", options["lighting_condition"])
        surface = st.selectbox("Road surface", options["roadway_surface_cond"])
    with c:
        trafficway = st.selectbox("Road type", options["trafficway_type"])
        control = st.selectbox("Traffic control", options["traffic_control_device"])
        speed = st.slider("Posted speed limit (mph)", 5, 70, 30, step=5)

    d, e, f = st.columns(3)
    hour = d.slider("Hour of day", 0, 23, 17)
    day_name = e.selectbox("Day of week", list(DAYS))
    month = f.slider("Month", 1, 12, 6)

    submitted = st.form_submit_button("Predict")

if submitted:
    day = DAYS[day_name]
    row = pd.DataFrame([{
        "crash_hour": hour,
        "crash_day_of_week": day,
        "crash_month": month,
        "is_weekend": int(day in (1, 7)),
        "is_night": int(hour >= 22 or hour <= 4),
        "posted_speed_limit": speed,
        "num_units": num_units,
        "weather_condition": weather,
        "lighting_condition": lighting,
        "roadway_surface_cond": surface,
        "traffic_control_device": control,
        "first_crash_type": first_crash_type,
        "trafficway_type": trafficway,
        "prim_contributory_cause": prim_cause,
    }])
    risk = model.predict_proba(row)[0, 1]

    st.metric("Predicted injury risk", f"{risk:.0%}")
    st.progress(float(risk))
    if risk >= 0.5:
        st.warning("Higher than typical. The model would flag this crash as likely to involve an injury.")
    else:
        st.success("Lower risk. The model would not flag this crash.")
    st.caption("Risk scores come from a class-balanced model, so they run higher than the real 17% base rate. "
               "Use them to compare scenarios rather than as exact probabilities.")