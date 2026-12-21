import json
import os
import sys
import tempfile
from datetime import datetime, timezone

import boto3
import duckdb
import joblib
import pandas as pd
from botocore.config import Config
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import model_store
from common.gold_store import current_gold, table_uri
from model_registry import gate_failures, versions_to_delete

S3_HOST = os.getenv("S3_ENDPOINT", "http://localhost:9000").removeprefix("http://")

# Model validation gate: a new model replaces the live one (latest/) only if it passes both checks.
MIN_ROC_AUC = 0.78   # absolute floor: random guessing scores 0.5, recent models score about 0.81
MAX_AUC_DROP = 0.01  # largest allowed drop below the current latest model's ROC AUC
KEEP_VERSIONS = 30   # versions kept under versions/ (the one latest/ came from is never deleted)

MODEL_BUCKET = "models"
MODEL_PREFIX = "injury_model"  # versions/<UTC timestamp>/ for every run, latest/ for the live model

# 1. Load the published Gold feature table (via the _current.json pointer, never a run folder directly)
gold = current_gold()
con = duckdb.connect()
con.execute("INSTALL httpfs; LOAD httpfs;")
con.execute(f"""
    CREATE SECRET rustfs (
        TYPE s3, KEY_ID 'rustfsadmin', SECRET 'rustfsadmin',
        ENDPOINT '{S3_HOST}', URL_STYLE 'path',
        USE_SSL false, REGION 'us-east-1'
    );
""")
df = con.execute(f"SELECT * FROM read_parquet('{table_uri(gold['path'], 'crash_features')}')").df()
print(f"Loaded {len(df):,} crashes from Gold run {gold['run_id']}, {df['has_injury'].mean():.1%} with injuries")

NUMERIC = ["crash_hour", "crash_day_of_week", "crash_month", "is_weekend",
           "is_night", "posted_speed_limit", "num_units"]
CATEGORICAL = ["weather_condition", "lighting_condition", "roadway_surface_cond",
               "traffic_control_device", "first_crash_type", "trafficway_type",
               "prim_contributory_cause"]
TARGET = "has_injury"

df[CATEGORICAL] = df[CATEGORICAL].fillna("MISSING")

# 2. Time-based split: train on older crashes, test on the newest 20%
df = df.sort_values("crash_date")
cutoff = int(len(df) * 0.8)
train, test = df.iloc[:cutoff], df.iloc[cutoff:]
print(f"Train: {len(train):,} crashes up to {train['crash_date'].max():%b %d, %Y}")
print(f"Test:  {len(test):,} crashes after that\n")

X_train, y_train = train[NUMERIC + CATEGORICAL], train[TARGET]
X_test, y_test = test[NUMERIC + CATEGORICAL], test[TARGET]

one_hot = OneHotEncoder(handle_unknown="ignore", min_frequency=50, sparse_output=False)

# 3. Two models to compare
models = {
    "Logistic regression": Pipeline([
        ("prep", ColumnTransformer([
            ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())]), NUMERIC),
            ("cat", one_hot, CATEGORICAL),
        ])),
        ("model", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ]),
    "Gradient boosting": Pipeline([
        ("prep", ColumnTransformer([
            ("num", "passthrough", NUMERIC),
            ("cat", one_hot, CATEGORICAL),
        ])),
        ("model", HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.1, class_weight="balanced", random_state=42)),
    ]),
}

results = {}
unrounded = {}  # exact scores for MLflow; results (rounded) feeds metrics.json and the gate
for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)

    auc = roc_auc_score(y_test, proba)
    ap = average_precision_score(y_test, proba)
    results[name] = {"roc_auc": round(auc, 3), "avg_precision": round(ap, 3)}
    unrounded[name] = (auc, ap)

    print(f"=== {name} ===")
    print(f"ROC AUC: {auc:.3f}   Average precision: {ap:.3f}")
    print(classification_report(y_test, pred, target_names=["No injury", "Injury"], digits=3))

# 4. Keep the best model
best_name = max(results, key=lambda n: results[n]["roc_auc"])
best = models[best_name]
print(f"Best model: {best_name}")

# 5. Which inputs matter most? (permutation importance on a 5,000-crash sample)
sample = test.sample(5000, random_state=42)
imp = permutation_importance(
    best, sample[NUMERIC + CATEGORICAL], sample[TARGET],
    scoring="roc_auc", n_repeats=5, random_state=42,
)
importance = (
    pd.DataFrame({"feature": NUMERIC + CATEGORICAL, "importance": imp.importances_mean})
    .sort_values("importance", ascending=False)
)
print("\nMost important features:")
print(importance.head(8).to_string(index=False))

# 6. Save this run as an immutable version, promoted or not, so every model stays traceable.
# Files go to a temp folder first: ml/metrics.json in the repo is a committed snapshot and is not
# overwritten by training runs.
version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
metrics = {
    "version": version,
    # Data lineage: the exact Gold run this model was trained on
    "gold_run_id": gold["run_id"],
    "gold_published_at": gold["published_at"],
    "best_model": best_name,
    "results": results,
    "train_rows": len(train),
    "test_rows": len(test),
    # Share of test crashes with an injury = the average precision of random guessing
    "test_positive_rate": round(float(y_test.mean()), 3),
    "importance": importance.round(4).to_dict(orient="records"),
}

s3 = boto3.client(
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


def upload(folder, files):
    # Model first, metrics last: metrics.json appearing means the pair is complete
    for name in ["injury_model.joblib", "metrics.json"]:
        s3.upload_file(files[name], MODEL_BUCKET, f"{MODEL_PREFIX}/{folder}/{name}")


def current_latest_metrics():
    """Metrics of the live model, or None if nothing has been promoted yet."""
    try:
        obj = s3.get_object(Bucket=MODEL_BUCKET, Key=f"{MODEL_PREFIX}/latest/metrics.json")
    except s3.exceptions.NoSuchKey:
        return None
    return json.loads(obj["Body"].read())


def prune_versions(protected):
    """Keep the newest KEEP_VERSIONS versions, plus `protected` (the one latest/ came from)."""
    prefix = f"{MODEL_PREFIX}/versions/"
    paginator = s3.get_paginator("list_objects_v2")
    versions = [
        p["Prefix"].removeprefix(prefix).rstrip("/")
        for page in paginator.paginate(Bucket=MODEL_BUCKET, Prefix=prefix, Delimiter="/")
        for p in page.get("CommonPrefixes", [])
    ]
    old = versions_to_delete(versions, KEEP_VERSIONS, protected)
    for v in old:
        for page in paginator.paginate(Bucket=MODEL_BUCKET, Prefix=f"{prefix}{v}/"):
            for obj in page.get("Contents", []):
                s3.delete_object(Bucket=MODEL_BUCKET, Key=obj["Key"])
    print(f"Version retention: {len(versions) - len(old)} kept, {len(old)} deleted (limit {KEEP_VERSIONS})")


with tempfile.TemporaryDirectory() as tmp:
    files = {"injury_model.joblib": os.path.join(tmp, "injury_model.joblib"),
             "metrics.json": os.path.join(tmp, "metrics.json")}
    joblib.dump(best, files["injury_model.joblib"])
    with open(files["metrics.json"], "w") as f:
        json.dump(metrics, f, indent=2)

    upload(f"versions/{version}", files)
    print(f"\nSaved version s3://{MODEL_BUCKET}/{MODEL_PREFIX}/versions/{version}/")

    # 7. Track the run in MLflow and register the model as a new version (not promoted yet)
    client = model_store.connect()
    run_id, mv = model_store.log_training_run(
        client, best, X_train,
        params=model_store.build_params(best_name, best, train, test, NUMERIC, CATEGORICAL),
        metrics=model_store.build_metrics(*unrounded[best_name], y_test.mean()),
        tags=model_store.build_tags(gold, version),
        importance=importance, report=metrics,
    )
    print(f"MLflow: run {run_id} in experiment '{model_store.EXPERIMENT}', "
          f"registered as {model_store.MODEL_NAME} version {mv} ({model_store.tracking_uri()})")

    # 8. Validation gate (rules in model_registry.gate_failures). The model to beat is the MLflow
    # champion; before anything has been promoted in MLflow, it is the S3 latest/ model.
    new_auc = results[best_name]["roc_auc"]
    current_auc = model_store.champion_auc(client)
    current = current_latest_metrics()
    if current_auc is not None:
        print(f"Current champion: version {model_store.get_alias(client, model_store.CHAMPION).version}, "
              f"ROC AUC {current_auc:.3f}")
    elif current is not None:
        current_auc = current["results"][current["best_model"]]["roc_auc"]
        print(f"No MLflow champion yet; comparing with S3 latest/ (version {current.get('version', 'unknown')}, "
              f"ROC AUC {current_auc:.3f})")
    else:
        print("No champion and no model in latest/ yet, so the comparison check is skipped")
    failures = gate_failures(new_auc, current_auc, MIN_ROC_AUC, MAX_AUC_DROP)
    model_store.apply_gate(client, mv, failures)

    if failures:
        print(f"Validation gate FAILED. Version {mv} is registered as rejected; champion unchanged:")
        for reason in failures:
            print(f"  - {reason}")
        prune_versions(protected=current.get("version") if current else None)
        sys.exit(1)  # non-zero exit marks the Airflow task as failed

    # 9. Promote: champion alias in MLflow, plus the S3 latest/ copy the dashboard falls back to
    upload("latest", files)
    print(f"Validation gate passed (ROC AUC {new_auc:.3f}). Version {mv} is now '{model_store.CHAMPION}'; "
          f"also copied to s3://{MODEL_BUCKET}/{MODEL_PREFIX}/latest/")
    prune_versions(protected=version)
