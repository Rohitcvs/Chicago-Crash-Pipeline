import json
import os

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

S3_HOST = os.getenv("S3_ENDPOINT", "http://localhost:9000").removeprefix("http://")

# 1. Load the Gold feature table from RustFS
con = duckdb.connect()
con.execute("INSTALL httpfs; LOAD httpfs;")
con.execute(f"""
    CREATE SECRET rustfs (
        TYPE s3, KEY_ID 'rustfsadmin', SECRET 'rustfsadmin',
        ENDPOINT '{S3_HOST}', URL_STYLE 'path',
        USE_SSL false, REGION 'us-east-1'
    );
""")
df = con.execute("SELECT * FROM read_parquet('s3://gold/crash_features.parquet')").df()
print(f"Loaded {len(df):,} crashes, {df['has_injury'].mean():.1%} with injuries")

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
for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)

    auc = roc_auc_score(y_test, proba)
    ap = average_precision_score(y_test, proba)
    results[name] = {"roc_auc": round(auc, 3), "avg_precision": round(ap, 3)}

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

# 6. Save the model and its metrics
joblib.dump(best, "ml/injury_model.joblib")
with open("ml/metrics.json", "w") as f:
    json.dump({
        "best_model": best_name,
        "results": results,
        "train_rows": len(train),
        "test_rows": len(test),
        # Share of test crashes with an injury = the average precision of random guessing
        "test_positive_rate": round(float(y_test.mean()), 3),
        "importance": importance.round(4).to_dict(orient="records"),
    }, f, indent=2)
print("\nSaved ml/injury_model.joblib and ml/metrics.json")

# 7. Upload both to object storage so any container (dashboard, Airflow tasks) can load them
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
for name in ["injury_model.joblib", "metrics.json"]:
    s3.upload_file(f"ml/{name}", "models", f"injury_model/{name}")
print("Uploaded to s3://models/injury_model/")