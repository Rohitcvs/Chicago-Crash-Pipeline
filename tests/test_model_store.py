"""MLflow tracking and registry: what a run records, gate-driven aliases and rollback.

Each test gets its own throwaway SQLite store and artifact folder under tmp_path.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import model_store

NUMERIC = ["crash_hour", "num_units"]
CATEGORICAL = ["first_crash_type"]
GOLD = {"run_id": "scheduled__2026-12-20T00-00-00-00-00", "published_at": "2026-12-20T00:05:00Z"}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    monkeypatch.setenv("MLFLOW_ARTIFACT_ROOT", str(tmp_path / "mlartifacts"))
    monkeypatch.setenv("GIT_COMMIT", "abc1234")
    monkeypatch.setenv("AIRFLOW_RUN_ID", "scheduled__2026-12-20T00:00:00+00:00")
    return model_store.connect()


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame({
        "crash_date": pd.date_range("2026-01-01", periods=n, freq="h"),
        "crash_hour": rng.integers(0, 24, n),
        "num_units": rng.integers(1, 4, n),
        "first_crash_type": rng.choice(["PEDESTRIAN", "REAR END", "PARKED MOTOR VEHICLE"], n),
    })
    df["has_injury"] = (df["first_crash_type"] == "PEDESTRIAN").astype(int)
    train, test = df.iloc[:320], df.iloc[320:]
    model = Pipeline([
        ("prep", ColumnTransformer([("num", "passthrough", NUMERIC),
                                    ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])),
        ("model", HistGradientBoostingClassifier(max_iter=20, random_state=0)),
    ]).fit(train[NUMERIC + CATEGORICAL], train["has_injury"])
    return model, train, test


def log_run(client, data, roc_auc=0.81):
    model, train, test = data
    importance = pd.DataFrame({"feature": NUMERIC + CATEGORICAL, "importance": [0.01, 0.0, 0.2]})
    return model_store.log_training_run(
        client, model, train[NUMERIC + CATEGORICAL],
        params=model_store.build_params("Gradient boosting", model, train, test, NUMERIC, CATEGORICAL),
        metrics=model_store.build_metrics(roc_auc, 0.55, 0.185),
        tags=model_store.build_tags(GOLD, "20261220T000500Z"),
        importance=importance, report={"best_model": "Gradient boosting"},
    )


def aliases(client):
    found = [model_store.get_alias(client, a) for a in (model_store.CHAMPION, model_store.PREVIOUS)]
    return tuple(str(mv.version) if mv else None for mv in found)


def test_run_records_params_metrics_tags_and_artifacts(client, data):
    run_id, version = log_run(client, data)
    run = client.get_run(run_id)

    assert client.get_experiment(run.info.experiment_id).name == "chicago-injury-model"
    p = run.data.params
    assert p["model_type"] == "HistGradientBoostingClassifier"
    assert p["model.max_iter"] == "20" and p["model.learning_rate"] == "0.1"
    assert p["train_start"] == "2026-01-01 00:00" and p["train_end"] == "2026-01-14 07:00"
    assert p["test_start"] == "2026-01-14 08:00"
    assert p["features_numeric"] == "crash_hour,num_units" and p["features_categorical"] == "first_crash_type"
    assert (p["train_rows"], p["test_rows"], p["total_rows"]) == ("320", "80", "400")

    m = run.data.metrics
    assert m["roc_auc"] == 0.81 and m["avg_precision"] == 0.55 and m["baseline_avg_precision"] == 0.185
    assert m["lift_over_baseline"] == pytest.approx(0.55 / 0.185)

    t = run.data.tags
    assert t["git_commit"] == "abc1234"
    assert t["gold_run_id"] == GOLD["run_id"]
    assert t["airflow_run_id"] == "scheduled__2026-12-20T00:00:00+00:00"

    files = {a.path for a in client.list_artifacts(run_id)}
    assert {"metrics.json", "importance"} <= files
    assert {a.path for a in client.list_artifacts(run_id, "importance")} == {
        "importance/permutation_importance.csv", "importance/permutation_importance.png"}

    mv = client.get_model_version(model_store.MODEL_NAME, version)
    assert mv.run_id == run_id and mv.tags["gold_run_id"] == GOLD["run_id"]
    info = model_store.mlflow.models.get_model_info(f"models:/{model_store.MODEL_NAME}/{version}")
    assert info.signature.inputs.input_names() == NUMERIC + CATEGORICAL
    assert info.saved_input_example_info is not None


def test_airflow_tag_only_under_airflow(monkeypatch):
    monkeypatch.setenv("GIT_COMMIT", "abc1234")
    assert "airflow_run_id" not in model_store.build_tags(GOLD, "v", env={})


def test_empty_registry_has_no_champion(client):
    assert model_store.get_alias(client, model_store.CHAMPION) is None
    assert model_store.champion_auc(client) is None


def test_passing_model_becomes_champion_and_old_one_previous(client, data):
    _, v1 = log_run(client, data, roc_auc=0.81)
    assert model_store.apply_gate(client, v1, failures=[])
    assert aliases(client) == (v1, None)
    assert model_store.champion_auc(client) == 0.81

    _, v2 = log_run(client, data, roc_auc=0.815)
    model_store.apply_gate(client, v2, failures=[])
    assert aliases(client) == (v2, v1)
    assert client.get_model_version(model_store.MODEL_NAME, v2).tags["validation_status"] == "passed"


def test_failing_model_is_registered_but_champion_stays(client, data):
    _, v1 = log_run(client, data)
    model_store.apply_gate(client, v1, failures=[])
    _, v2 = log_run(client, data, roc_auc=0.70)

    assert not model_store.apply_gate(client, v2, failures=["ROC AUC 0.700 is below the minimum of 0.780"])

    assert aliases(client) == (v1, None)
    tags = client.get_model_version(model_store.MODEL_NAME, v2).tags
    assert tags["validation_status"] == "rejected"
    assert tags["rejection_reason"] == "ROC AUC 0.700 is below the minimum of 0.780"
    assert client.get_model_version(model_store.MODEL_NAME, v2).aliases == []


def test_rollback_to_previous_and_forward_again(client, data):
    _, v1 = log_run(client, data)
    model_store.apply_gate(client, v1, failures=[])
    _, v2 = log_run(client, data)
    model_store.apply_gate(client, v2, failures=[])

    assert model_store.rollback(client) == (v1, v2)
    assert aliases(client) == (v1, v2)
    listing = model_store.format_versions(client).splitlines()
    assert listing[1].split()[0] == v2 and listing[1].endswith("previous")
    assert listing[2].split()[0] == v1 and listing[2].endswith("champion")
    # What the dashboard loads follows the alias
    model = model_store.mlflow.sklearn.load_model(f"models:/{model_store.MODEL_NAME}@champion")
    assert hasattr(model, "predict_proba")
    assert str(client.get_model_version_by_alias(model_store.MODEL_NAME, "champion").version) == v1

    model_store.rollback(client)
    assert aliases(client) == (v2, v1)


def test_rollback_needs_a_previous_version(client, data):
    _, v1 = log_run(client, data)
    model_store.apply_gate(client, v1, failures=[])
    with pytest.raises(model_store.NothingToRollBackTo):
        model_store.rollback(client)


def test_both_candidate_models_can_be_logged_and_loaded(client, data):
    """train.py picks whichever candidate scores best, so both must survive skops serialization.
    Built like train.py's pipelines (one-hot with min_frequency, scaler and imputer for logistic)."""
    _, train, test = data
    X, y = train[NUMERIC + CATEGORICAL], train["has_injury"]
    one_hot = OneHotEncoder(handle_unknown="ignore", min_frequency=5, sparse_output=False)
    logistic = Pipeline([
        ("prep", ColumnTransformer([
            ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC),
            ("cat", one_hot, CATEGORICAL),
        ])),
        ("model", LogisticRegression(max_iter=500, class_weight="balanced")),
    ]).fit(X, y)
    _, version = log_run(client, (logistic, train, test))
    loaded = model_store.mlflow.sklearn.load_model(f"models:/{model_store.MODEL_NAME}/{version}")
    assert np.allclose(loaded.predict_proba(X.head(20)), logistic.predict_proba(X.head(20)))
