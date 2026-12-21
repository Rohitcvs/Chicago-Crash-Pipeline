"""MLflow experiment tracking and model registry for the injury model.

    python -m common.model_store --list       registered versions, their gate result and aliases
    python -m common.model_store --rollback   swap the "champion" and "previous" aliases (run again to roll forward)

train.py logs one run per retrain and registers its model as a new version of
"chicago-injury-model". The validation gate (model_registry.gate_failures) is still the only
promotion rule; this module records its decision:
- passed: the version gets the "champion" alias, and the old champion becomes "previous"
- failed: the version is tagged validation_status=rejected with the reason; aliases don't move

The store comes from MLFLOW_TRACKING_URI (default sqlite:///mlflow.db) and artifacts go under
MLFLOW_ARTIFACT_ROOT (default ./mlartifacts), so it can point at a tracking server later.
"""
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import mlflow
import mlflow.artifacts
import mlflow.sklearn
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

EXPERIMENT = "chicago-injury-model"
MODEL_NAME = "chicago-injury-model"
CHAMPION, PREVIOUS = "champion", "previous"
# Types skops won't load unless trusted, reviewed for both candidate models in train.py:
# - TreePredictor: HistGradientBoosting's tree nodes
# - numpy.dtype: OneHotEncoder's output dtype (a data type description, no code)
SKOPS_TRUSTED_TYPES = [
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    "numpy.dtype",
]


class NothingToRollBackTo(Exception):
    pass


# --- connecting ----------------------------------------------------------------------------------

def tracking_uri():
    return os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")


def connect():
    """Point MLflow (tracking and registry) at the configured store and return a client."""
    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_registry_uri(tracking_uri())
    return MlflowClient()


def experiment_id(client):
    """The experiment's id, creating it on first use with artifacts under MLFLOW_ARTIFACT_ROOT.

    An experiment's artifact location is fixed when it is created. A local path is stored as an
    absolute file:// URI, so every container must mount the store at the same path (/mlflow).
    With a tracking server and no MLFLOW_ARTIFACT_ROOT, the server's own default is used.
    """
    exp = client.get_experiment_by_name(EXPERIMENT)
    if exp is not None:
        return exp.experiment_id
    root = os.getenv("MLFLOW_ARTIFACT_ROOT")
    if root is None and not tracking_uri().startswith("http"):
        root = "mlartifacts"
    if root is not None and "://" not in root:
        root = Path(root).resolve().as_uri()
    return client.create_experiment(EXPERIMENT, artifact_location=root)


# --- what one run records ------------------------------------------------------------------------

def git_commit():
    """Code version: $GIT_COMMIT (baked into the Docker image at build time), else git, else 'unknown'."""
    commit = os.getenv("GIT_COMMIT", "")
    if commit and commit != "unknown":
        return commit
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def build_params(model_name, pipeline, train, test, numeric, categorical, date_col="crash_date"):
    """Model type and hyperparameters, the time-based split, features and row counts."""
    estimator = pipeline.named_steps["model"]
    params = {
        "model_name": model_name,
        "model_type": type(estimator).__name__,
        **{f"model.{k}": v for k, v in sorted(estimator.get_params().items())},
        "train_start": f"{train[date_col].min():%Y-%m-%d %H:%M}",
        "train_end": f"{train[date_col].max():%Y-%m-%d %H:%M}",
        "test_start": f"{test[date_col].min():%Y-%m-%d %H:%M}",
        "test_end": f"{test[date_col].max():%Y-%m-%d %H:%M}",
        "features_numeric": ",".join(numeric),
        "features_categorical": ",".join(categorical),
        "n_features": len(numeric) + len(categorical),
        "train_rows": len(train),
        "test_rows": len(test),
        "total_rows": len(train) + len(test),
    }
    return params


def build_metrics(roc_auc, avg_precision, positive_rate):
    """Scores of the selected model. Random guessing scores the test set's injury rate in
    average precision, so lift_over_baseline says how many times better than chance it is."""
    return {
        "roc_auc": float(roc_auc),
        "avg_precision": float(avg_precision),
        "baseline_avg_precision": float(positive_rate),
        "lift_over_baseline": float(avg_precision / positive_rate) if positive_rate else 0.0,
    }


def build_tags(gold, s3_version, env=None):
    """Lineage: code version, data version (the published Gold run) and the Airflow run, if any."""
    env = os.environ if env is None else env
    tags = {
        "git_commit": git_commit(),
        "gold_run_id": gold["run_id"],
        "gold_published_at": gold["published_at"],
        "s3_model_version": s3_version,
    }
    if env.get("AIRFLOW_RUN_ID"):
        tags["airflow_run_id"] = env["AIRFLOW_RUN_ID"]
    return tags


def importance_figure(importance):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    top = importance.sort_values("importance")
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(top) + 1))
    ax.barh(top["feature"], top["importance"], color="#4c78a8")
    ax.set_xlabel("Drop in ROC AUC when shuffled")
    ax.set_title("Permutation importance")
    fig.tight_layout()
    return fig


def log_training_run(client, model, X_example, params, metrics, tags, importance, report):
    """Log one run and register its model as a new version. Returns (run_id, version).

    report is the same dict train.py saves as metrics.json; it is logged too, so the dashboard
    can show the scores of exactly the model it serves.
    """
    exp_id = experiment_id(client)
    with mlflow.start_run(experiment_id=exp_id, tags=tags) as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.log_dict(report, "metrics.json")
        with tempfile.TemporaryDirectory() as tmp:
            csv = Path(tmp) / "permutation_importance.csv"
            importance.to_csv(csv, index=False)
            mlflow.log_artifact(str(csv), "importance")
        fig = importance_figure(importance)
        mlflow.log_figure(fig, "importance/permutation_importance.png")
        fig.clf()

        example = X_example.head(5)
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            # Served predictions are injury probabilities, so the signature describes predict_proba
            pyfunc_predict_fn="predict_proba",
            signature=infer_signature(X_example, model.predict_proba(X_example)),
            input_example=example,
            registered_model_name=MODEL_NAME,
            # MLflow saves sklearn models with skops, which loads only types it knows are safe.
            # We only ever load models this trainer wrote to our own store, so trust exactly the
            # reviewed types above rather than everything skops reports.
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )
    version = str(info.registered_model_version)
    for key in ("gold_run_id", "git_commit", "s3_model_version"):
        client.set_model_version_tag(MODEL_NAME, version, key, tags[key])
    return run.info.run_id, version


# --- registry: aliases ---------------------------------------------------------------------------

def get_alias(client, alias):
    """The model version holding `alias`, or None (also when nothing is registered yet)."""
    try:
        return client.get_model_version_by_alias(MODEL_NAME, alias)
    except MlflowException as e:
        if e.error_code in ("RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE", "NOT_FOUND"):
            return None
        raise


def champion_auc(client):
    """The champion's ROC AUC (rounded like the gate's other input), or None if there is no champion."""
    champ = get_alias(client, CHAMPION)
    if champ is None:
        return None
    return round(client.get_run(champ.run_id).data.metrics["roc_auc"], 3)


def apply_gate(client, version, failures):
    """Record the gate's decision. Passed: champion moves here and the old one becomes previous."""
    version = str(version)
    if failures:
        client.set_model_version_tag(MODEL_NAME, version, "validation_status", "rejected")
        client.set_model_version_tag(MODEL_NAME, version, "rejection_reason", "; ".join(failures))
        return False
    old = get_alias(client, CHAMPION)
    if old is not None and str(old.version) != version:
        client.set_registered_model_alias(MODEL_NAME, PREVIOUS, str(old.version))
    client.set_registered_model_alias(MODEL_NAME, CHAMPION, version)
    client.set_model_version_tag(MODEL_NAME, version, "validation_status", "passed")
    return True


def rollback(client):
    """Swap champion and previous. Returns (new champion, new previous). Run again to roll forward."""
    champ, prev = get_alias(client, CHAMPION), get_alias(client, PREVIOUS)
    if champ is None or prev is None:
        raise NothingToRollBackTo("Rollback needs both a champion and a previous version")
    new_champion, new_previous = str(prev.version), str(champ.version)
    client.set_registered_model_alias(MODEL_NAME, CHAMPION, new_champion)
    client.set_registered_model_alias(MODEL_NAME, PREVIOUS, new_previous)
    return new_champion, new_previous


def format_versions(client):
    # search_model_versions doesn't fill in aliases, so ask for each alias directly
    alias_of = {}
    for alias in (CHAMPION, PREVIOUS):
        mv = get_alias(client, alias)
        if mv is not None:
            alias_of.setdefault(str(mv.version), []).append(alias)
    rows = []
    for mv in sorted(client.search_model_versions(f"name='{MODEL_NAME}'"), key=lambda m: -int(m.version)):
        auc = client.get_run(mv.run_id).data.metrics.get("roc_auc")
        rows.append((mv.version, mv.tags.get("validation_status", "-"),
                     f"{auc:.3f}" if auc is not None else "-", mv.tags.get("gold_run_id", "-"),
                     ",".join(alias_of.get(str(mv.version), []))))
    header = ("VERSION", "GATE", "ROC_AUC", "GOLD_RUN_ID", "ALIASES")
    widths = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
    return "\n".join("  ".join(str(v).ljust(w) for v, w in zip(row, widths)).rstrip() for row in [header, *rows])


def main():
    parser = argparse.ArgumentParser(description="MLflow registry for chicago-injury-model")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--list", action="store_true", help="list registered versions")
    group.add_argument("--rollback", action="store_true", help="swap the champion and previous aliases")
    args = parser.parse_args()
    client = connect()
    if args.list:
        print(format_versions(client))
        return
    try:
        champ, prev = rollback(client)
    except NothingToRollBackTo as e:
        sys.exit(f"Refusing to roll back: {e}")
    print(f"champion -> version {champ}, previous -> version {prev} (run --rollback again to undo)")


if __name__ == "__main__":
    main()
