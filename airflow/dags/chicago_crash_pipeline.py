"""
Chicago crash pipeline: daily orchestration of the batch jobs.

    extract >> wait_for_transformer >> build_gold >> check_gold >> publish_gold >> train_model

- extract: runs the Go extractor in incremental mode. It loads only records changed since the
  last successful run (tracked by a watermark in the Bronze bucket), saves them to Bronze and
  announces each file on the RabbitMQ `bronze_files` queue.
- wait_for_transformer: the always-on transformer service MERGEs each Bronze file into the
  Silver Delta table. This sensor waits until the queue is drained (nothing waiting or in progress).
- build_gold, check_gold, publish_gold: write -> audit -> publish. build_gold writes a new
  run folder (s3://gold/runs/<run_id>/) that nobody reads yet; check_gold audits that folder;
  publish_gold switches s3://gold/_current.json to it. A failed audit stops the run and leaves
  the published Gold (what the dashboard and trainer read) untouched.
- train_model: retrains the injury model on the published Gold, logs an MLflow run and registers
  the model as a new version of chicago-injury-model. Only if it passes the validation gate does
  it get the "champion" alias (and a copy in s3://models/injury_model/latest/).

Every task runs in its own container from the project's images, on the Compose network,
so Airflow only schedules and monitors the work and needs none of the pipeline's libraries.
"""
import os
from datetime import datetime, timedelta, timezone

import requests
from airflow.providers.docker.operators.docker import DockerOperator
from airflow.sdk import DAG, task
from docker.types import Mount

# Compose network; the project name is pinned with `name:` in docker-compose.yml
NETWORK = "chicago-crash-pipeline_default"
S3_ENDPOINT = "http://rustfs:9000"
QUEUE_API = "http://rabbitmq:15672/api/queues/%2F/bronze_files"  # %2F = default vhost "/"

# The same RUN_ID for build, check and publish, so all three work on one Gold run folder.
# "{{ run_id }}" is filled in by Airflow at run time; each service sanitizes it identically for S3.
GOLD_RUN_ENV = {"S3_ENDPOINT": S3_ENDPOINT, "RUN_ID": "{{ run_id }}"}

# MLflow store: the named volume from docker-compose.yml (Airflow starts sibling containers, so it
# mounts the volume by name rather than a host path). AIRFLOW_RUN_ID is tagged on the MLflow run.
MLFLOW_VOLUME = "chicago-crash-pipeline_mlflow_data"
TRAIN_ENV = {
    "S3_ENDPOINT": S3_ENDPOINT,
    "MLFLOW_TRACKING_URI": "sqlite:////mlflow/mlflow.db",
    "MLFLOW_ARTIFACT_ROOT": "/mlflow/mlartifacts",
    "MLFLOW_DISABLE_AGENT_HINT": "1",
    "GIT_PYTHON_REFRESH": "quiet",
    "AIRFLOW_RUN_ID": "{{ run_id }}",
}

# Shared settings for every containerised task
docker_defaults = dict(
    docker_url="unix://var/run/docker.sock",
    network_mode=NETWORK,
    auto_remove="success",  # remove containers that succeed, keep failed ones for debugging
    mount_tmp_dir=False,    # the Airflow container's temp dir doesn't exist on the Docker host
)

default_args = {
    "owner": "data-eng",
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}

with DAG(
    dag_id="chicago_crash_pipeline",
    description="Extract crashes, wait for Silver, rebuild Gold, retrain the injury model",
    schedule="@daily",
    start_date=datetime(2026, 12, 1, tzinfo=timezone.utc),
    catchup=False,      # don't backfill a run for every missed day
    max_active_runs=1,  # never let two runs write to the same buckets at once
    default_args=default_args,
    tags=["chicago", "crashes", "etl", "ml"],
    doc_md=__doc__,
) as dag:

    extract = DockerOperator(
        task_id="extract",
        image="crash-extractor",
        command=["-mode", "incremental"],  # only records changed since the last run's watermark
        environment={
            "S3_ENDPOINT": S3_ENDPOINT,
            "RABBITMQ_URL": "amqp://guest:guest@rabbitmq:5672/",
        },
        # Not templated and hidden in the UI, so the token isn't exposed
        private_environment={"SOCRATA_APP_TOKEN": os.getenv("SOCRATA_APP_TOKEN", "")},
        **docker_defaults,
    )

    @task.sensor(poke_interval=30, timeout=30 * 60, mode="reschedule")
    def wait_for_transformer() -> bool:
        """Succeed once the transformer has processed every Bronze file."""
        resp = requests.get(QUEUE_API, auth=("guest", "guest"), timeout=10)
        resp.raise_for_status()
        queue = resp.json()
        ready = queue.get("messages_ready")
        unacked = queue.get("messages_unacknowledged")
        print(f"bronze_files: {ready} ready, {unacked} unacknowledged")
        return ready == 0 and unacked == 0

    build_gold = DockerOperator(
        task_id="build_gold",
        image="crash-python",
        command="python gold/build_gold.py",
        environment=GOLD_RUN_ENV,
        **docker_defaults,
    )

    # Audit the new run before anyone can read it; a failing check stops the run here
    check_gold = DockerOperator(
        task_id="check_gold",
        image="crash-python",
        command="python quality/check_gold.py",
        environment=GOLD_RUN_ENV,
        retries=0,  # a failed data check is deterministic; retrying in 5 minutes won't change it
        **docker_defaults,
    )

    # Make the audited run visible to readers (one atomic pointer write); default retries are fine
    publish_gold = DockerOperator(
        task_id="publish_gold",
        image="crash-python",
        command="python gold/publish_gold.py",
        environment=GOLD_RUN_ENV,
        **docker_defaults,
    )

    train_model = DockerOperator(
        task_id="train_model",
        image="crash-python",
        command="python ml/train.py",
        environment=TRAIN_ENV,
        mounts=[Mount(source=MLFLOW_VOLUME, target="/mlflow", type="volume")],
        **docker_defaults,
    )

    extract >> wait_for_transformer() >> build_gold >> check_gold >> publish_gold >> train_model
