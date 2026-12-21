# Chicago Crash Pipeline

An end-to-end data pipeline that ingests 100,000 Chicago traffic crash records into a Bronze/Silver/Gold medallion architecture, serves them in a Streamlit dashboard, and trains a model to predict which crashes involve injuries.

## Architecture

```mermaid
flowchart LR
    API[Chicago Data Portal API] --> EX[Go extractor]
    EX -->|raw JSON| BR[(Bronze bucket<br/>RustFS)]
    EX -->|file key| Q[[RabbitMQ<br/>bronze_files]]
    Q --> TR[Python transformer]
    BR --> TR
    TR -->|cleaned Parquet| SI[(Silver bucket)]
    SI --> DK[DuckDB]
    DK -->|write| RUN[(Gold run folder<br/>runs/run_id)]
    RUN --> QC{Quality checks}
    QC -->|pass| PUB[[_current.json<br/>pointer]]
    PUB -->|read| DB[Streamlit dashboard]
    PUB -->|read| ML[ML training]
    ML -->|every run| MF[(MLflow<br/>runs + registry)]
    ML -->|gate passed: champion| MF
    MF -->|models:/...@champion| DB
    ML -.->|fallback copy| MO[(Models bucket<br/>latest/)]
    AF{{Airflow DAG<br/>daily}} -.->|1. extract| EX
    AF -.->|2. wait for queue| Q
    AF -.->|3. build Gold| DK
    AF -.->|4. check Gold| QC
    AF -.->|5. publish| PUB
    AF -.->|6. train| ML
```

Solid arrows show data flow. Dotted arrows show what Airflow triggers or watches.

- **Extract (Go):** reads the [Traffic Crashes dataset](https://data.cityofchicago.org/resource/85ca-t3if.json) in one of two modes:
  - **`-mode full`:** the initial backfill, the newest 100,000 crashes (10 pages × 10,000).
  - **`-mode incremental` (default):** only records created or amended since the last run, tracked by a watermark.

  Each raw page is saved to the `bronze` bucket, and a persistent message with its key is published to the `bronze_files` queue.
- **Transform (Python):** consumes the queue, reads each Bronze file, keeps 22 relevant columns, fixes types, removes duplicates, and treats 0/0 coordinates as missing. Rows that fail validation (missing ID or date, non-numeric values, impossible values) are moved to a quarantine area with a reason instead of being dropped. It also keeps the source's last-updated time as `source_updated_at`. The result is written as Parquet to `silver`.
- **Gold (DuckDB, write -> audit -> publish):** reads all Silver Parquet directly over S3 and keeps the most recently updated version of each `crash_record_id`. It writes three tables into a new run folder, `s3://gold/runs/<run_id>/`, which nothing reads yet. The quality checks audit that folder, and only then is it published by updating the pointer `s3://gold/_current.json`, which every reader follows. The three tables:
  - `crash_features`: one row per crash with engineered features (`is_weekend`, `is_night`, `has_injury`)
  - `daily_summary`: crashes, injuries and fatalities per day
  - `cause_summary`: crash count and injury rate per primary cause
- **ML (scikit-learn):** trains logistic regression and gradient boosting on `crash_features` to predict `has_injury`, keeps the model with the higher ROC AUC, and logs the run to MLflow, registering the model as a new version of `chicago-injury-model`. A validation gate decides whether that version gets the `champion` alias, which is the model the dashboard serves. See [Experiment tracking (MLflow)](#experiment-tracking-mlflow).
- **Dashboard (Streamlit):** three pages:
  - **Overview:** daily trend, causes, time of day, weather, lighting and a crash map, with a date range filter
  - **Injury Model:** model comparison, feature importance and an interactive risk predictor
  - **Deep Dive:** 13 charts with date range, month and weather filters

  Gold keeps the full history, including old crashes whose reports were amended recently, so the date filter defaults to Jan 1, 2026 through today.
- **Orchestration (Airflow):** a daily DAG runs extract, waits for the transformer to drain the queue, rebuilds Gold and retrains the model. Each step runs as its own container.

## Tech stack

| Area | Tools |
|---|---|
| Languages | Go, Python, SQL |
| Storage | RustFS (S3-compatible object storage), Parquet |
| Messaging | RabbitMQ (durable queue, persistent messages, manual acks) |
| Processing | pandas, DuckDB (httpfs extension) |
| ML | scikit-learn (logistic regression, histogram gradient boosting), MLflow (tracking and model registry), joblib |
| Dashboard | Streamlit, Plotly |
| Orchestration | Apache Airflow 3 (DockerOperator, sensors) |
| Infrastructure | Docker, Docker Compose (multi-stage Go build, shared Python image, healthchecks, one-shot bucket setup, profiles) |

## Quick start

**Prerequisites:** [Docker Desktop](https://www.docker.com/products/docker-desktop/).

```bash
git clone https://github.com/Rohitcvs/Chicago-Crash-Pipeline.git
cd Chicago-Crash-Pipeline
```

Optional: get a free [Socrata app token](https://dev.socrata.com/docs/app-tokens) for higher API rate limits, and put it in a `.env` file. The `.env` file is git-ignored.

```bash
echo "SOCRATA_APP_TOKEN=your_token_here" > .env
```

Run the pipeline:

```bash
docker compose up -d --build        # storage, queue, buckets, transformer, dashboard
docker compose run --rm extractor -mode full   # initial backfill: newest 100K crashes into Bronze
RUN=$(date -u +%Y%m%dT%H%M%SZ)                 # one id for the whole Gold run
docker compose run --rm -e RUN_ID=$RUN gold         # write: build Gold into runs/$RUN/
docker compose run --rm -e RUN_ID=$RUN check-gold   # audit: quality checks on that run
docker compose run --rm -e RUN_ID=$RUN publish-gold # publish: point _current.json at it
docker compose run --rm trainer                # train on published Gold, log to MLflow, champion if it passes the gate
```

In PowerShell, set the id with `$RUN = (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ")` and use `$RUN` the same way.

Then open the dashboard at **http://localhost:8501**.

To pick up new and amended crashes later, run the extractor without flags (incremental is the default), then repeat the three Gold steps with a new `RUN` id:

```bash
docker compose run --rm extractor   # only records changed since the last run
```

Notes:
- **Wait before building Gold:** the transformer processes files as they arrive. Run `docker compose logs -f transformer` to watch it finish every page, then build Gold.
- **Resuming a failed backfill:** if a full run fails partway, resume from the failed page, e.g. `docker compose run --rm extractor -mode full -start 4`. A failed incremental run needs no flag, because it simply starts again from the same watermark.
- **First incremental run:** with no watermark yet, it starts from `-since` (default: 7 days ago), e.g. `-since 2026-11-29`. Records already loaded by the backfill are deduplicated in Gold.

| Service | URL | Credentials |
|---|---|---|
| RustFS console | http://localhost:9001 | `rustfsadmin` / `rustfsadmin` |
| RabbitMQ management | http://localhost:15672 | `guest` / `guest` |
| MLflow UI | http://localhost:5000 | none |

These are default local development credentials only. Do not use them in a deployed environment.

### Running scripts without Docker

The Python scripts can also run directly on your machine against the Compose services (RustFS on `localhost:9000`, RabbitMQ on `localhost:5672`). Install `requirements.txt` into a Python 3.12 environment, then run from the project root with `PYTHONPATH=.` so the scripts can import the shared `common/` package (the Docker image sets `PYTHONPATH=/app` for the same reason).

```bash
export PYTHONPATH=.
RUN=$(date -u +%Y%m%dT%H%M%SZ)
RUN_ID=$RUN python gold/build_gold.py
RUN_ID=$RUN python quality/check_gold.py
RUN_ID=$RUN python gold/publish_gold.py
python ml/train.py
streamlit run dashboard/Overview.py
```

In PowerShell:

```powershell
$env:PYTHONPATH = "."
$env:RUN_ID = (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ")
python gold/build_gold.py
python quality/check_gold.py
python gold/publish_gold.py
python ml/train.py
```

`pytest` doesn't need this: `pyproject.toml` already puts the project root on its path.

## Experiment tracking (MLflow)

Every retrain is logged as one run in the MLflow experiment `chicago-injury-model`, and its model is registered as a new version of the registered model `chicago-injury-model`. The helpers live in `common/model_store.py`, shared by the trainer and the dashboard.

| Logged | What |
|---|---|
| Params | Model type and hyperparameters, train/test date ranges of the time-based split, feature lists, row counts |
| Metrics | ROC AUC, average precision, the baseline average precision (the test set's injury rate, which random guessing scores) and the lift over that baseline |
| Tags | `git_commit`, `gold_run_id` (the published Gold run it was trained on), `airflow_run_id` when run by the DAG |
| Artifacts | Permutation importance table and chart, `metrics.json`, and the model with an input signature and example |

**Open the UI** at **http://localhost:5000** (`docker compose up -d` starts the `mlflow` service). Set `MLFLOW_PORT` to use another host port if 5000 is taken, e.g. `MLFLOW_PORT=5001 docker compose up -d mlflow`.

**Where it's stored:** the location comes from `MLFLOW_TRACKING_URI`, so it can point at a tracking server later without code changes.
- **In Docker (Compose and Airflow):** `sqlite:////mlflow/mlflow.db` with artifacts in `/mlflow/mlartifacts`, on the `mlflow_data` volume shared by the trainer, dashboard and UI.
- **Running scripts directly:** `sqlite:///mlflow.db` with artifacts in `./mlartifacts` (both git-ignored).

**Promotion:** the existing validation gate is the only promotion rule. It compares the new model with the current `champion` (or, before the first champion, with the S3 `latest/` model):
- **Pass:** the version gets the alias `champion`, and the old champion gets `previous`. The model is also copied to `s3://models/injury_model/latest/` as a fallback.
- **Fail:** the version stays registered with the tags `validation_status=rejected` and `rejection_reason`, `champion` doesn't move, and the trainer exits non-zero.

**Serving:** the Injury Model page loads `models:/chicago-injury-model@champion` and that run's `metrics.json`, re-checking every 5 minutes, and shows which version it serves. If the registry has no champion yet, it falls back to `s3://models/injury_model/latest/` and says so.

**Rollback:**

```bash
docker compose run --rm trainer python -m common.model_store --list      # versions, gate result, ROC AUC, aliases
docker compose run --rm trainer python -m common.model_store --rollback  # swap champion and previous
```

Rollback swaps the two aliases, so running it again rolls forward. The dashboard follows within 5 minutes.

**Code version in Docker:** the image has no `.git`, so the commit is recorded at build time. Build with `GIT_COMMIT=$(git rev-parse HEAD) docker compose build` (otherwise `git_commit` is `unknown`).

## Run on a schedule with Airflow

The `chicago_crash_pipeline` DAG runs the batch jobs daily in order:

```
extract >> wait_for_transformer >> build_gold >> check_gold >> publish_gold >> train_model
```

- **`extract`** runs in incremental mode, so a daily run only fetches that day's new and amended records.
- **`wait_for_transformer`** is a sensor. It polls the RabbitMQ management API every 30 seconds (for up to 30 minutes) and continues once `bronze_files` has no waiting or in-progress messages.
- **`build_gold`, `check_gold`, `publish_gold`** share one `RUN_ID` derived from the Airflow run id, so all three work on the same run folder. A failed check stops the run before anything is published or retrained, and readers keep seeing the previously published Gold.
- **Retries:** every task retries twice, 5 minutes apart, except `check_gold`: a failed data check is deterministic, so it fails immediately.
- **`train_model`** mounts the `mlflow_data` volume and tags its MLflow run with the Airflow run id.
- **One run at a time:** only one run is active, and missed days are not backfilled.

Start Airflow (after `docker compose up -d --build`):

```bash
docker compose --profile airflow up -d --build airflow
```

Open **http://localhost:8080** and log in as `admin`. The password is generated on first start:

```bash
docker compose exec airflow cat /opt/airflow/simple_auth_manager_passwords.json.generated
```

In Git Bash on Windows, prefix the command with `MSYS_NO_PATHCONV=1` so the container path isn't rewritten.

The DAG starts paused, so nothing hits the city's API until you unpause it in the UI. To run a single task without the rest of the DAG:

```bash
docker compose exec airflow airflow tasks test chicago_crash_pipeline build_gold
```

This uses `airflow standalone` (all Airflow components in one container with SQLite), which is meant for local development. Production would run the scheduler, API server and DAG processor as separate services backed by Postgres.

## Data quality and testing

### Quality checks on Gold

`quality/check_gold.py` audits `crash_features` after every Gold build and prints a pass/fail table:

| Check | Rule |
|---|---|
| `row_count` | More than 0 rows, and no more than 5% fewer than the currently published run |
| `crash_id_unique_not_null` | `crash_record_id` is unique and never null |
| `has_injury_binary` | `has_injury` is only 0 or 1 |
| `time_parts_in_range` | Hour 0–23, day of week 1–7, month 1–12 |
| `coordinates_in_chicago` | Latitude and longitude are both null, or both inside a Chicago bounding box |
| `speed_limit_in_range` | `posted_speed_limit` is null or 0–99 |
| `freshness` | The newest crash is at most 7 days old |

The checks run against one unpublished run folder.
- **Pass:** they write `checks_passed.json` into the folder, which publishing requires.
- **Fail:** the script exits with code 1, nothing is published, and the dashboard and trainer keep reading the previous Gold.

The row-count baseline is the published run's count, taken from `_current.json`. The published run is, by definition, the last Gold that passed every check. The freshness limit can be overridden with `QC_FRESHNESS_DAYS`.

### Publishing, rollback and retention

```bash
docker compose run --rm publish-gold python gold/publish_gold.py --list                 # runs, row counts, current/previous
docker compose run --rm publish-gold python gold/publish_gold.py --rollback-to <run_id> # re-publish an earlier audited run
```

- **Publishing is one write:** it rewrites `_current.json` with the run id, path, publish time, row count and check results. That single PUT of one small object is atomic for readers: they get either the old or the new pointer, never a mix. They then read files that never change once published, so the three tables always come from the same run.
- **Rollback:** this re-publishes an earlier run, and only one that has `checks_passed.json`. The same `--rollback-to` command also rolls forward again; it prints "Rolled back to" or "Rolled forward to" by comparing the runs' build times. The pointer keeps `previous_run_id`, so the run you left is always one command away.
- **Retention:** the newest 7 runs are kept. The current and previous published runs are never deleted, so a rollback target always exists.
- **Readers:** the dashboard re-reads the pointer at most every 5 minutes and caches data per run, so a new publish appears without a restart. The caption shows the data version.
- **Data lineage:** every model version records the Gold `run_id` it was trained on.

### Quarantine

The transformer doesn't silently drop invalid rows. Rows with a missing ID, date or time field, a non-numeric value in a number column, or an impossible value (for example hour 25, a negative injury count or coordinates outside Chicago) go to `s3://silver/_quarantine/`. They keep their original raw values plus a `reason` column such as `crash_hour out of range; posted_speed_limit is not a number`. The count is logged for every file. Gold never reads the quarantine area.

### Tests

There are 85 Python tests and 6 Go tests. They need no Docker, network or API access. The pipeline logic lives in small pure functions, the code that talks to S3 and RabbitMQ only runs from each script's `main()`, and the MLflow tests use a throwaway SQLite store per test.

| Suite | Covers |
|---|---|
| `tests/test_transformer.py` | Type conversion, dedupe, 0/0 coordinates, quarantine reasons |
| `tests/test_gold_dedupe.py` | Newest `source_updated_at` wins, legacy files without the column, one row per crash (on local Parquet files with an in-memory DuckDB) |
| `tests/test_quality_checks.py` | A passing and a failing fixture for every quality check |
| `tests/test_gold_wap.py` | Write -> audit -> publish with an in-memory fake S3: publish refuses unaudited runs, the pointer round-trips, a failed audit leaves the pointer unchanged, retention, rollback and its back/forward message, row count compared with the published run |
| `tests/test_model_registry.py` | Validation gate (promote, reject, no current model, exact-threshold boundary) and version retention |
| `tests/test_model_store.py` | MLflow on a temporary SQLite store: a run records the expected params, metrics, tags and artifacts; a passing model becomes `champion` and the old one `previous`; a failing one is tagged rejected and gets no alias; rollback to `previous` and forward again; both candidate models (logistic regression and gradient boosting) survive saving and loading |
| `extractor/main_test.go` | API query building for both modes, watermark minus lookback, `-since` parsing, `getenv` fallback |

Run them locally:

```bash
pytest                              # from the project root (config in pyproject.toml)
cd extractor && go test ./...
ruff check .                        # lint
```

### CI

GitHub Actions (`.github/workflows/ci.yml`) runs on every push and pull request, with three jobs in parallel:
- **Python:** ruff and pytest.
- **Go:** `go vet` and `go test`.
- **Docker:** builds both images and validates `docker-compose.yml` with all profiles.

## Results (100K snapshot, Nov 2026)

These results come from the initial 100,000-crash backfill and are kept as a fixed snapshot in `ml/metrics.json`. Since incremental loads change the data daily, live results are in MLflow (every run, and the `champion` version), and every retrain also writes its metrics to `s3://models/injury_model/`:
- **`versions/<timestamp>/metrics.json`:** every training run.
- **`latest/metrics.json`:** the model currently served.

Each live metrics file also records `gold_run_id`, the published Gold run (from `_current.json`) the model was trained on, so any result can be traced back to the exact audited data. The snapshot below predates write -> audit -> publish, so it has no run id.

### Model performance

Models were evaluated on the newest 20,000 crashes after training on the older 80,000:

| Model | ROC AUC | Average precision |
|---|---|---|
| Logistic regression | 0.815 | 0.576 |
| **Gradient boosting** (selected) | **0.817** | **0.584** |
| Random guessing (baseline) | 0.500 | 0.185 |

Injuries occur in 18.5% of test-set crashes (17.1% across all 100K), so a random model's average precision would be about 0.185. Gradient boosting's 0.584 is about 3x that baseline.

### What drives the prediction

Permutation importance measures the drop in ROC AUC when one feature is shuffled, on a 5,000-crash test sample:

| Feature | Importance |
|---|---|
| `first_crash_type` | 0.215 |
| `num_units` | 0.019 |
| `prim_contributory_cause` | 0.015 |
| `trafficway_type` | 0.010 |

Crash type dominates. Time features (hour, weekday, month, weekend, night) contribute almost nothing once crash type is known.

### Data findings

From the Gold tables (100,000 crashes, January to November 2026):

- **Pedestrians and cyclists:** 87.9% of pedestrian crashes and 73.2% of cyclist crashes involve an injury, compared with 13.6% of all other crashes.
- **Disregarding traffic signals:** this is the most dangerous common cause, with a 48.0% injury rate (causes with 1,000+ crashes), nearly 3x the overall 17.1%. Failing to yield follows at 29.8%.
- **Parked vehicles:** collisions with a parked motor vehicle are the most frequent crash type (22,399) but the least likely to cause injury (4.3%).

## Design decisions

- **Message queue between extract and transform:** the services are decoupled, so either can be restarted or scaled independently. The queue is durable and messages are persistent. The transformer acknowledges a message only after its Silver file is written, so a crash mid-processing leads to redelivery instead of data loss. Any resulting duplicates are removed in Gold.
- **Medallion architecture:** raw API responses are kept untouched in Bronze, so Silver can be regenerated with new cleaning rules without calling the API again. Gold is rebuilt from all of Silver on every run.
- **Write -> audit -> publish for Gold:**
  - **Why:** an earlier version wrote Gold in place, so the dashboard could show a build before its checks ran, and a reader could mix tables from two builds.
  - **How it works now:** each build goes to its own run folder (`s3://gold/runs/<run_id>/`) and is audited there. A passing audit writes `checks_passed.json`, and the run becomes visible only when `publish_gold` rewrites the one-object pointer `s3://gold/_current.json`. Run folders are never changed once they could be published: rebuilding a run removes its audit marker, and the published run can't be rebuilt.
  - **Payoff:** bad data never reaches readers, and rollback (or roll forward) is just pointing at another audited run with `--rollback-to`. The current and previous runs are protected from retention.
- **Time-based train/test split:** the model trains on older crashes and is tested on the newest 20%. This mirrors real use (predicting future crashes) and avoids the leakage a random split would allow.
- **Incremental loads with a watermark:**
  - **The watermark:** after each successful incremental run, the extractor saves the newest `:updated_at` it saw to `s3://bronze/_state/crashes_watermark.json`. The next run asks the API only for records updated after that point.
  - **Why `:updated_at`:** it is Socrata's last-modified time. Crash reports are amended after the fact (for example, an injury added days later), which changes `:updated_at` but not `crash_date`, so a `crash_date` watermark would miss those corrections.
  - **Safe to re-run:** the watermark moves only after every page has been saved and published, so a failed run is retried from the same point. Re-running with nothing new publishes nothing.
  - **Lookback window:** each run re-reads the 10 minutes before the watermark (configurable with `-lookback`). This catches records that only become visible in the API after a run has passed their timestamp, for example the tail of a large batch still being written. Re-read rows are published only alongside genuinely new ones, and Gold's dedupe turns them into no-ops.
  - **Versions in Gold:** Gold keeps the version with the latest `source_updated_at`, so an amended crash replaces its old row instead of being counted twice.
- **Model registry with a validation gate:**
  - **Versioning:** every training run is a registered MLflow model version, with its params, metrics and lineage, so any model can be traced or rolled back. The files are also kept under `s3://models/injury_model/versions/<UTC timestamp>/` (newest 30).
  - **The gate:** a version gets the `champion` alias only if its ROC AUC is at least 0.78 and no more than 0.01 below the current champion.
  - **On failure:** the champion stays in place, the version is tagged with the reason, and the trainer exits non-zero, so the Airflow task fails visibly instead of quietly serving a worse model.
  - **Aliases, not stages:** MLflow's newer aliases (`champion`, `previous`) replace the deprecated Staging/Production stages. Promotion and rollback only move a label; no files are copied.
  - **One store shared by name:** Airflow starts the trainer as a sibling container, which can't bind-mount a Windows repo path, so the MLflow store lives on a named Docker volume that every container mounts at the same path (`/mlflow`). Artifact locations are stored as absolute paths, so the path must match everywhere.
- **Resilient extraction:** each page is retried up to 5 times with increasing waits (30s, 60s, ...). Failures exit with a non-zero code so Airflow marks the task as failed. In full mode, `-start` resumes a backfill from a failed page.
- **RustFS instead of MinIO:** in October 2025 MinIO stopped publishing free community Docker images. RustFS is an S3-compatible alternative with an official image, and the services use it through standard S3 APIs (AWS SDK for Go, boto3 and DuckDB httpfs).
- **Configurable endpoints:** all service addresses come from environment variables with `localhost` defaults, so the same code runs on a laptop or in Docker Compose. The Python services share the `common/` package. The image sets `PYTHONPATH=/app` for it, so when running a script outside Docker, set `PYTHONPATH=.` from the project root (see [Running scripts without Docker](#running-scripts-without-docker)).
- **Airflow tasks run as Docker containers:** each task uses DockerOperator to start the same image the service uses on its own. Airflow only schedules and monitors, so its image doesn't need Go, pandas or scikit-learn, and the jobs behave identically whether run by hand or by the DAG. For the same reason the model lives in an S3 bucket rather than a local folder: short-lived task containers and the dashboard can all reach it over the network.

## Project structure

```
Chicago-Crash-Pipeline/
├── docker-compose.yml        # full stack: storage, queue, services, batch jobs
├── Dockerfile.python         # shared image for transformer, gold, trainer, dashboard
├── requirements.txt          # pinned Python dependencies
├── pyproject.toml            # pytest and ruff config
├── .github/workflows/ci.yml  # CI: lint, tests, image builds
├── extractor/
│   ├── main.go               # API -> Bronze + RabbitMQ
│   ├── main_test.go          # Go unit tests
│   └── Dockerfile            # multi-stage build
├── transformer/
│   └── consumer.py           # RabbitMQ consumer: Bronze -> Silver (+ quarantine)
├── common/
│   ├── gold_store.py         # shared Gold pointer, audit marker, runs and retention helpers
│   └── model_store.py        # MLflow tracking, registry aliases, rollback
├── gold/
│   ├── build_gold.py         # write: DuckDB Silver -> a new Gold run folder
│   └── publish_gold.py       # publish, rollback, list runs
├── quality/
│   └── check_gold.py         # data quality checks on Gold
├── ml/
│   ├── train.py              # training, evaluation, versioning and validation gate
│   ├── model_registry.py     # gate and retention rules (pure functions)
│   └── metrics.json          # results snapshot (100K backfill, Nov 2026)
├── tests/                    # pytest suites
├── dashboard/
│   ├── Overview.py
│   └── pages/
│       ├── 1_Injury_Model.py
│       └── 2_Deep_Dive.py
└── airflow/
    ├── Dockerfile            # Airflow + Docker provider
    └── dags/
        └── chicago_crash_pipeline.py
```

## Possible next steps

- **More data:** join the related People and Vehicles datasets for richer features (age, safety equipment, vehicle type).
- **Bronze replay:** add a script that re-publishes Bronze keys to rebuild Silver.
