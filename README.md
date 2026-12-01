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
    DK --> GO[(Gold tables)]
    GO --> DB[Streamlit dashboard]
    GO --> ML[ML training]
    ML -->|model + metrics| MO[(Models bucket)]
    MO --> DB
    AF{{Airflow DAG<br/>daily}} -.->|1. extract| EX
    AF -.->|2. wait for queue| Q
    AF -.->|3. build Gold| DK
    AF -.->|4. train| ML
```

Solid arrows show data flow. Dotted arrows show what Airflow triggers or watches.

- **Extract (Go):** pages through the [Traffic Crashes dataset](https://data.cityofchicago.org/resource/85ca-t3if.json) (10 pages × 10,000 records, newest first). Each raw page is saved to the `bronze` bucket, and a persistent message with its key is published to the `bronze_files` queue.
- **Transform (Python):** consumes the queue, reads each Bronze file, keeps 22 relevant columns, fixes types, drops rows without an ID or date, removes duplicates, and treats 0/0 coordinates as missing. The result is written as Parquet to `silver`.
- **Gold (DuckDB):** reads all Silver Parquet directly over S3, keeps the latest version of each `crash_record_id`, and writes three tables to `gold`:
  - `crash_features`: one row per crash with engineered features (`is_weekend`, `is_night`, `has_injury`)
  - `daily_summary`: crashes, injuries and fatalities per day
  - `cause_summary`: crash count and injury rate per primary cause
- **ML (scikit-learn):** trains logistic regression and gradient boosting on `crash_features` to predict `has_injury`, keeps the model with the higher ROC AUC, and uploads it with its metrics to the `models` bucket.
- **Dashboard (Streamlit):** three pages:
  - **Overview:** daily trend, causes, time of day, weather, lighting and a crash map
  - **Injury Model:** model comparison, feature importance and an interactive risk predictor
  - **Deep Dive:** 13 charts with month and weather filters
- **Orchestration (Airflow):** a daily DAG runs extract, waits for the transformer to drain the queue, rebuilds Gold and retrains the model. Each step runs as its own container.

## Tech stack

| Area | Tools |
|---|---|
| Languages | Go, Python, SQL |
| Storage | RustFS (S3-compatible object storage), Parquet |
| Messaging | RabbitMQ (durable queue, persistent messages, manual acks) |
| Processing | pandas, DuckDB (httpfs extension) |
| ML | scikit-learn (logistic regression, histogram gradient boosting), joblib |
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
docker compose run --rm extractor   # fetch 100K crashes into Bronze (transformer fills Silver)
docker compose run --rm gold        # build the Gold tables
docker compose run --rm trainer     # train the model, uploads it to s3://models/injury_model/
```

Then open the dashboard at **http://localhost:8501**.

Notes:
- **Wait before building Gold:** the transformer processes files as they arrive. Run `docker compose logs -f transformer` to watch it finish all 10 pages, then run `gold`.
- **Resuming a failed extract:** if the extractor fails partway, resume from the failed page, e.g. `docker compose run --rm extractor -start 4`.

| Service | URL | Credentials |
|---|---|---|
| RustFS console | http://localhost:9001 | `rustfsadmin` / `rustfsadmin` |
| RabbitMQ management | http://localhost:15672 | `guest` / `guest` |

These are default local development credentials only. Do not use them in a deployed environment.

## Run on a schedule with Airflow

The `chicago_crash_pipeline` DAG runs the batch jobs daily in order:

```
extract >> wait_for_transformer >> build_gold >> train_model
```

- **`wait_for_transformer`** is a sensor. It polls the RabbitMQ management API every 30 seconds (for up to 30 minutes) and continues once `bronze_files` has no waiting or in-progress messages.
- **Retries:** every task retries twice, 5 minutes apart.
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

## Results

### Model performance

Models were evaluated on the newest 20,000 crashes after training on the older 80,000 (from `ml/metrics.json`):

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
- **Time-based train/test split:** the model trains on older crashes and is tested on the newest 20%. This mirrors real use (predicting future crashes) and avoids the leakage a random split would allow.
- **Resilient extraction:** each page is retried up to 5 times with increasing waits (30s, 60s, ...). The `-start` flag resumes from a failed page instead of re-downloading everything.
- **RustFS instead of MinIO:** in October 2025 MinIO stopped publishing free community Docker images. RustFS is an S3-compatible alternative with an official image, and the services use it through standard S3 APIs (AWS SDK for Go, boto3 and DuckDB httpfs).
- **Configurable endpoints:** all service addresses come from environment variables with `localhost` defaults, so the same code runs on a laptop or in Docker Compose.
- **Airflow tasks run as Docker containers:** each task uses DockerOperator to start the same image the service uses on its own. Airflow only schedules and monitors, so its image doesn't need Go, pandas or scikit-learn, and the jobs behave identically whether run by hand or by the DAG. For the same reason the model lives in an S3 bucket rather than a local folder: short-lived task containers and the dashboard can all reach it over the network.

## Project structure

```
Chicago-Crash-Pipeline/
├── docker-compose.yml        # full stack: storage, queue, services, batch jobs
├── Dockerfile.python         # shared image for transformer, gold, trainer, dashboard
├── requirements.txt          # pinned Python dependencies
├── extractor/
│   ├── main.go               # API -> Bronze + RabbitMQ
│   └── Dockerfile            # multi-stage build
├── transformer/
│   └── consumer.py           # RabbitMQ consumer: Bronze -> Silver
├── gold/
│   └── build_gold.py         # DuckDB: Silver -> Gold tables
├── ml/
│   ├── train.py              # model training, evaluation and upload to s3://models
│   └── metrics.json          # latest results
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

- **Incremental loads:** fetch only crashes newer than the last run instead of the latest 100K.
- **More data:** join the related People and Vehicles datasets for richer features (age, safety equipment, vehicle type).
- **Bronze replay:** add a script that re-publishes Bronze keys to rebuild Silver.
- **Quality:** add unit tests for the cleaning and feature logic, data quality checks, and CI with GitHub Actions.
