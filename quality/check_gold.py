"""Audit the Gold tables before anything downstream uses them.

The DAG runs this between build_gold and train_model (write -> audit -> publish): if any check
fails, the script exits 1, the Airflow task fails and the model is not retrained on bad data.
"""
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import boto3
import duckdb
from botocore.config import Config

MAX_ROW_DROP = 0.05            # fail if the row count falls more than 5% below the last good run
FRESHNESS_DAYS = 7             # fail if the newest crash is older than this
CHICAGO_LAT = (41.6, 42.1)     # generous bounding box around the city limits
CHICAGO_LON = (-88.0, -87.5)
SPEED_LIMIT_RANGE = (0, 99)

GOLD_BUCKET = "gold"
STATE_KEY = "_state/crash_features_count.json"  # row count of the last run that passed every check


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str


def _count(con, where):
    return con.execute(f"SELECT COUNT(*) FROM crash_features WHERE {where}").fetchone()[0]


def _no_violations(name, n, what):
    return CheckResult(name, n == 0, "ok" if n == 0 else f"{n:,} rows {what}")


def check_row_count(con, previous_count):
    n = con.execute("SELECT COUNT(*) FROM crash_features").fetchone()[0]
    if n == 0:
        return CheckResult("row_count", False, "crash_features is empty")
    if previous_count is None:
        return CheckResult("row_count", True, f"{n:,} rows (no previous run to compare)")
    floor = previous_count * (1 - MAX_ROW_DROP)
    passed = n >= floor
    detail = f"{n:,} rows vs {previous_count:,} last run"
    if not passed:
        detail += f" (more than {MAX_ROW_DROP:.0%} drop, minimum {floor:,.0f})"
    return CheckResult("row_count", passed, detail)


def check_crash_id(con):
    nulls = _count(con, "crash_record_id IS NULL")
    dupes = con.execute(
        "SELECT COUNT(crash_record_id) - COUNT(DISTINCT crash_record_id) FROM crash_features"
    ).fetchone()[0]
    problems = []
    if nulls:
        problems.append(f"{nulls:,} null ids")
    if dupes:
        problems.append(f"{dupes:,} duplicate ids")
    return CheckResult("crash_id_unique_not_null", not problems, ", ".join(problems) or "ok")


def check_has_injury(con):
    n = _count(con, "has_injury IS NULL OR has_injury NOT IN (0, 1)")
    return _no_violations("has_injury_binary", n, "with has_injury not 0 or 1")


def check_time_parts(con):
    n = _count(con, """
        crash_hour IS NULL OR crash_hour NOT BETWEEN 0 AND 23
        OR crash_day_of_week IS NULL OR crash_day_of_week NOT BETWEEN 1 AND 7
        OR crash_month IS NULL OR crash_month NOT BETWEEN 1 AND 12
    """)
    return _no_violations("time_parts_in_range", n, "with hour/day/month out of range")


def check_coordinates(con):
    # Valid: both null (unknown location), or both inside the Chicago box. Spelled out explicitly
    # because SQL comparisons with NULL give NULL, not FALSE: "NOT (lon BETWEEN ...)" on a null
    # longitude would silently count as "not a violation".
    n = _count(con, f"""
        (latitude IS NULL) <> (longitude IS NULL)
        OR (latitude IS NOT NULL AND NOT (latitude BETWEEN {CHICAGO_LAT[0]} AND {CHICAGO_LAT[1]}
                                          AND longitude BETWEEN {CHICAGO_LON[0]} AND {CHICAGO_LON[1]}))
    """)
    return _no_violations("coordinates_in_chicago", n, "with coordinates outside Chicago or half missing")


def check_speed_limit(con):
    low, high = SPEED_LIMIT_RANGE
    n = _count(con, f"posted_speed_limit IS NOT NULL AND posted_speed_limit NOT BETWEEN {low} AND {high}")
    return _no_violations("speed_limit_in_range", n, f"with posted_speed_limit outside {low}-{high}")


def check_freshness(con, now):
    newest = con.execute("SELECT MAX(crash_date) FROM crash_features").fetchone()[0]
    if newest is None:
        return CheckResult("freshness", False, "no crash dates")
    # crash_date is Chicago local time and `now` is UTC; a few hours don't matter in a 7-day window
    age = now - newest
    passed = age <= timedelta(days=FRESHNESS_DAYS)
    days_old = age.total_seconds() / 86400
    detail = f"newest crash {newest:%Y-%m-%d %H:%M}, {days_old:.1f} days old (limit {FRESHNESS_DAYS})"
    return CheckResult("freshness", passed, detail)


def run_checks(con, previous_count, now):
    """Run every check against a `crash_features` table or view in `con`."""
    return [
        check_row_count(con, previous_count),
        check_crash_id(con),
        check_has_injury(con),
        check_time_parts(con),
        check_coordinates(con),
        check_speed_limit(con),
        check_freshness(con, now),
    ]


def format_results(results):
    width = max(len(r.name) for r in results)
    lines = [f"{'CHECK':<{width}}  RESULT  DETAIL", f"{'-' * width}  ------  ------"]
    lines += [f"{r.name:<{width}}  {'PASS' if r.passed else 'FAIL':<6}  {r.detail}" for r in results]
    return "\n".join(lines)


def main():
    endpoint = os.getenv("S3_ENDPOINT", "http://localhost:9000")
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")
    con.execute(f"""
        CREATE SECRET rustfs (
            TYPE s3, KEY_ID 'rustfsadmin', SECRET 'rustfsadmin',
            ENDPOINT '{endpoint.removeprefix("http://")}', URL_STYLE 'path',
            USE_SSL false, REGION 'us-east-1'
        );
    """)
    con.execute(f"CREATE VIEW crash_features AS SELECT * FROM read_parquet('s3://{GOLD_BUCKET}/crash_features.parquet')")

    s3 = boto3.client(
        "s3", endpoint_url=endpoint, aws_access_key_id="rustfsadmin", aws_secret_access_key="rustfsadmin",
        region_name="us-east-1",
        config=Config(s3={"addressing_style": "path"}, request_checksum_calculation="when_required",
                      response_checksum_validation="when_required"),
    )
    try:
        state = json.loads(s3.get_object(Bucket=GOLD_BUCKET, Key=STATE_KEY)["Body"].read())
        previous_count = state["row_count"]
    except s3.exceptions.NoSuchKey:
        previous_count = None

    now = datetime.now(timezone.utc).replace(tzinfo=None)
    results = run_checks(con, previous_count, now)
    print(format_results(results))

    failed = [r.name for r in results if not r.passed]
    if failed:
        print(f"\n{len(failed)} of {len(results)} checks FAILED: {', '.join(failed)}. Stopping the pipeline.")
        sys.exit(1)

    # Only a fully passing run becomes the baseline for the next row-count comparison
    count = con.execute("SELECT COUNT(*) FROM crash_features").fetchone()[0]
    s3.put_object(Bucket=GOLD_BUCKET, Key=STATE_KEY,
                  Body=json.dumps({"row_count": count, "checked_at": now.isoformat() + "Z"}).encode())
    print(f"\nAll {len(results)} checks passed. Saved row count {count:,} to s3://{GOLD_BUCKET}/{STATE_KEY}")


if __name__ == "__main__":
    main()
