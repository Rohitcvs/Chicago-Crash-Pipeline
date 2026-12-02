"""Audit step of write -> audit -> publish for Gold.

Runs every check against one unpublished run folder (runs/<run_id>/). If all pass, it writes
checks_passed.json into the folder, which publish_gold requires. If any fail, it prints the
table, removes any old marker and exits 1. It never changes what readers see (_current.json).

Usage: RUN_ID=<run_id> python quality/check_gold.py   (or --run-id <run_id>)
"""
import argparse
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone

import duckdb

from common import gold_store

MAX_ROW_DROP = 0.05            # fail if the row count falls more than 5% below the published run
# fail if the newest crash is older than this; QC_FRESHNESS_DAYS overrides it without a code change
FRESHNESS_DAYS = int(os.getenv("QC_FRESHNESS_DAYS", "7"))
CHICAGO_LAT = (41.6, 42.1)     # generous bounding box around the city limits
CHICAGO_LON = (-88.0, -87.5)
SPEED_LIMIT_RANGE = (0, 99)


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
        return CheckResult("row_count", True, f"{n:,} rows (nothing published yet, comparison skipped)")
    floor = previous_count * (1 - MAX_ROW_DROP)
    passed = n >= floor
    detail = f"{n:,} rows vs {previous_count:,} in the published run"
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


def audit_run(con, run_id, now, s3=None):
    """Audit one run whose crash_features is already loaded as a table/view in `con`.

    The row-count baseline is the currently published run: it is, by definition, the last Gold that
    passed every check. Returns (results, passed, published_pointer_or_None).
    Never writes the pointer: publishing is a separate, explicit step.
    """
    published = gold_store.published_or_none(s3)
    previous_count = published["row_count"] if published else None
    results = run_checks(con, previous_count, now)
    passed = all(r.passed for r in results)
    if passed:
        gold_store.write_marker(run_id, {
            "run_id": run_id,
            "checked_at": now.isoformat(timespec="seconds") + "Z",
            "row_count": con.execute("SELECT COUNT(*) FROM crash_features").fetchone()[0],
            "compared_with_run_id": published["run_id"] if published else None,
            "checks": [asdict(r) for r in results],
        }, s3)
    else:
        # A run that fails now must not stay publishable on the strength of an older audit
        gold_store.delete_marker(run_id, s3)
    return results, passed, published


def main():
    parser = argparse.ArgumentParser(description="Audit one Gold run folder")
    parser.add_argument("--run-id", default=os.getenv("RUN_ID"), help="run to audit (default: $RUN_ID)")
    args = parser.parse_args()
    if not args.run_id:
        sys.exit("check_gold needs the run to audit: set RUN_ID or pass --run-id")
    run_id = gold_store.make_run_id(args.run_id)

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
    source = gold_store.table_uri(gold_store.run_path(run_id), "crash_features")
    try:
        con.execute(f"CREATE TABLE crash_features AS SELECT * FROM read_parquet('{source}')")
    except duckdb.Error as e:
        sys.exit(f"Can't read {source}: {e}. Was build_gold run with RUN_ID={run_id}?")

    print(f"Auditing Gold run {run_id} ({gold_store.run_path(run_id)})")
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    results, passed, published = audit_run(con, run_id, now)
    if published is None:
        print("Nothing is published yet, so the row-count comparison is skipped")
    print(format_results(results))

    if not passed:
        failed = [r.name for r in results if not r.passed]
        print(f"\n{len(failed)} of {len(results)} checks FAILED: {', '.join(failed)}. "
              f"Run {run_id} will not be published; the published Gold is unchanged.")
        sys.exit(1)
    print(f"\nAll {len(results)} checks passed. Wrote {gold_store.MARKER_NAME} to {gold_store.run_path(run_id)}. "
          f"Next: publish_gold with RUN_ID={run_id}")


if __name__ == "__main__":
    main()
