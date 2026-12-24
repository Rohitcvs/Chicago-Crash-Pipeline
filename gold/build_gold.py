import os
import sys

import duckdb
from deltalake.exceptions import TableNotFoundError

from common import delta_store, gold_store

S3_HOST = os.getenv("S3_ENDPOINT", "http://localhost:9000").removeprefix("http://")


class DuplicateCrashIds(RuntimeError):
    """Silver has more than one row for some crash_record_id (MERGE should make this impossible)."""


def create_crashes_table(con, silver=delta_store.SILVER_TABLE, version=None):
    """Load one snapshot of the Silver Delta table into DuckDB as `crashes`. Returns its version.

    No dedupe needed any more: the transformer MERGEs on crash_record_id, so Silver already holds
    exactly one row per crash, the newest source version. Reading through delta-rs uses the same
    RustFS settings as the writer, and the snapshot is one committed version, never a half-written
    page. The uniqueness check stays as a guard: Gold must not be built on a broken assumption.
    """
    snapshot, silver_version = delta_store.read_silver_arrow(silver, version)
    con.register("silver_snapshot", snapshot)
    con.execute("CREATE OR REPLACE TABLE crashes AS SELECT * FROM silver_snapshot")
    con.unregister("silver_snapshot")
    total, distinct = con.execute(
        "SELECT COUNT(*), COUNT(DISTINCT crash_record_id) FROM crashes"
    ).fetchone()
    if total != distinct:
        raise DuplicateCrashIds(
            f"Silver version {silver_version} has {total - distinct:,} duplicate crash_record_id rows")
    return silver_version


def main():
    # Write step of write -> audit -> publish: everything goes into a new run folder that no reader
    # looks at. check_gold audits it, and only publish_gold makes it visible (via _current.json).
    run_id = gold_store.make_run_id(os.getenv("RUN_ID"))
    out = gold_store.run_path(run_id)
    published = gold_store.published_or_none()
    if published and published["run_id"] == run_id:
        sys.exit(f"Refusing to rebuild run {run_id}: it is published, and published data never changes in place")
    if gold_store.read_marker(run_id):
        # Rebuilding an audited run changes its data, so its old audit no longer applies
        gold_store.delete_marker(run_id)
        print(f"Run {run_id} was audited before; removed its {gold_store.MARKER_NAME} (run check_gold again)")
    print(f"Building Gold run {run_id} -> {out}")

    # Gold is a full rebuild from one Silver snapshot on every run: simple and always consistent,
    # and at this scale (~100K rows) it takes seconds.
    con = duckdb.connect()

    # Let DuckDB read/write RustFS like S3
    con.execute("INSTALL httpfs; LOAD httpfs;")
    con.execute(f"""
        CREATE SECRET rustfs (
            TYPE s3,
            KEY_ID 'rustfsadmin',
            SECRET 'rustfsadmin',
            ENDPOINT '{S3_HOST}',
            URL_STYLE 'path',
            USE_SSL false,
            REGION 'us-east-1'
        );
    """)

    try:
        silver_version = create_crashes_table(con)
    except TableNotFoundError:
        sys.exit(f"No Silver Delta table at {delta_store.SILVER_TABLE} yet. Let the transformer process "
                 "Bronze first (or migrate the old Silver Parquet files), then build Gold.")
    total = con.execute("SELECT COUNT(*) FROM crashes").fetchone()[0]
    print(f"Read Silver Delta table {delta_store.SILVER_TABLE} at version {silver_version}: {total:,} unique crashes")

    # Gold table 1: ML feature table
    con.execute(f"""
        COPY (
            SELECT
                crash_record_id,
                crash_date,
                crash_hour,
                crash_day_of_week,
                crash_month,
                CASE WHEN crash_day_of_week IN (1, 7) THEN 1 ELSE 0 END AS is_weekend,
                CASE WHEN crash_hour BETWEEN 22 AND 23 OR crash_hour BETWEEN 0 AND 4
                     THEN 1 ELSE 0 END AS is_night,
                posted_speed_limit,
                num_units,
                weather_condition,
                lighting_condition,
                roadway_surface_cond,
                traffic_control_device,
                first_crash_type,
                trafficway_type,
                prim_contributory_cause,
                latitude,
                longitude,
                CASE WHEN injuries_total > 0 THEN 1 ELSE 0 END AS has_injury
            FROM crashes
        ) TO '{gold_store.table_uri(out, "crash_features")}' (FORMAT parquet);
    """)
    print(f"Wrote {gold_store.table_uri(out, 'crash_features')}")

    # Gold table 2: daily summary
    con.execute(f"""
        COPY (
            SELECT
                CAST(crash_date AS DATE)          AS day,
                COUNT(*)                          AS crashes,
                SUM(COALESCE(injuries_total, 0))  AS injuries,
                SUM(COALESCE(injuries_fatal, 0))  AS fatalities
            FROM crashes
            GROUP BY day
            ORDER BY day
        ) TO '{gold_store.table_uri(out, "daily_summary")}' (FORMAT parquet);
    """)
    print(f"Wrote {gold_store.table_uri(out, 'daily_summary')}")

    # Gold table 3: summary by primary cause
    con.execute(f"""
        COPY (
            SELECT
                prim_contributory_cause                                AS cause,
                COUNT(*)                                               AS crashes,
                ROUND(AVG(CASE WHEN injuries_total > 0 THEN 1.0 ELSE 0 END) * 100, 1)
                                                                       AS injury_rate_pct
            FROM crashes
            GROUP BY cause
            ORDER BY crashes DESC
        ) TO '{gold_store.table_uri(out, "cause_summary")}' (FORMAT parquet);
    """)
    print(f"Wrote {gold_store.table_uri(out, 'cause_summary')}")

    # Quick peek
    print("\nTop 5 causes:")
    print(con.execute(f"""
        SELECT * FROM read_parquet('{gold_store.table_uri(out, "cause_summary")}') LIMIT 5
    """).df().to_string(index=False))

    print(f"\nRun {run_id} is written but NOT published. Next: check_gold, then publish_gold, with RUN_ID={run_id}")


if __name__ == "__main__":
    main()
