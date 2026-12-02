import os
import sys

import duckdb

from common import gold_store

S3_HOST = os.getenv("S3_ENDPOINT", "http://localhost:9000").removeprefix("http://")

SILVER_GLOB = "s3://silver/crashes/**/*.parquet"


def create_crashes_table(con, source=SILVER_GLOB):
    """Read every Silver file and keep one row per crash (the newest version wins).

    - union_by_name: older Silver files have no source_updated_at column. Match columns by name
      and fill the gap with NULL instead of failing on the differing schemas.
    - Prefer the latest source_updated_at (when the city last amended the record). Rows without
      it, loaded before the extractor requested system fields, fall back to the newest file.
      NULLS LAST means any row with a real timestamp beats one without.
    """
    # If no Silver file has source_updated_at yet (all written before it existed), the column
    # doesn't exist at all, so fall back to ordering by file name alone
    columns = [row[0] for row in con.execute(
        f"DESCRIBE SELECT * FROM read_parquet('{source}', union_by_name = true)"
    ).fetchall()]
    if "source_updated_at" in columns:
        newest_first = "source_updated_at DESC NULLS LAST, filename DESC"
    else:
        newest_first = "filename DESC"
    con.execute(f"""
        CREATE OR REPLACE TABLE crashes AS
        SELECT * EXCLUDE (rn) FROM (
            SELECT *,
                   ROW_NUMBER() OVER (
                       PARTITION BY crash_record_id
                       ORDER BY {newest_first}
                   ) AS rn
            FROM read_parquet('{source}', filename = true, union_by_name = true)
        )
        WHERE rn = 1;
    """)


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

    # Gold is a full rebuild from all of Silver on every run: simple and always consistent, and at
    # this scale (~100K rows) it takes seconds. Much larger data would call for an incremental MERGE.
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

    create_crashes_table(con)
    total = con.execute("SELECT COUNT(*) FROM crashes").fetchone()[0]
    print(f"Unique crashes in silver: {total}")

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
