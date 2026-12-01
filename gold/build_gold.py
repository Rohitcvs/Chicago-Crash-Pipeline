import os

import duckdb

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
    con.execute("""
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
        ) TO 's3://gold/crash_features.parquet' (FORMAT parquet);
    """)
    print("Wrote gold/crash_features.parquet")

    # Gold table 2: daily summary
    con.execute("""
        COPY (
            SELECT
                CAST(crash_date AS DATE)          AS day,
                COUNT(*)                          AS crashes,
                SUM(COALESCE(injuries_total, 0))  AS injuries,
                SUM(COALESCE(injuries_fatal, 0))  AS fatalities
            FROM crashes
            GROUP BY day
            ORDER BY day
        ) TO 's3://gold/daily_summary.parquet' (FORMAT parquet);
    """)
    print("Wrote gold/daily_summary.parquet")

    # Gold table 3: summary by primary cause
    con.execute("""
        COPY (
            SELECT
                prim_contributory_cause                                AS cause,
                COUNT(*)                                               AS crashes,
                ROUND(AVG(CASE WHEN injuries_total > 0 THEN 1.0 ELSE 0 END) * 100, 1)
                                                                       AS injury_rate_pct
            FROM crashes
            GROUP BY cause
            ORDER BY crashes DESC
        ) TO 's3://gold/cause_summary.parquet' (FORMAT parquet);
    """)
    print("Wrote gold/cause_summary.parquet")

    # Quick peek
    print("\nTop 5 causes:")
    print(con.execute("""
        SELECT * FROM read_parquet('s3://gold/cause_summary.parquet') LIMIT 5
    """).df().to_string(index=False))


if __name__ == "__main__":
    main()
