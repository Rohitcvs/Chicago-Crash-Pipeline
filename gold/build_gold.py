import os

import duckdb

S3_HOST = os.getenv("S3_ENDPOINT", "http://localhost:9000").removeprefix("http://")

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

# Read every silver file and keep one row per crash (latest version wins)
con.execute("""
    CREATE TABLE crashes AS
    SELECT * EXCLUDE (rn) FROM (
        SELECT *,
               ROW_NUMBER() OVER (PARTITION BY crash_record_id ORDER BY filename DESC) AS rn
        FROM read_parquet('s3://silver/crashes/**/*.parquet', filename = true)
    )
    WHERE rn = 1;
""")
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