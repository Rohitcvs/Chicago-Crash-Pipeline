import argparse
import io
import json
import os

import boto3
import pandas as pd
import pika
from botocore.config import Config

from common import delta_store

s3 = boto3.client(
    "s3",
    endpoint_url=os.getenv("S3_ENDPOINT", "http://localhost:9000"),
    aws_access_key_id="rustfsadmin",
    aws_secret_access_key="rustfsadmin",
    region_name="us-east-1",
    config=Config(
        s3={"addressing_style": "path"},
        request_checksum_calculation="when_required",
        response_checksum_validation="when_required",
    ),
)

KEEP_COLUMNS = [
    "crash_record_id", "crash_date", "posted_speed_limit",
    "traffic_control_device", "weather_condition", "lighting_condition",
    "first_crash_type", "trafficway_type", "roadway_surface_cond",
    "road_defect", "crash_type", "damage", "prim_contributory_cause",
    "num_units", "most_severe_injury", "injuries_total", "injuries_fatal",
    "crash_hour", "crash_day_of_week", "crash_month", "latitude", "longitude",
]

NUMERIC_COLUMNS = [
    "posted_speed_limit", "num_units", "injuries_total", "injuries_fatal",
    "crash_hour", "crash_day_of_week", "crash_month", "latitude", "longitude",
]

# Validation rules. A row that breaks any of them goes to quarantine instead of Silver.
# crash_date is required too; it gets its own check because it also has to parse as a date
REQUIRED_COLUMNS = ["crash_record_id", "crash_hour", "crash_day_of_week", "crash_month"]
VALID_RANGES = {  # column: (min, max); None = no upper limit
    "crash_hour": (0, 23),
    "crash_day_of_week": (1, 7),
    "crash_month": (1, 12),
    "posted_speed_limit": (0, 99),
    "num_units": (0, None),
    "injuries_total": (0, None),
    "injuries_fatal": (0, None),
}
CHICAGO_LAT = (41.6, 42.1)  # generous bounding box around the city limits
CHICAGO_LON = (-88.0, -87.5)


def clean(records):
    """Clean one page of raw records.

    Returns (clean, quarantined): clean rows for Silver, and rows that failed validation with
    their original raw values (as text) plus a `reason` column listing every problem found.
    """
    raw = pd.DataFrame(records)
    before = len(raw)
    # Keep only the useful columns (missing ones become empty). Socrata's :updated_at says when
    # the source record last changed; Gold uses it to keep the newest version of an amended crash.
    # Bronze files fetched before the extractor requested system fields don't have it (null).
    raw = raw.reindex(columns=[*KEEP_COLUMNS, ":updated_at"])
    df = raw[KEEP_COLUMNS].copy()
    df["source_updated_at"] = pd.to_datetime(raw[":updated_at"], utc=True, errors="coerce").astype(
        "datetime64[us, UTC]"
    )

    problems = {}  # reason -> boolean mask of rows with that problem

    # Fix types: text -> datetime and numbers, remembering values that couldn't be converted
    df["crash_date"] = pd.to_datetime(df["crash_date"], errors="coerce")
    problems["missing or invalid crash_date"] = df["crash_date"].isna()
    for col in NUMERIC_COLUMNS:
        parsed = pd.to_numeric(df[col], errors="coerce")
        problems[f"{col} is not a number"] = df[col].notna() & parsed.isna()
        df[col] = parsed

    for col in REQUIRED_COLUMNS:
        problems[f"missing {col}"] = df[col].isna()

    for col, (low, high) in VALID_RANGES.items():
        too_low = df[col] < low
        too_high = df[col] > high if high is not None else False
        problems[f"{col} out of range"] = df[col].notna() & (too_low | too_high)

    # Latitude/longitude of 0 means "missing" in this dataset: not an error, just unknown
    df.loc[(df["latitude"] == 0) | (df["longitude"] == 0), ["latitude", "longitude"]] = None
    has_coords = df["latitude"].notna() | df["longitude"].notna()
    in_chicago = df["latitude"].between(*CHICAGO_LAT) & df["longitude"].between(*CHICAGO_LON)
    problems["coordinates outside Chicago"] = has_coords & ~in_chicago

    # One reason string per row, e.g. "missing crash_record_id; crash_hour out of range"
    reason = pd.Series("", index=df.index)
    for text, mask in problems.items():
        reason = reason.mask(mask, reason + text + "; ")
    bad = reason != ""

    quarantined = raw.loc[bad].astype("string").rename(columns={":updated_at": "source_updated_at"})
    quarantined["reason"] = reason[bad].str.removesuffix("; ")

    good = df.loc[~bad]
    deduped = good.drop_duplicates(subset="crash_record_id")

    print(f"Cleaned: {before} rows in -> {len(deduped)} rows out, {len(quarantined)} quarantined, "
          f"{len(good) - len(deduped)} duplicates dropped")
    return deduped.reset_index(drop=True), quarantined.reset_index(drop=True)


def put_parquet(df, key):
    buffer = io.BytesIO()
    df.to_parquet(buffer, index=False)
    s3.put_object(Bucket="silver", Key=key, Body=buffer.getvalue())


def process_bronze_file(bucket, key):
    """Clean one Bronze file, MERGE its valid rows into Silver and quarantine the rest.

    Shared by the RabbitMQ handler and --replay-bronze, so both behave identically.
    """
    # 1. Read raw JSON from bronze
    obj = s3.get_object(Bucket=bucket, Key=key)
    records = json.loads(obj["Body"].read())

    # 2. Clean it
    df, quarantined = clean(records)

    # 3. MERGE the page into the Silver Delta table: insert new crashes, update amended ones in
    # place (only with a newer source version). One atomic commit per page, so a redelivered
    # message just merges the same rows again and changes nothing.
    if len(df):
        try:
            m = delta_store.merge_into_silver(df, delta_store.SILVER_TABLE)
            print(f"Merged into {delta_store.SILVER_TABLE}: {m['num_target_rows_inserted']} inserted, "
                  f"{m['num_target_rows_updated']} updated, "
                  f"{len(df) - m['num_target_rows_inserted'] - m['num_target_rows_updated']} unchanged")
        except delta_store.SchemaMismatch as e:
            # The page doesn't fit the Silver schema. Nothing was written; quarantine the whole page
            # with the reason, so the table can't be corrupted and nothing is silently lost.
            rejected = df.astype("string")
            rejected["reason"] = f"page rejected: {e}"
            quarantined = pd.concat([quarantined, rejected], ignore_index=True)
            print(f"REJECTED page ({len(df)} rows), Silver unchanged: {e}")
    else:
        print("No valid rows to merge")

    # 4. Keep rejected rows for inspection instead of dropping them silently. They live outside
    # the Delta table (silver/_quarantine/), so Gold never reads them. The key mirrors the Bronze
    # key (crashes/<date>/<time>_<mode>_pageNN.json -> .parquet), one file per page.
    if len(quarantined):
        quarantine_key = "_quarantine/" + key.removesuffix(".json") + ".parquet"
        put_parquet(quarantined, quarantine_key)
        counts = quarantined["reason"].value_counts().to_dict()
        print(f"Quarantined {len(quarantined)} rows -> silver/{quarantine_key}: {counts}")


def handle_message(ch, method, properties, body):
    msg = json.loads(body)
    print(f"\nNew file: {msg['bucket']}/{msg['key']}")
    process_bronze_file(msg["bucket"], msg["key"])
    # Ack only after the commit (and quarantine file) are written: a crash before this point
    # means redelivery, which MERGE makes harmless.
    ch.basic_ack(delivery_tag=method.delivery_tag)


def bronze_keys(bucket="bronze", prefix="crashes/"):
    """Every Bronze page, oldest first (keys start with the extraction date and time)."""
    pages = s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
    return sorted(o["Key"] for page in pages for o in page.get("Contents", []) if o["Key"].endswith(".json"))


def replay_bronze(bucket="bronze"):
    """Rebuild Silver from every Bronze file (migration, or after changing the cleaning rules).

    Safe to run more than once: MERGE turns already-loaded rows into no-ops, and the newest source
    version of each crash wins regardless of order. Stop the transformer service first, because only
    one writer may commit to the table at a time.
    """
    keys = bronze_keys(bucket)
    print(f"Replaying {len(keys)} Bronze files into {delta_store.SILVER_TABLE}")
    for i, key in enumerate(keys, 1):
        print(f"\n[{i}/{len(keys)}] {bucket}/{key}")
        process_bronze_file(bucket, key)
    return len(keys)


def main():
    parser = argparse.ArgumentParser(description="Bronze -> Silver transformer")
    parser.add_argument("--replay-bronze", action="store_true",
                        help="merge every Bronze file into Silver once, then exit (stop the service first)")
    if parser.parse_args().replay_bronze:
        replay_bronze()
        return

    connection = pika.BlockingConnection(pika.ConnectionParameters(os.getenv("RABBITMQ_HOST", "localhost")))
    channel = connection.channel()
    channel.queue_declare(queue="bronze_files", durable=True)
    channel.basic_consume(queue="bronze_files", on_message_callback=handle_message)

    print("Waiting for messages... (Ctrl + C to stop)")
    channel.start_consuming()


if __name__ == "__main__":
    main()
