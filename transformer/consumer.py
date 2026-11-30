import io
import json
import os
from datetime import datetime

import boto3
import pandas as pd
import pika
from botocore.config import Config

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

def clean(records):
    df = pd.DataFrame(records)
    before = len(df)

    # Keep only the useful columns (missing ones become empty)
    df = df.reindex(columns=KEEP_COLUMNS)

    # Fix types: text -> datetime and numbers
    df["crash_date"] = pd.to_datetime(df["crash_date"], errors="coerce")
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop unusable rows and duplicates
    df = df.dropna(subset=["crash_record_id", "crash_date"])
    df = df.drop_duplicates(subset="crash_record_id")

    # Latitude/longitude of 0 means "missing" in this dataset
    df.loc[(df["latitude"] == 0) | (df["longitude"] == 0), ["latitude", "longitude"]] = None

    print(f"Cleaned: {before} rows in -> {len(df)} rows out")
    return df

def handle_message(ch, method, properties, body):
    msg = json.loads(body)
    print(f"\nNew file: {msg['bucket']}/{msg['key']}")

    # 1. Read raw JSON from bronze
    obj = s3.get_object(Bucket=msg["bucket"], Key=msg["key"])
    records = json.loads(obj["Body"].read())

    # 2. Clean it
    df = clean(records)

    # 3. Write Parquet to silver
    buffer = io.BytesIO()
    df.to_parquet(buffer, index=False)
    now = datetime.now()
    silver_key = f"crashes/{now:%Y-%m-%d}/clean_{now:%H%M%S}.parquet"
    s3.put_object(Bucket="silver", Key=silver_key, Body=buffer.getvalue())
    print(f"Saved to silver/{silver_key}")

    ch.basic_ack(delivery_tag=method.delivery_tag)


connection = pika.BlockingConnection(pika.ConnectionParameters(os.getenv("RABBITMQ_HOST", "localhost")))
channel = connection.channel()
channel.queue_declare(queue="bronze_files", durable=True)
channel.basic_consume(queue="bronze_files", on_message_callback=handle_message)

print("Waiting for messages... (Ctrl + C to stop)")
channel.start_consuming()