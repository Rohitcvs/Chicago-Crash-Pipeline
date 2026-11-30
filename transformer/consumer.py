import json

import boto3
import pika
from botocore.config import Config

# Connect to RustFS (S3-compatible storage)
s3 = boto3.client(
    "s3",
    endpoint_url="http://localhost:9000",
    aws_access_key_id="rustfsadmin",
    aws_secret_access_key="rustfsadmin",
    region_name="us-east-1",
    config=Config(
        s3={"addressing_style": "path"},
        request_checksum_calculation="when_required",
        response_checksum_validation="when_required",
    ),
)

def handle_message(ch, method, properties, body):
    msg = json.loads(body)
    print(f"New file: {msg['bucket']}/{msg['key']}")

    # Download the raw file from bronze
    obj = s3.get_object(Bucket=msg["bucket"], Key=msg["key"])
    records = json.loads(obj["Body"].read())
    print(f"Read {len(records)} records")

    # Tell RabbitMQ the message was handled, so it's removed from the queue
    ch.basic_ack(delivery_tag=method.delivery_tag)


connection = pika.BlockingConnection(pika.ConnectionParameters("localhost"))
channel = connection.channel()
channel.queue_declare(queue="bronze_files", durable=True)
channel.basic_consume(queue="bronze_files", on_message_callback=handle_message)

print("Waiting for messages... (Ctrl + C to stop)")
channel.start_consuming()
