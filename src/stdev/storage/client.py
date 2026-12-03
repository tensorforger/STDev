"""
S3 compatible client (Cloudflare R2) configured from the `.env` file.
"""

import os

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from stdev.storage.environment import load_env_file


def get_s3_client() -> "boto3.client":
    load_env_file()
    config = Config(
        request_checksum_calculation="when_required",
        response_checksum_validation="when_required",
        connect_timeout=30,
        read_timeout=3600,
        retries={"max_attempts": 10, "mode": "adaptive"},
    )
    return boto3.client(
        "s3",
        aws_access_key_id=os.environ["S3_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["S3_SECRET_ACCESS_KEY"],
        endpoint_url=os.environ["S3_ENDPOINT_URL"],
        region_name="auto",
        config=config,
    )


def ensure_bucket(client: "boto3.client", bucket_name: str) -> None:
    try:
        client.head_bucket(Bucket=bucket_name)
    except ClientError:
        print(f"Bucket '{bucket_name}' not found, creating it...")
        client.create_bucket(Bucket=bucket_name)
