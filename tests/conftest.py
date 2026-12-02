"""Shared test fixtures: an in-memory stand-in for the S3 client."""
import io
import json
from datetime import datetime, timedelta, timezone

import pytest

from common import gold_store


class FakeS3:
    """Just enough of boto3's S3 client for gold_store: get/put/delete/list, kept in memory.

    Every write advances a fake clock, so LastModified (used to order runs) is deterministic.
    Listings come back two objects per page to exercise the pagination loop.
    """

    class exceptions:
        class NoSuchKey(Exception):
            pass

    PAGE_SIZE = 2

    def __init__(self):
        self.objects = {}  # (bucket, key) -> (bytes, last_modified)
        self._clock = datetime(2026, 12, 1, tzinfo=timezone.utc)

    def put_object(self, Bucket, Key, Body, **_):
        self._clock += timedelta(seconds=1)
        self.objects[(Bucket, Key)] = (Body if isinstance(Body, bytes) else Body.encode(), self._clock)

    def get_object(self, Bucket, Key):
        if (Bucket, Key) not in self.objects:
            raise self.exceptions.NoSuchKey(Key)
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)][0])}

    def delete_object(self, Bucket, Key):
        self.objects.pop((Bucket, Key), None)

    def list_objects_v2(self, Bucket, Prefix="", ContinuationToken=None, **_):
        keys = sorted(k for b, k in self.objects if b == Bucket and k.startswith(Prefix))
        start = int(ContinuationToken or 0)
        page = keys[start:start + self.PAGE_SIZE]
        response = {
            "Contents": [{"Key": k, "LastModified": self.objects[(Bucket, k)][1]} for k in page],
            "IsTruncated": start + self.PAGE_SIZE < len(keys),
        }
        if response["IsTruncated"]:
            response["NextContinuationToken"] = str(start + self.PAGE_SIZE)
        return response

    # Test helpers (not part of the S3 API)
    def json(self, key, bucket=gold_store.GOLD_BUCKET):
        return json.loads(self.objects[(bucket, key)][0])

    def keys(self, prefix=""):
        return sorted(k for _, k in self.objects if k.startswith(prefix))


@pytest.fixture
def s3(monkeypatch):
    """A fresh FakeS3, also installed as gold_store's default client for code that doesn't take `s3`."""
    fake = FakeS3()
    monkeypatch.setattr(gold_store, "_client", fake)
    return fake


def build_run(s3, run_id):
    """Simulate build_gold: write the three Gold tables (contents don't matter here)."""
    for table in gold_store.GOLD_TABLES:
        s3.put_object(Bucket=gold_store.GOLD_BUCKET, Key=f"runs/{run_id}/{table}.parquet", Body=b"parquet")


def audit_run(s3, run_id, row_count=100):
    """Simulate a passing check_gold: write the checks_passed.json marker."""
    gold_store.write_marker(run_id, {"run_id": run_id, "row_count": row_count,
                                     "checks": [{"name": "row_count", "passed": True, "detail": "ok"}]}, s3)
