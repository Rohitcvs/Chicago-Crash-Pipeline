"""Gold storage with write -> audit -> publish (WAP).

Layout in the gold bucket:

    runs/<run_id>/crash_features.parquet   written by build_gold (write)
    runs/<run_id>/daily_summary.parquet
    runs/<run_id>/cause_summary.parquet
    runs/<run_id>/checks_passed.json       written by check_gold only if every check passed (audit)
    _current.json                          the pointer readers follow, written by publish_gold (publish)

Readers never list or guess run folders: they read _current.json and use the path in it.
A run folder that isn't published is invisible to them, so a bad build can't leak out.

Nothing here touches the network at import time; the S3 client is created on first use, and
every function accepts an `s3` argument so tests can pass an in-memory fake.
"""
import json
import os
import re
from datetime import datetime, timezone

import boto3
from botocore.config import Config

GOLD_BUCKET = "gold"
RUNS_PREFIX = "runs/"
POINTER_KEY = "_current.json"
MARKER_NAME = "checks_passed.json"
GOLD_TABLES = ("crash_features", "daily_summary", "cause_summary")


class NoPublishedGold(RuntimeError):
    """No run has been published yet (_current.json doesn't exist)."""


class RunNotAudited(RuntimeError):
    """The run has no checks_passed.json, so it must not be published."""


_client = None


def s3_client():
    """The shared S3 client, created on first use (not at import)."""
    global _client
    if _client is None:
        _client = boto3.client(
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
    return _client


def utc_now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# --- run ids and paths -----------------------------------------------------------------------

def make_run_id(raw=None):
    """A run id that is safe as an S3 key segment.

    Uses `raw` (e.g. Airflow's run id) or, if empty, a UTC timestamp like 20261202T001500Z.
    Characters other than letters, digits, '.', '_' and '-' become '-', so Airflow's
    "scheduled__2026-12-02T00:00:00+00:00" becomes "scheduled__2026-12-02T00-00-00-00-00".
    The same input always gives the same id, so build, check and publish agree on the folder.
    """
    raw = (raw or "").strip() or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = re.sub(r"[^A-Za-z0-9._-]", "-", raw)[:128]
    if not run_id.strip("."):
        raise ValueError(f"invalid run id {raw!r}")
    return run_id


def run_path(run_id):
    """s3:// URI of a run folder, with a trailing slash."""
    return f"s3://{GOLD_BUCKET}/{RUNS_PREFIX}{run_id}/"


def table_uri(path, table):
    """s3:// URI of one Gold table inside a run folder (path as stored in the pointer)."""
    return f"{path}{table}.parquet"


def _marker_key(run_id):
    return f"{RUNS_PREFIX}{run_id}/{MARKER_NAME}"


# --- small S3 helpers ------------------------------------------------------------------------

def _read_json(s3, key):
    try:
        obj = s3.get_object(Bucket=GOLD_BUCKET, Key=key)
    except s3.exceptions.NoSuchKey:
        return None
    return json.loads(obj["Body"].read())


def _write_json(s3, key, data):
    s3.put_object(Bucket=GOLD_BUCKET, Key=key, Body=json.dumps(data, indent=2).encode(),
                  ContentType="application/json")


def _list_objects(s3, prefix):
    """Every object under a prefix, following pagination."""
    objects, token = [], None
    while True:
        kwargs = {"Bucket": GOLD_BUCKET, "Prefix": prefix}
        if token:
            kwargs["ContinuationToken"] = token
        page = s3.list_objects_v2(**kwargs)
        objects += page.get("Contents", [])
        if not page.get("IsTruncated"):
            return objects
        token = page["NextContinuationToken"]


# --- pointer -----------------------------------------------------------------------------------

def published_or_none(s3=None):
    """The pointer contents, or None if nothing has been published yet."""
    return _read_json(s3 or s3_client(), POINTER_KEY)


def current_gold(s3=None):
    """The published Gold run: {"run_id", "path", "published_at", "row_count", ...}.

    Readers use pointer["path"] (see table_uri) and never read run folders directly.
    """
    pointer = published_or_none(s3)
    if pointer is None:
        raise NoPublishedGold(
            f"No Gold has been published yet (s3://{GOLD_BUCKET}/{POINTER_KEY} is missing). "
            "Run build_gold, check_gold and publish_gold first."
        )
    return pointer


def describe_version(pointer):
    """Human-readable data version for captions, e.g. 'Data version: X, published Dec 02, 2026 00:15 UTC'."""
    published = datetime.fromisoformat(pointer["published_at"].replace("Z", "+00:00"))
    return f"Data version: {pointer['run_id']}, published {published:%b %d, %Y %H:%M} UTC"


def publish(run_id, metadata=None, s3=None):
    """Point readers at `run_id`. Refuses runs that haven't passed their audit.

    The switch is a single PUT of one small object. S3 replaces an object atomically: a reader's
    GET returns either the complete old pointer or the complete new one, never a mix or a
    partial file. Readers fetch the pointer once and then read three files from a run folder
    nobody writes to anymore, so they always see one consistent version of all Gold tables.
    """
    s3 = s3 or s3_client()
    marker = read_marker(run_id, s3)
    if marker is None:
        raise RunNotAudited(f"run {run_id} has no {MARKER_NAME}: it hasn't passed check_gold, so it can't be published")

    current = published_or_none(s3)
    if current is None:
        previous = None
    elif current["run_id"] != run_id:
        previous = current["run_id"]
    else:  # re-publishing the same run keeps the existing rollback target
        previous = current.get("previous_run_id")

    pointer = {
        "run_id": run_id,
        "path": run_path(run_id),
        "published_at": utc_now_iso(),
        "row_count": marker["row_count"],
        "checks": marker["checks"],
        "previous_run_id": previous,
        **(metadata or {}),
    }
    _write_json(s3, POINTER_KEY, pointer)
    return pointer


# --- audit marker ------------------------------------------------------------------------------

def read_marker(run_id, s3=None):
    return _read_json(s3 or s3_client(), _marker_key(run_id))


def write_marker(run_id, data, s3=None):
    _write_json(s3 or s3_client(), _marker_key(run_id), data)


def delete_marker(run_id, s3=None):
    (s3 or s3_client()).delete_object(Bucket=GOLD_BUCKET, Key=_marker_key(run_id))


# --- runs, retention -------------------------------------------------------------------------

def list_runs(s3=None):
    """Every run folder, oldest first by build time, with its audit status and row count.

    Sorted by when the files were written, not by name: Airflow run ids (manual__..., scheduled__...)
    and timestamp ids don't sort chronologically against each other.
    """
    s3 = s3 or s3_client()
    runs = {}
    for obj in _list_objects(s3, RUNS_PREFIX):
        run_id = obj["Key"][len(RUNS_PREFIX):].split("/", 1)[0]
        info = runs.setdefault(run_id, {"run_id": run_id, "built_at": obj["LastModified"]})
        info["built_at"] = min(info["built_at"], obj["LastModified"])
    for info in runs.values():
        marker = read_marker(info["run_id"], s3)
        info["audited"] = marker is not None
        info["row_count"] = marker["row_count"] if marker else None
    return sorted(runs.values(), key=lambda r: r["built_at"])


def runs_to_delete(run_ids_oldest_first, keep, protected):
    """Run ids to delete so the newest `keep` remain, never deleting anything in `protected`."""
    older = run_ids_oldest_first[:-keep] if keep > 0 else list(run_ids_oldest_first)
    return [r for r in older if r not in protected]


def delete_run(run_id, s3=None):
    """Delete a run folder. Refuses the published run, whatever the caller thinks."""
    s3 = s3 or s3_client()
    current = published_or_none(s3)
    if current and current["run_id"] == run_id:
        raise ValueError(f"refusing to delete the published run {run_id}")
    for obj in _list_objects(s3, f"{RUNS_PREFIX}{run_id}/"):
        s3.delete_object(Bucket=GOLD_BUCKET, Key=obj["Key"])
