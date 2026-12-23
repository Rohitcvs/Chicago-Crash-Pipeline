"""Silver as one Delta Lake table (delta-rs, no Spark), stored in RustFS.

    s3://silver/crashes_delta/      Parquet data files + _delta_log/ (the transaction log)

Every write is an atomic, versioned commit in _delta_log/, so readers never see half a page,
and any earlier version can be read back (time travel).

- conform(df): casts a cleaned page to the one fixed Silver schema. pandas guesses types per
  page (an all-empty text column becomes float64), and Delta locks the first types it sees, so
  every page is cast explicitly before it is written.
- merge_into_silver(df, path): upsert by crash_record_id. New crashes are inserted; an existing
  crash is replaced only by a newer version from the source (source_updated_at), so replaying an
  old page can never undo an amendment.
- read_silver(path, version=None): the table as pandas, optionally at an earlier version.

Functions take a path so tests can use a local folder; s3:// paths get the RustFS options.
Nothing touches the network at import time.
"""
import os

import pandas as pd
import pyarrow as pa
from deltalake import DeltaTable, write_deltalake

SILVER_TABLE = "s3://silver/crashes_delta"

TEXT_COLUMNS = [
    "crash_record_id", "traffic_control_device", "weather_condition", "lighting_condition",
    "first_crash_type", "trafficway_type", "roadway_surface_cond", "road_defect", "crash_type",
    "damage", "prim_contributory_cause", "most_severe_injury",
]
NUMERIC_COLUMNS = [
    "posted_speed_limit", "num_units", "injuries_total", "injuries_fatal",
    "crash_hour", "crash_day_of_week", "crash_month", "latitude", "longitude",
]

# The fixed Silver schema. Numbers are float64 because they can be missing (an int column can't
# hold null in pandas without a special dtype); crash_date is local Chicago time with no time
# zone, as the source publishes it; source_updated_at is UTC.
SCHEMA = pa.schema(
    [pa.field("crash_record_id", pa.string(), nullable=False), pa.field("crash_date", pa.timestamp("us"))]
    + [pa.field(c, pa.string()) for c in TEXT_COLUMNS[1:]]
    + [pa.field(c, pa.float64()) for c in NUMERIC_COLUMNS]
    + [pa.field("source_updated_at", pa.timestamp("us", tz="UTC"))]
)

# Update an existing crash only with a newer source version. A stored row without a timestamp
# (loaded before the extractor requested :updated_at) is always replaced. NULL > x is NULL (false),
# so an incoming row without a timestamp never overwrites one that has it.
NEWER_SOURCE = "t.source_updated_at IS NULL OR s.source_updated_at > t.source_updated_at"


def storage_options(path):
    """RustFS connection settings for s3:// paths; None for local folders (tests)."""
    if not str(path).startswith("s3://"):
        return None
    return {
        "AWS_ENDPOINT_URL": os.getenv("S3_ENDPOINT", "http://localhost:9000"),
        "AWS_ACCESS_KEY_ID": "rustfsadmin",
        "AWS_SECRET_ACCESS_KEY": "rustfsadmin",
        "AWS_REGION": "us-east-1",
        "AWS_ALLOW_HTTP": "true",
        # S3 has no atomic "rename if absent", which Delta commits normally rely on. Safe here
        # because only one transformer writes to the table at a time.
        "AWS_S3_ALLOW_UNSAFE_RENAME": "true",
    }


def conform(df):
    """Cast one cleaned page to SCHEMA and return it as an Arrow table (columns in schema order)."""
    out = pd.DataFrame(index=df.index)
    for col in TEXT_COLUMNS:
        out[col] = df[col].astype("string") if col in df else pd.Series(pd.NA, index=df.index, dtype="string")
    out["crash_date"] = pd.to_datetime(df["crash_date"]).astype("datetime64[us]") if "crash_date" in df else pd.NaT
    for col in NUMERIC_COLUMNS:
        out[col] = df[col].astype("float64") if col in df else float("nan")
    if "source_updated_at" in df:
        out["source_updated_at"] = pd.to_datetime(df["source_updated_at"], utc=True).astype("datetime64[us, UTC]")
    else:
        out["source_updated_at"] = pd.Series(pd.NaT, index=df.index, dtype="datetime64[us, UTC]")
    return pa.Table.from_pandas(out[SCHEMA.names], schema=SCHEMA, preserve_index=False)


def _newest_per_crash(df):
    """One row per crash_record_id within a page (MERGE needs unique source keys)."""
    ordered = df.sort_values("source_updated_at", ascending=False, na_position="last", kind="stable")
    return ordered.drop_duplicates(subset="crash_record_id")


def merge_into_silver(df, path=SILVER_TABLE):
    """Upsert one cleaned page. Creates the table on the first page. Returns the merge metrics
    (num_target_rows_inserted, num_target_rows_updated, ...)."""
    source = conform(_newest_per_crash(df))
    options = storage_options(path)
    if not DeltaTable.is_deltatable(str(path), storage_options=options):
        write_deltalake(str(path), source, storage_options=options)
        return {"num_source_rows": source.num_rows, "num_target_rows_inserted": source.num_rows,
                "num_target_rows_updated": 0, "created_table": True}
    return (
        DeltaTable(str(path), storage_options=options)
        .merge(source, predicate="t.crash_record_id = s.crash_record_id", source_alias="s", target_alias="t")
        .when_matched_update_all(predicate=NEWER_SOURCE)
        .when_not_matched_insert_all()
        .execute()
    )


def read_silver(path=SILVER_TABLE, version=None):
    """The Silver table as pandas: the current version, or an earlier one (time travel)."""
    table = DeltaTable(str(path), version=version, storage_options=storage_options(path))
    return table.to_pandas(engine="datafusion")


def read_silver_arrow(path=SILVER_TABLE, version=None):
    """(Arrow table, version number): one consistent snapshot of Silver, for DuckDB to query.

    The version is the commit that was read, so a Gold build can say exactly which Silver it used.
    """
    table = DeltaTable(str(path), version=version, storage_options=storage_options(path))
    return table.to_pyarrow_table(engine="datafusion"), table.version()
