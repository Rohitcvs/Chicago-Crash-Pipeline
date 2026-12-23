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
- history / read_crash / maintain: commit log, one crash at any version, compaction + vacuum.

    python -m common.delta_store --history                   commits: version, time, rows inserted/updated
    python -m common.delta_store --version 3                 the table at version 3 (time travel)
    python -m common.delta_store --version 3 --crash-id ID   one crash as it was at version 3
    python -m common.delta_store --maintain                  compact small files, vacuum (7-day retention)

Functions take a path so tests can use a local folder; s3:// paths get the RustFS options.
Nothing touches the network at import time.
"""
import argparse
import os
import sys
from datetime import datetime, timezone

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

# Columns a page must carry for MERGE and Gold to be correct: the merge key, the version that
# decides updates, and the crash time. Other columns may be absent and are stored as null.
REQUIRED_COLUMNS = ["crash_record_id", "crash_date", "source_updated_at"]

# Vacuum deletes files that no version inside the retention window uses, which ends time travel
# to older versions. Never go below Delta's default of 7 days.
MIN_RETENTION_HOURS = 7 * 24


class SchemaMismatch(ValueError):
    """A page doesn't fit the Silver schema; it is rejected before anything is written."""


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
    """Cast one cleaned page to SCHEMA and return it as an Arrow table (columns in schema order).

    Raises SchemaMismatch (and writes nothing) if a required column is missing, crash_record_id
    is null, or a value can't be cast to its column type.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df]
    if missing:
        raise SchemaMismatch(f"page is missing required column(s): {', '.join(missing)}")
    if df["crash_record_id"].isna().any():
        raise SchemaMismatch("page has rows with a null crash_record_id")
    try:
        return _cast(df)
    except (ValueError, TypeError, pa.ArrowInvalid, pa.ArrowTypeError) as e:
        raise SchemaMismatch(f"page doesn't fit the Silver schema: {e}") from e


def _cast(df):
    out = pd.DataFrame(index=df.index)
    for col in TEXT_COLUMNS:
        out[col] = df[col].astype("string") if col in df else pd.Series(pd.NA, index=df.index, dtype="string")
    out["crash_date"] = pd.to_datetime(df["crash_date"]).astype("datetime64[us]")
    for col in NUMERIC_COLUMNS:
        out[col] = df[col].astype("float64") if col in df else float("nan")
    out["source_updated_at"] = pd.to_datetime(df["source_updated_at"], utc=True).astype("datetime64[us, UTC]")
    return pa.Table.from_pandas(out[SCHEMA.names], schema=SCHEMA, preserve_index=False)


def _newest_per_crash(df):
    """One row per crash_record_id within a page (MERGE needs unique source keys)."""
    ordered = df.sort_values("source_updated_at", ascending=False, na_position="last", kind="stable")
    return ordered.drop_duplicates(subset="crash_record_id")


def merge_into_silver(df, path=SILVER_TABLE):
    """Upsert one cleaned page. Creates the table on the first page. Returns the merge metrics
    (num_target_rows_inserted, num_target_rows_updated, ...).

    The page is conformed before anything touches the table, so a page with the wrong schema
    raises SchemaMismatch and the table stays exactly as it was.
    """
    if "source_updated_at" not in df:
        raise SchemaMismatch("page is missing required column(s): source_updated_at")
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


def _table(path, version=None):
    return DeltaTable(str(path), version=version, storage_options=storage_options(path))


def _first(metrics, *names):
    return next((metrics[n] for n in names if n in metrics), None)


def history(path=SILVER_TABLE, limit=None):
    """Commits, newest first: version, time (UTC), operation and the rows it inserted/updated."""
    rows = []
    for h in _table(path).history(limit):
        m = h.get("operationMetrics", {})
        rows.append({
            "version": h["version"],
            "timestamp": datetime.fromtimestamp(h["timestamp"] / 1000, tz=timezone.utc),
            "operation": h["operation"],
            "inserted": m.get("num_target_rows_inserted", m.get("num_added_rows")),
            "updated": m.get("num_target_rows_updated"),
            # Each operation names its file counts differently (WRITE, MERGE, OPTIMIZE)
            "files_added": _first(m, "num_added_files", "num_target_files_added", "numFilesAdded"),
            "files_removed": _first(m, "num_removed_files", "num_target_files_removed", "numFilesRemoved"),
        })
    return rows


def format_history(rows):
    header = ("VERSION", "TIME (UTC)", "OPERATION", "INSERTED", "UPDATED", "FILES +/-")
    body = [(r["version"], f"{r['timestamp']:%Y-%m-%d %H:%M:%S}", r["operation"],
             "-" if r["inserted"] is None else f"{r['inserted']:,}",
             "-" if r["updated"] is None else f"{r['updated']:,}",
             f"+{r['files_added'] or 0}/-{r['files_removed'] or 0}") for r in rows]
    widths = [max(len(str(x)) for x in col) for col in zip(header, *body)]
    return "\n".join("  ".join(str(v).ljust(w) for v, w in zip(row, widths)).rstrip() for row in [header, *body])


def read_crash(crash_id, path=SILVER_TABLE, version=None):
    """One crash as a dict at the given version (time travel), or None if it didn't exist then."""
    df = _table(path, version).to_pandas(engine="datafusion", filters=[("crash_record_id", "=", crash_id)])
    return None if df.empty else df.iloc[0].to_dict()


def maintain(path=SILVER_TABLE, retention_hours=MIN_RETENTION_HOURS):
    """Compact small files (optimize), then delete files no version inside the retention window
    needs (vacuum). Both only change files, never the table's rows. Returns a summary dict.

    Run it while the transformer is idle (e.g. right after the queue drains): only one writer
    may commit at a time on S3 storage (see AWS_S3_ALLOW_UNSAFE_RENAME).
    """
    if retention_hours < MIN_RETENTION_HOURS:
        raise ValueError(f"retention_hours must be at least {MIN_RETENTION_HOURS} (7 days); "
                         "shorter breaks time travel and can delete files a reader still needs")
    table = _table(path)
    files_before = len(table.file_uris())
    compacted = table.optimize.compact()
    table = _table(path)  # reload: compact committed a new version
    deleted = table.vacuum(retention_hours=retention_hours, dry_run=False)
    return {
        "files_before": files_before,
        "files_after": len(_table(path).file_uris()),
        "files_compacted": compacted.get("numFilesRemoved", 0),
        "files_written": compacted.get("numFilesAdded", 0),
        "files_vacuumed": len(deleted),
        "version": _table(path).version(),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Silver Delta table: history, time travel, maintenance")
    parser.add_argument("--table", default=SILVER_TABLE, help=f"table path (default {SILVER_TABLE})")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--history", action="store_true", help="list commits, newest first")
    group.add_argument("--version", type=int, metavar="N", help="read the table as of version N")
    group.add_argument("--maintain", action="store_true", help="optimize (compact) and vacuum")
    parser.add_argument("--limit", type=int, default=20, help="with --history: commits to show (default 20)")
    parser.add_argument("--crash-id", help="with --version: show one crash at that version")
    parser.add_argument("--retention-hours", type=int, default=MIN_RETENTION_HOURS,
                        help=f"with --maintain: vacuum retention (minimum and default {MIN_RETENTION_HOURS})")
    args = parser.parse_args(argv)

    if args.history:
        print(format_history(history(args.table, args.limit)))
    elif args.version is not None:
        if args.crash_id:
            crash = read_crash(args.crash_id, args.table, args.version)
            if crash is None:
                sys.exit(f"Crash {args.crash_id} is not in version {args.version}")
            print(f"Crash {args.crash_id} at version {args.version}:")
            for k, v in crash.items():
                print(f"  {k:24} {v}")
        else:
            df = read_silver(args.table, args.version)
            newest = df["source_updated_at"].max()
            print(f"Version {args.version}: {len(df):,} crashes, newest source update {newest}")
    else:
        try:
            summary = maintain(args.table, args.retention_hours)
        except ValueError as e:
            sys.exit(f"Refusing to vacuum: {e}")
        print(f"Optimize: {summary['files_before']} files -> {summary['files_after']} "
              f"({summary['files_compacted']} small files compacted into {summary['files_written']}); "
              f"vacuum deleted {summary['files_vacuumed']} unreferenced files older than {args.retention_hours} h. "
              f"Table now at version {summary['version']}.")


if __name__ == "__main__":
    main()
