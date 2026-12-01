"""Gold dedupe: one row per crash, newest source version wins, legacy files still readable."""
import duckdb
import pandas as pd

from build_gold import create_crashes_table


def write(folder, name, rows, with_timestamp=True):
    df = pd.DataFrame(rows)
    if with_timestamp:
        df["source_updated_at"] = pd.to_datetime(df["source_updated_at"], utc=True)
    df.to_parquet(folder / name, index=False)


def build(folder):
    con = duckdb.connect()  # in-memory, no S3
    create_crashes_table(con, f"{folder.as_posix()}/*.parquet")
    return con


def injuries(con, crash_id):
    return con.execute("SELECT injuries_total FROM crashes WHERE crash_record_id = ?", [crash_id]).fetchall()


def test_newest_source_version_wins_even_if_its_file_sorts_first(tmp_path):
    # Same crash amended twice. The newest version sits in the file whose name sorts first,
    # so this only passes if source_updated_at (not the file name) decides.
    write(tmp_path, "a.parquet", [{"crash_record_id": "X", "injuries_total": 2,
                                   "source_updated_at": "2026-12-01T17:00:00Z"}])
    write(tmp_path, "b.parquet", [{"crash_record_id": "X", "injuries_total": 1,
                                   "source_updated_at": "2026-11-01T17:00:00Z"}])
    con = build(tmp_path)
    assert injuries(con, "X") == [(2,)]


def test_timestamped_row_beats_legacy_row_without_timestamp(tmp_path):
    # Legacy file (no source_updated_at column at all) sorts last by name but must still lose
    write(tmp_path, "a_new.parquet", [{"crash_record_id": "Y", "injuries_total": 1,
                                       "source_updated_at": "2026-11-30T17:00:00Z"}])
    write(tmp_path, "z_legacy.parquet", [{"crash_record_id": "Y", "injuries_total": 0}], with_timestamp=False)
    con = build(tmp_path)
    assert injuries(con, "Y") == [(1,)]


def test_legacy_rows_fall_back_to_newest_file(tmp_path):
    write(tmp_path, "2026-11-29.parquet", [{"crash_record_id": "W", "injuries_total": 0}], with_timestamp=False)
    write(tmp_path, "2026-11-30.parquet", [{"crash_record_id": "W", "injuries_total": 3}], with_timestamp=False)
    con = build(tmp_path)
    assert injuries(con, "W") == [(3,)]


def test_one_row_per_crash_across_mixed_schemas(tmp_path):
    write(tmp_path, "legacy.parquet", [{"crash_record_id": c, "injuries_total": 0} for c in "ABC"],
          with_timestamp=False)
    write(tmp_path, "new.parquet", [{"crash_record_id": c, "injuries_total": 1,
                                     "source_updated_at": "2026-12-01T00:00:00Z"} for c in "BCD"])
    con = build(tmp_path)
    total, distinct = con.execute("SELECT COUNT(*), COUNT(DISTINCT crash_record_id) FROM crashes").fetchone()
    assert total == distinct == 4
    assert "filename" in [c[0] for c in con.execute("DESCRIBE crashes").fetchall()]
