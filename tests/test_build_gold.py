"""Gold's input: one snapshot of the Silver Delta table, one row per crash, guarded by a uniqueness check."""
import duckdb
import pandas as pd
import pytest
from deltalake import write_deltalake

from build_gold import DuplicateCrashIds, create_crashes_table
from common import delta_store


def page(*rows):
    df = pd.DataFrame([{"crash_record_id": c, "injuries_total": n, "source_updated_at": ts} for c, n, ts in rows])
    df["crash_date"] = pd.Timestamp("2026-12-01 08:00")
    df["source_updated_at"] = pd.to_datetime(df["source_updated_at"], utc=True)
    return df


@pytest.fixture
def silver(tmp_path):
    return str(tmp_path / "crashes_delta")


def injuries(con, crash_id):
    return con.execute("SELECT injuries_total FROM crashes WHERE crash_record_id = ?", [crash_id]).fetchall()


def test_gold_reads_the_merged_silver_table(silver):
    delta_store.merge_into_silver(page(("A", 1, "2026-12-01T10:00Z"), ("B", 0, "2026-12-01T10:00Z")), silver)
    delta_store.merge_into_silver(page(("A", 2, "2026-12-02T10:00Z"), ("C", 0, "2026-12-02T10:00Z")), silver)
    con = duckdb.connect()

    version = create_crashes_table(con, silver)

    assert version == 1
    total, distinct = con.execute("SELECT COUNT(*), COUNT(DISTINCT crash_record_id) FROM crashes").fetchone()
    assert total == distinct == 3
    assert injuries(con, "A") == [(2.0,)]  # the amended version, merged in place


def test_gold_can_be_built_from_an_earlier_silver_version(silver):
    delta_store.merge_into_silver(page(("A", 1, "2026-12-01T10:00Z")), silver)
    delta_store.merge_into_silver(page(("A", 2, "2026-12-02T10:00Z")), silver)
    con = duckdb.connect()

    assert create_crashes_table(con, silver, version=0) == 0
    assert injuries(con, "A") == [(1.0,)]


def test_duplicate_crash_ids_in_silver_stop_the_build(silver):
    # Bypass MERGE with a plain append to simulate a broken Silver table
    delta_store.merge_into_silver(page(("A", 1, "2026-12-01T10:00Z")), silver)
    write_deltalake(silver, delta_store.conform(page(("A", 2, "2026-12-02T10:00Z"))), mode="append")

    with pytest.raises(DuplicateCrashIds, match="1 duplicate"):
        create_crashes_table(duckdb.connect(), silver)


def test_gold_columns_match_the_silver_schema(silver):
    delta_store.merge_into_silver(page(("A", 1, "2026-12-01T10:00Z")), silver)
    con = duckdb.connect()
    create_crashes_table(con, silver)
    columns = [c[0] for c in con.execute("DESCRIBE crashes").fetchall()]
    assert columns == delta_store.SCHEMA.names
