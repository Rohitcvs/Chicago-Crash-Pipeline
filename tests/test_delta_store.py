"""Silver Delta table: create, MERGE (insert, update in place, never older-over-newer), fixed schema
and time travel. Each test uses its own local folder; no RustFS needed."""
import pandas as pd
import pyarrow as pa
import pytest

from common import delta_store


def page(*rows):
    """A cleaned page like transformer.clean() returns: one dict per crash, only the fields that matter."""
    df = pd.DataFrame(rows)
    df["crash_date"] = pd.to_datetime(df.get("crash_date", "2026-12-01 08:00"))
    df["source_updated_at"] = pd.to_datetime(df["source_updated_at"], utc=True)
    return df


def crash(crash_id, injuries, updated_at, **extra):
    return {"crash_record_id": crash_id, "injuries_total": injuries, "source_updated_at": updated_at, **extra}


def silver(path, version=None):
    return delta_store.read_silver(path, version).set_index("crash_record_id")


@pytest.fixture
def table(tmp_path):
    return str(tmp_path / "crashes_delta")


def test_first_page_creates_the_table(table):
    first = page(crash("A", 0, "2026-12-01T10:00Z"), crash("B", 1, "2026-12-01T10:00Z"))
    metrics = delta_store.merge_into_silver(first, table)
    assert metrics["created_table"] and metrics["num_target_rows_inserted"] == 2
    df = delta_store.read_silver(table)
    assert sorted(df["crash_record_id"]) == ["A", "B"]
    assert list(df.columns) == delta_store.SCHEMA.names


def test_amended_crash_is_updated_in_place_and_new_one_inserted(table):
    delta_store.merge_into_silver(page(crash("A", 1, "2026-12-01T10:00Z")), table)

    metrics = delta_store.merge_into_silver(
        page(crash("A", 2, "2026-12-02T09:00Z"), crash("C", 0, "2026-12-02T09:00Z")), table)

    assert metrics["num_target_rows_updated"] == 1 and metrics["num_target_rows_inserted"] == 1
    df = silver(table)
    assert len(df) == 2
    assert df.loc["A", "injuries_total"] == 2  # 1 -> 2 injuries, still one row
    assert df.loc["A", "source_updated_at"] == pd.Timestamp("2026-12-02T09:00Z")


def test_older_version_does_not_overwrite_newer(table):
    delta_store.merge_into_silver(page(crash("A", 2, "2026-12-02T09:00Z")), table)

    metrics = delta_store.merge_into_silver(page(crash("A", 1, "2026-12-01T10:00Z")), table)

    assert metrics["num_target_rows_updated"] == 0
    assert silver(table).loc["A", "injuries_total"] == 2


def test_row_without_timestamp_is_replaced_but_never_replaces(table):
    delta_store.merge_into_silver(page(crash("L", 0, None)), table)  # legacy row, no :updated_at
    delta_store.merge_into_silver(page(crash("L", 3, "2026-12-01T10:00Z")), table)
    assert silver(table).loc["L", "injuries_total"] == 3

    delta_store.merge_into_silver(page(crash("L", 0, None)), table)  # replayed legacy page
    assert silver(table).loc["L", "injuries_total"] == 3


def test_reprocessing_the_same_page_adds_no_duplicates(table):
    p = page(crash("A", 0, "2026-12-01T10:00Z"), crash("B", 1, "2026-12-01T10:00Z"))
    delta_store.merge_into_silver(p, table)

    metrics = delta_store.merge_into_silver(p, table)  # e.g. a redelivered RabbitMQ message

    assert metrics["num_target_rows_inserted"] == 0 and metrics["num_target_rows_updated"] == 0
    df = delta_store.read_silver(table)
    assert len(df) == df["crash_record_id"].nunique() == 2


def test_duplicate_crash_within_one_page_keeps_the_newest(table):
    delta_store.merge_into_silver(page(crash("A", 1, "2026-12-01T10:00Z"), crash("A", 4, "2026-12-03T10:00Z")),
                                  table)
    assert silver(table).loc["A", "injuries_total"] == 4


def test_empty_text_column_does_not_lock_the_wrong_type(table):
    # In page 1, traffic_control_device is missing everywhere. clean() reindexes it in as NaN,
    # so pandas types it float64: the exact case that broke an unconformed Delta write.
    first = page(crash("A", 0, "2026-12-01T10:00Z", traffic_control_device=float("nan")))
    assert first["traffic_control_device"].dtype == "float64"
    delta_store.merge_into_silver(first, table)

    delta_store.merge_into_silver(page(crash("B", 0, "2026-12-01T10:00Z", traffic_control_device="STOP SIGN")), table)

    assert silver(table).loc["B", "traffic_control_device"] == "STOP SIGN"
    schema = delta_store.DeltaTable(table).schema().to_arrow()
    assert pa.schema(schema).field("traffic_control_device").type in (pa.string(), pa.large_string(), pa.string_view())


def test_conform_applies_the_fixed_schema():
    t = delta_store.conform(page(crash("A", 1, "2026-12-01T10:00Z", latitude=41.88)))
    assert t.schema == delta_store.SCHEMA
    assert t.column("injuries_total").to_pylist() == [1.0]  # int -> float64
    assert t.column("weather_condition").to_pylist() == [None]  # missing text column -> null string


def test_time_travel_reads_an_earlier_version(table):
    delta_store.merge_into_silver(page(crash("A", 1, "2026-12-01T10:00Z")), table)   # version 0
    delta_store.merge_into_silver(page(crash("A", 2, "2026-12-02T09:00Z")), table)   # version 1

    assert silver(table, version=0).loc["A", "injuries_total"] == 1
    assert silver(table, version=1).loc["A", "injuries_total"] == 2
    assert silver(table).loc["A", "injuries_total"] == 2


def test_s3_paths_get_rustfs_options_and_local_paths_none(monkeypatch):
    monkeypatch.setenv("S3_ENDPOINT", "http://rustfs:9000")
    opts = delta_store.storage_options("s3://silver/crashes_delta")
    assert opts["AWS_ENDPOINT_URL"] == "http://rustfs:9000"
    assert opts["AWS_ALLOW_HTTP"] == "true" and opts["AWS_S3_ALLOW_UNSAFE_RENAME"] == "true"
    assert delta_store.storage_options("/tmp/table") is None
