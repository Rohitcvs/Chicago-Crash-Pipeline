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


# --- history, time travel and maintenance -------------------------------------------------------

def amend_twice(table):
    delta_store.merge_into_silver(page(crash("A", 1, "2026-12-01T10:00Z"), crash("B", 0, "2026-12-01T10:00Z")), table)
    delta_store.merge_into_silver(page(crash("A", 2, "2026-12-02T09:00Z")), table)
    delta_store.merge_into_silver(page(crash("C", 0, "2026-12-03T09:00Z")), table)


def test_history_lists_every_commit_with_row_counts(table):
    amend_twice(table)
    rows = delta_store.history(table)
    assert [(r["version"], r["operation"]) for r in rows] == [(2, "MERGE"), (1, "MERGE"), (0, "WRITE")]
    assert (rows[1]["inserted"], rows[1]["updated"]) == (0, 1)   # the amendment of A
    assert (rows[0]["inserted"], rows[0]["updated"]) == (1, 0)   # new crash C
    assert rows[1]["files_added"] == 1 and rows[2]["files_added"] == 1  # MERGE and WRITE name these differently
    text = delta_store.format_history(rows)
    assert text.splitlines()[0].split()[:3] == ["VERSION", "TIME", "(UTC)"]


def test_read_crash_at_each_version(table):
    amend_twice(table)
    assert delta_store.read_crash("A", table, version=0)["injuries_total"] == 1
    assert delta_store.read_crash("A", table, version=1)["injuries_total"] == 2
    assert delta_store.read_crash("C", table, version=1) is None        # didn't exist yet
    assert delta_store.read_crash("C", table)["crash_record_id"] == "C"  # latest


def test_maintain_compacts_files_and_keeps_time_travel(table):
    amend_twice(table)
    before = len(delta_store.DeltaTable(table).file_uris())

    summary = delta_store.maintain(table)

    assert before > 1 and summary["files_before"] == before
    assert summary["files_after"] == 1                      # small files compacted into one
    assert summary["files_vacuumed"] == 0                   # nothing is older than 7 days yet
    assert sorted(delta_store.read_silver(table)["crash_record_id"]) == ["A", "B", "C"]  # same rows
    assert delta_store.read_crash("A", table, version=0)["injuries_total"] == 1          # still readable
    assert delta_store.history(table, limit=1)[0]["operation"] == "OPTIMIZE"


def test_maintain_refuses_a_retention_shorter_than_seven_days(table):
    amend_twice(table)
    with pytest.raises(ValueError, match="at least 168"):
        delta_store.maintain(table, retention_hours=24)


def test_cli_history_version_and_refused_vacuum(table, capsys):
    amend_twice(table)
    delta_store.main(["--table", table, "--history"])
    assert "MERGE" in capsys.readouterr().out
    delta_store.main(["--table", table, "--version", "0", "--crash-id", "A"])
    out = capsys.readouterr().out
    assert "Crash A at version 0" in out and "injuries_total" in out
    delta_store.main(["--table", table, "--version", "1"])
    assert "Version 1: 2 crashes" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="Refusing to vacuum"):
        delta_store.main(["--table", table, "--maintain", "--retention-hours", "1"])


# --- wrong schema is rejected, table untouched --------------------------------------------------

def assert_rejected(table, bad_page, match):
    delta_store.merge_into_silver(page(crash("A", 1, "2026-12-01T10:00Z")), table)
    version = delta_store.DeltaTable(table).version()
    with pytest.raises(delta_store.SchemaMismatch, match=match):
        delta_store.merge_into_silver(bad_page, table)
    assert delta_store.DeltaTable(table).version() == version   # no commit happened
    assert delta_store.read_silver(table)["crash_record_id"].tolist() == ["A"]


def test_page_missing_a_required_column_is_rejected(table):
    bad = page(crash("B", 0, "2026-12-01T10:00Z")).drop(columns="crash_date")
    assert_rejected(table, bad, "missing required column.*crash_date")


def test_page_missing_source_updated_at_is_rejected(table):
    bad = page(crash("B", 0, "2026-12-01T10:00Z")).drop(columns="source_updated_at")
    assert_rejected(table, bad, "source_updated_at")


def test_value_that_cannot_be_cast_is_rejected(table):
    bad = page(crash("B", "two", "2026-12-01T10:00Z"))
    assert_rejected(table, bad, "doesn't fit the Silver schema")


def test_null_crash_id_is_rejected(table):
    bad = page(crash(None, 0, "2026-12-01T10:00Z"))
    assert_rejected(table, bad, "null crash_record_id")
