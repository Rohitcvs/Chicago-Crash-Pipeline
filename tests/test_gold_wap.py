"""Write -> audit -> publish for Gold: pointer, audit marker, retention and rollback (in-memory S3)."""
import re
import sys
from datetime import datetime

import duckdb
import pandas as pd
import pytest

import check_gold
import publish_gold
from common import gold_store
from conftest import audit_run, build_run

NOW = datetime(2026, 12, 1, 23, 0)


def crash_features(n_rows=3, has_injury=0):
    """A DuckDB connection with a valid crash_features table of n_rows rows."""
    df = pd.DataFrame({
        "crash_record_id": [f"id{i}" for i in range(n_rows)],
        "crash_date": pd.to_datetime(["2026-12-01 08:00"] * n_rows),
        "crash_hour": [8] * n_rows, "crash_day_of_week": [3] * n_rows, "crash_month": [12] * n_rows,
        "has_injury": [has_injury] * n_rows,
        "latitude": [41.88] * n_rows, "longitude": [-87.63] * n_rows, "posted_speed_limit": [30] * n_rows,
    })
    con = duckdb.connect()
    con.register("rows", df)
    con.execute("CREATE TABLE crash_features AS SELECT * FROM rows")
    return con


def publish_audited(s3, run_id, row_count=100):
    build_run(s3, run_id)
    audit_run(s3, run_id, row_count)
    return gold_store.publish(run_id, s3=s3)


# --- run ids -------------------------------------------------------------------------------------

def test_run_id_from_airflow_is_made_safe_and_stable():
    raw = "scheduled__2026-12-02T00:00:00+00:00"
    assert gold_store.make_run_id(raw) == "scheduled__2026-12-02T00-00-00-00-00"
    assert gold_store.make_run_id(raw) == gold_store.make_run_id(raw)  # build/check/publish agree


def test_run_id_defaults_to_utc_timestamp():
    assert re.fullmatch(r"\d{8}T\d{6}Z", gold_store.make_run_id(None))


@pytest.mark.parametrize("bad", ["..", "."])
def test_run_id_rejects_path_tricks(bad):
    with pytest.raises(ValueError):
        gold_store.make_run_id(bad)


# --- pointer and publish -------------------------------------------------------------------------

def test_current_gold_raises_clearly_when_nothing_published(s3):
    with pytest.raises(gold_store.NoPublishedGold, match="No Gold has been published"):
        gold_store.current_gold(s3)


def test_publish_refuses_a_run_without_checks_passed(s3):
    build_run(s3, "r1")
    with pytest.raises(gold_store.RunNotAudited):
        gold_store.publish("r1", s3=s3)
    assert gold_store.published_or_none(s3) is None  # nothing was published


def test_publish_writes_pointer_and_current_gold_reads_it_back(s3):
    publish_audited(s3, "r1", row_count=123)
    pointer = gold_store.current_gold(s3)
    assert pointer["run_id"] == "r1"
    assert pointer["path"] == "s3://gold/runs/r1/"
    assert pointer["row_count"] == 123
    assert pointer["checks"][0]["name"] == "row_count"
    assert pointer["previous_run_id"] is None
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", pointer["published_at"])
    assert gold_store.table_uri(pointer["path"], "crash_features") == "s3://gold/runs/r1/crash_features.parquet"


def test_publish_is_a_single_pointer_write(s3):
    build_run(s3, "r1")
    audit_run(s3, "r1")
    before = set(s3.keys())
    gold_store.publish("r1", s3=s3)
    assert set(s3.keys()) - before == {"_current.json"}  # nothing else is created or changed


def test_second_publish_remembers_the_previous_run(s3):
    publish_audited(s3, "r1")
    publish_audited(s3, "r2")
    assert gold_store.current_gold(s3)["previous_run_id"] == "r1"


# --- audit -------------------------------------------------------------------------------------

def test_failed_audit_leaves_the_pointer_unchanged(s3):
    publish_audited(s3, "good", row_count=3)
    pointer_before = s3.json("_current.json")
    build_run(s3, "bad")
    audit_run(s3, "bad")  # a stale marker from an earlier audit must not survive a failing one

    results, passed, _ = check_gold.audit_run(crash_features(has_injury=7), "bad", NOW, s3)

    assert not passed
    assert s3.json("_current.json") == pointer_before
    assert gold_store.read_marker("bad", s3) is None
    with pytest.raises(gold_store.RunNotAudited):
        gold_store.publish("bad", s3=s3)


def test_passing_audit_writes_marker_but_does_not_publish(s3):
    publish_audited(s3, "old", row_count=3)
    build_run(s3, "new")
    _, passed, _ = check_gold.audit_run(crash_features(), "new", NOW, s3)

    assert passed
    marker = gold_store.read_marker("new", s3)
    assert marker["row_count"] == 3 and marker["compared_with_run_id"] == "old"
    assert len(marker["checks"]) == 7
    assert gold_store.current_gold(s3)["run_id"] == "old"  # still the old one until publish


def test_row_count_compares_against_the_published_run(s3):
    publish_audited(s3, "big", row_count=100)
    results, passed, _ = check_gold.audit_run(crash_features(n_rows=3), "small", NOW, s3)
    row_count = next(r for r in results if r.name == "row_count")
    assert not passed and not row_count.passed
    assert "vs 100 in the published run" in row_count.detail


def test_row_count_comparison_is_skipped_when_nothing_is_published(s3):
    results, passed, published = check_gold.audit_run(crash_features(n_rows=3), "first", NOW, s3)
    row_count = next(r for r in results if r.name == "row_count")
    assert passed and published is None
    assert "nothing published yet" in row_count.detail


# --- retention ---------------------------------------------------------------------------------

def test_runs_to_delete_keeps_newest_and_protected():
    runs = [f"r{i:02d}" for i in range(10)]  # oldest first
    assert gold_store.runs_to_delete(runs, keep=7, protected=set()) == ["r00", "r01", "r02"]
    assert gold_store.runs_to_delete(runs, keep=7, protected={"r00", "r02"}) == ["r01"]
    assert gold_store.runs_to_delete(runs[:5], keep=7, protected=set()) == []


def test_retention_keeps_newest_seven_plus_current_and_previous(s3):
    publish_audited(s3, "r00")
    publish_audited(s3, "r01")  # current r01, previous r00: both are among the oldest
    for i in range(2, 12):
        build_run(s3, f"r{i:02d}")

    deleted = publish_gold.apply_retention(s3)

    remaining = [r["run_id"] for r in gold_store.list_runs(s3)]
    assert remaining == ["r00", "r01"] + [f"r{i:02d}" for i in range(5, 12)]
    assert deleted == ["r02", "r03", "r04"]


def test_runs_are_ordered_by_build_time_not_name(s3):
    build_run(s3, "zzz")
    build_run(s3, "aaa")
    assert [r["run_id"] for r in gold_store.list_runs(s3)] == ["zzz", "aaa"]


def test_the_published_run_can_never_be_deleted(s3):
    publish_audited(s3, "live")
    with pytest.raises(ValueError):
        gold_store.delete_run("live", s3)


# --- rollback and the publish_gold CLI ----------------------------------------------------------

def run_cli(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["publish_gold.py", *args])
    publish_gold.main()


def test_rollback_switches_the_pointer(s3, monkeypatch):
    publish_audited(s3, "r1")
    publish_audited(s3, "r2")
    run_cli(monkeypatch, "--rollback-to", "r1")
    pointer = gold_store.current_gold(s3)
    assert pointer["run_id"] == "r1" and pointer["action"] == "rollback"
    assert pointer["previous_run_id"] == "r2"  # so you can roll forward again


def test_rollback_message_says_back_or_forward_by_build_time(s3, monkeypatch, capsys):
    publish_audited(s3, "r1")
    publish_audited(s3, "r2")
    run_cli(monkeypatch, "--rollback-to", "r1")
    assert "Rolled back to r1" in capsys.readouterr().out
    run_cli(monkeypatch, "--rollback-to", "r2")
    assert "Rolled forward to r2" in capsys.readouterr().out


def test_rollback_message_falls_back_when_timing_is_unknown():
    t = datetime(2026, 12, 1)
    runs = [{"run_id": "a", "built_at": t}, {"run_id": "b", "built_at": t}]
    assert publish_gold.rollback_message("a", "gone", runs) == "Switched published run to a"
    assert publish_gold.rollback_message("a", None, runs) == "Switched published run to a"
    assert publish_gold.rollback_message("a", "b", runs) == "Switched published run to a"  # tie


def test_rollback_refuses_an_unaudited_run(s3, monkeypatch):
    publish_audited(s3, "r1")
    build_run(s3, "unaudited")
    before = s3.json("_current.json")
    with pytest.raises(SystemExit, match="Refusing to rollback"):
        run_cli(monkeypatch, "--rollback-to", "unaudited")
    assert s3.json("_current.json") == before


def test_cli_publish_uses_run_id_env_and_refuses_unaudited(s3, monkeypatch):
    build_run(s3, "scheduled__2026-12-02T00-00-00-00-00")
    monkeypatch.setenv("RUN_ID", "scheduled__2026-12-02T00:00:00+00:00")  # raw Airflow run id
    with pytest.raises(SystemExit, match="Refusing to publish"):
        run_cli(monkeypatch)
    audit_run(s3, "scheduled__2026-12-02T00-00-00-00-00")
    run_cli(monkeypatch)
    assert gold_store.current_gold(s3)["run_id"] == "scheduled__2026-12-02T00-00-00-00-00"


def test_list_shows_current_and_previous(s3, monkeypatch, capsys):
    publish_audited(s3, "r1", row_count=1000)
    publish_audited(s3, "r2", row_count=2000)
    build_run(s3, "r3")
    run_cli(monkeypatch, "--list")
    out = capsys.readouterr().out
    assert re.search(r"r2 .* yes +2,000 +CURRENT", out)
    assert re.search(r"r1 .* yes +1,000 +previous", out)
    assert re.search(r"r3 .* NO +-", out)
