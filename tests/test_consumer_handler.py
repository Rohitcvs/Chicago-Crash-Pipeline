"""The transformer's message handler: MERGE into the Silver Delta table, quarantine unchanged, ack last."""
import io
import json

import pandas as pd
import pytest

import consumer
from common import delta_store


class FakeS3:
    def __init__(self, bronze):
        self.bronze, self.puts = bronze, {}

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(json.dumps(self.bronze[Key]).encode())}

    def put_object(self, Bucket, Key, Body):
        self.puts[(Bucket, Key)] = Body

    def get_paginator(self, name):
        keys = self.bronze

        class Paginator:
            def paginate(self, Bucket, Prefix):
                return [{"Contents": [{"Key": k} for k in sorted(keys) if k.startswith(Prefix)]}]
        return Paginator()


class FakeChannel:
    def __init__(self):
        self.acked = []

    def basic_ack(self, delivery_tag):
        self.acked.append(delivery_tag)


class Method:
    delivery_tag = 7


def raw(crash_id, injuries, updated_at, **overrides):
    rec = {"crash_record_id": crash_id, "crash_date": "2026-12-01T08:00:00.000", ":updated_at": updated_at,
           "injuries_total": str(injuries), "crash_hour": "8", "crash_day_of_week": "3", "crash_month": "12",
           "latitude": "41.88", "longitude": "-87.63", "first_crash_type": "REAR END"}
    rec.update(overrides)
    return rec


@pytest.fixture
def silver(tmp_path, monkeypatch):
    path = str(tmp_path / "crashes_delta")
    monkeypatch.setattr(delta_store, "SILVER_TABLE", path)
    return path


def deliver(monkeypatch, key, records):
    s3, ch = FakeS3({key: records}), FakeChannel()
    monkeypatch.setattr(consumer, "s3", s3)
    consumer.handle_message(ch, Method, None, json.dumps({"bucket": "bronze", "key": key}))
    return s3, ch


def test_pages_are_merged_and_amendments_update_in_place(silver, monkeypatch, capsys):
    deliver(monkeypatch, "crashes/2026-12-01/p01.json",
            [raw("A", 1, "2026-12-01T10:00:00Z"), raw("B", 0, "2026-12-01T10:00:00Z")])
    s3, ch = deliver(monkeypatch, "crashes/2026-12-02/p01.json",
                     [raw("A", 2, "2026-12-02T10:00:00Z"), raw("C", 0, "2026-12-02T10:00:00Z")])

    out = capsys.readouterr().out
    assert "2 inserted, 0 updated" in out and "1 inserted, 1 updated, 0 unchanged" in out
    df = delta_store.read_silver(silver).set_index("crash_record_id")
    assert sorted(df.index) == ["A", "B", "C"] and df.loc["A", "injuries_total"] == 2
    assert ch.acked == [7]
    assert not any(k.startswith("crashes/") for _, k in s3.puts)  # no loose Silver Parquet files any more


def test_quarantine_is_unchanged_and_bad_rows_stay_out_of_silver(silver, monkeypatch):
    s3, ch = deliver(monkeypatch, "crashes/2026-12-01/p02.json",
                     [raw("A", 0, "2026-12-01T10:00:00Z"), raw("BAD", 0, "2026-12-01T10:00:00Z", crash_hour="25")])

    assert ch.acked == [7]
    quarantine = pd.read_parquet(io.BytesIO(s3.puts[("silver", "_quarantine/crashes/2026-12-01/p02.parquet")]))
    assert quarantine["crash_record_id"].tolist() == ["BAD"]
    assert quarantine["reason"].tolist() == ["crash_hour out of range"]
    assert delta_store.read_silver(silver)["crash_record_id"].tolist() == ["A"]


def test_page_with_only_bad_rows_creates_nothing_in_silver(silver, monkeypatch, capsys):
    bad_only = [raw("BAD", 0, "2026-12-01T10:00:00Z", crash_month="13")]
    _, ch = deliver(monkeypatch, "crashes/2026-12-01/p03.json", bad_only)
    assert "No valid rows to merge" in capsys.readouterr().out
    assert ch.acked == [7]
    assert not delta_store.DeltaTable.is_deltatable(silver)


def test_transformer_columns_match_the_silver_schema():
    # Two lists describe the same columns (clean() and the Delta schema); fail if they drift apart.
    # Order doesn't matter: conform() puts columns in schema order.
    assert set(consumer.KEEP_COLUMNS) | {"source_updated_at"} == set(delta_store.SCHEMA.names)
    assert set(consumer.NUMERIC_COLUMNS) == set(delta_store.NUMERIC_COLUMNS)


def test_wrong_schema_page_is_quarantined_whole_and_silver_untouched(silver, monkeypatch, capsys):
    deliver(monkeypatch, "crashes/2026-12-01/p01.json", [raw("A", 1, "2026-12-01T10:00:00Z")])
    version = delta_store.DeltaTable(silver).version()
    real_clean = consumer.clean

    def broken_clean(records):  # e.g. a future code change that drops a required column
        df, q = real_clean(records)
        return df.drop(columns="crash_date"), q
    monkeypatch.setattr(consumer, "clean", broken_clean)

    s3, ch = deliver(monkeypatch, "crashes/2026-12-02/p01.json",
                     [raw("A", 2, "2026-12-02T10:00:00Z"), raw("B", 0, "2026-12-02T10:00:00Z")])

    assert "REJECTED page (2 rows), Silver unchanged" in capsys.readouterr().out
    assert ch.acked == [7]  # acked: retrying the same page would fail the same way
    q = pd.read_parquet(io.BytesIO(s3.puts[("silver", "_quarantine/crashes/2026-12-02/p01.parquet")]))
    assert sorted(q["crash_record_id"]) == ["A", "B"]
    assert q["reason"].str.startswith("page rejected: page is missing required column(s): crash_date").all()
    assert delta_store.DeltaTable(silver).version() == version
    assert delta_store.read_silver(silver).set_index("crash_record_id").loc["A", "injuries_total"] == 1


def test_replay_bronze_rebuilds_silver_and_is_safe_to_repeat(silver, monkeypatch, capsys):
    day1, day2 = "2026-11-30T10:00:00Z", "2026-12-02T10:00:00Z"
    bronze = {
        "crashes/2026-11-30/full_page01.json": [raw("A", 1, day1), raw("B", 0, day1)],
        "crashes/2026-12-02/incr_page01.json": [raw("A", 2, day2), raw("C", 0, day2)],
        "crashes/2026-12-02/notes.txt": [],
    }
    monkeypatch.setattr(consumer, "s3", FakeS3(bronze))

    assert consumer.replay_bronze() == 2  # only .json pages
    df = delta_store.read_silver(silver).set_index("crash_record_id")
    assert sorted(df.index) == ["A", "B", "C"] and df.loc["A", "injuries_total"] == 2

    capsys.readouterr()
    version = delta_store.DeltaTable(silver).version()
    consumer.replay_bronze()  # again: nothing changes
    out = capsys.readouterr().out
    assert out.count("0 inserted, 0 updated") == 2
    assert len(delta_store.read_silver(silver)) == 3
    assert delta_store.DeltaTable(silver).version() >= version
