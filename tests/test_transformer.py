"""Transformer clean(): types, dedupe, 0/0 coordinates and quarantine of invalid rows."""
import pandas as pd
import pytest

from consumer import clean


def record(**overrides):
    """A valid raw record as the Socrata API returns it (all values are strings)."""
    base = {
        "crash_record_id": "abc",
        "crash_date": "2026-11-14T00:20:00.000",
        ":updated_at": "2026-11-30T17:09:12.805Z",
        "posted_speed_limit": "30",
        "num_units": "2",
        "injuries_total": "0",
        "injuries_fatal": "0",
        "crash_hour": "0",
        "crash_day_of_week": "7",
        "crash_month": "11",
        "latitude": "41.88",
        "longitude": "-87.63",
        "first_crash_type": "REAR END",
    }
    base.update(overrides)
    return {k: v for k, v in base.items() if v is not None}  # None = field absent, like the API


def test_valid_record_converts_types():
    df, quarantined = clean([record()])

    assert len(df) == 1 and quarantined.empty
    assert df["crash_date"].iloc[0] == pd.Timestamp("2026-11-14 00:20:00")
    assert pd.api.types.is_datetime64_any_dtype(df["crash_date"])
    assert df["posted_speed_limit"].iloc[0] == 30
    assert pd.api.types.is_numeric_dtype(df["crash_hour"])
    assert df["source_updated_at"].iloc[0] == pd.Timestamp("2026-11-30 17:09:12.805", tz="UTC")
    assert str(df["source_updated_at"].dtype) == "datetime64[us, UTC]"


def test_legacy_record_without_updated_at_gets_null_timestamp():
    df, _ = clean([record(**{":updated_at": None})])
    assert pd.isna(df["source_updated_at"].iloc[0])
    assert str(df["source_updated_at"].dtype) == "datetime64[us, UTC]"  # same type as new files


@pytest.mark.parametrize("overrides, reason", [
    ({"crash_record_id": None}, "missing crash_record_id"),
    ({"crash_date": None}, "missing or invalid crash_date"),
    ({"crash_date": "not a date"}, "missing or invalid crash_date"),
])
def test_rows_without_id_or_date_are_quarantined_not_kept(overrides, reason):
    df, quarantined = clean([record(crash_record_id="good"), record(**overrides)])
    assert df["crash_record_id"].tolist() == ["good"]  # only the valid row reaches Silver
    assert len(quarantined) == 1
    assert reason in quarantined["reason"].iloc[0]


def test_duplicates_are_dropped_not_quarantined():
    df, quarantined = clean([record(), record(), record(crash_record_id="xyz")])
    assert sorted(df["crash_record_id"]) == ["abc", "xyz"]
    assert quarantined.empty


def test_zero_coordinates_become_null_and_row_is_kept():
    df, quarantined = clean([record(latitude="0", longitude="0")])
    assert len(df) == 1 and quarantined.empty
    assert df[["latitude", "longitude"]].isna().all(axis=None)


@pytest.mark.parametrize("overrides, reason", [
    ({"posted_speed_limit": "fast"}, "posted_speed_limit is not a number"),
    ({"crash_hour": "25"}, "crash_hour out of range"),
    ({"crash_day_of_week": "0"}, "crash_day_of_week out of range"),
    ({"crash_month": "13"}, "crash_month out of range"),
    ({"posted_speed_limit": "120"}, "posted_speed_limit out of range"),
    ({"injuries_total": "-1"}, "injuries_total out of range"),
    ({"crash_hour": None}, "missing crash_hour"),
    ({"latitude": "40.71", "longitude": "-74.00"}, "coordinates outside Chicago"),
    ({"latitude": "41.88", "longitude": None}, "coordinates outside Chicago"),
])
def test_invalid_values_go_to_quarantine_with_reason(overrides, reason):
    df, quarantined = clean([record(**overrides)])
    assert df.empty
    assert quarantined["reason"].tolist() == [reason]


def test_quarantine_keeps_raw_values_and_lists_every_problem():
    _, quarantined = clean([record(crash_hour="99", posted_speed_limit="fast")])
    row = quarantined.iloc[0]
    assert row["reason"] == "posted_speed_limit is not a number; crash_hour out of range"
    assert row["posted_speed_limit"] == "fast"  # original text kept for debugging
    assert row["crash_record_id"] == "abc"
    assert "source_updated_at" in quarantined.columns
