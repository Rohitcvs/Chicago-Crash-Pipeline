"""Each Gold quality check: one passing and one failing fixture, all in-memory DuckDB."""
from datetime import datetime

import duckdb
import pandas as pd
import pytest

import check_gold as qc

NOW = datetime(2026, 12, 1, 23, 0)


def good_rows():
    return pd.DataFrame({
        "crash_record_id": ["a", "b", "c"],
        "crash_date": pd.to_datetime(["2026-11-30 08:00", "2026-11-30 17:30", "2026-12-01 02:15"]),
        "crash_hour": [8, 17, 2],
        "crash_day_of_week": [2, 2, 3],
        "crash_month": [11, 11, 12],
        "has_injury": [0, 1, 0],
        "latitude": [41.88, None, 41.75],
        "longitude": [-87.63, None, -87.60],
        "posted_speed_limit": [30, None, 25],
    })


def con_with(df):
    con = duckdb.connect()
    con.register("rows", df)
    con.execute("CREATE TABLE crash_features AS SELECT * FROM rows")
    return con


def broken(**changes):
    """good_rows() with the first row's columns overwritten."""
    df = good_rows()
    for col, value in changes.items():
        df[col] = df[col].astype(object)
        df.at[0, col] = value
    return df


def test_all_checks_pass_on_clean_data():
    results = qc.run_checks(con_with(good_rows()), previous_count=3, now=NOW)
    assert [r.name for r in results if not r.passed] == []
    assert len(results) == 7


# --- row count --------------------------------------------------------------------------------

@pytest.mark.parametrize("previous, passed", [(None, True), (3, True), (3.1, True), (4, False)])
def test_row_count_against_previous_run(previous, passed):
    # 3 rows now: 4 -> 3 is a 25% drop (fail); 3.1 -> 3 is about 3% (pass)
    assert qc.check_row_count(con_with(good_rows()), previous).passed is passed


def test_row_count_fails_on_empty_table():
    assert not qc.check_row_count(con_with(good_rows().iloc[0:0]), None).passed


# --- crash_record_id ----------------------------------------------------------------------------

def test_crash_id_passes_when_unique():
    assert qc.check_crash_id(con_with(good_rows())).passed


@pytest.mark.parametrize("value, message", [("b", "1 duplicate ids"), (None, "1 null ids")])
def test_crash_id_fails_on_duplicate_or_null(value, message):
    result = qc.check_crash_id(con_with(broken(crash_record_id=value)))
    assert not result.passed and message in result.detail


# --- has_injury, time parts, coordinates, speed limit -----------------------------------------

@pytest.mark.parametrize("check, bad", [
    (qc.check_has_injury, {"has_injury": 2}),
    (qc.check_time_parts, {"crash_hour": 24}),
    (qc.check_time_parts, {"crash_day_of_week": 0}),
    (qc.check_time_parts, {"crash_month": 13}),
    (qc.check_time_parts, {"crash_hour": None}),
    (qc.check_coordinates, {"latitude": 40.71, "longitude": -74.00}),  # New York
    (qc.check_coordinates, {"longitude": None}),  # half missing
    (qc.check_speed_limit, {"posted_speed_limit": 120}),
    (qc.check_speed_limit, {"posted_speed_limit": -5}),
])
def test_value_checks_pass_on_clean_data_and_fail_on_bad_value(check, bad):
    assert check(con_with(good_rows())).passed
    result = check(con_with(broken(**bad)))
    assert not result.passed
    assert "1 rows" in result.detail


def test_null_coordinates_and_speed_limit_are_allowed():
    # good_rows() already has a row with null lat/lon and null speed limit
    assert qc.check_coordinates(con_with(good_rows())).passed
    assert qc.check_speed_limit(con_with(good_rows())).passed


# --- freshness --------------------------------------------------------------------------------

def test_freshness_passes_when_newest_crash_is_recent():
    assert qc.check_freshness(con_with(good_rows()), NOW).passed


def test_freshness_fails_when_newest_crash_is_too_old():
    result = qc.check_freshness(con_with(good_rows()), datetime(2026, 12, 20))
    assert not result.passed and "limit 7" in result.detail


# --- output -------------------------------------------------------------------------------------

def test_format_results_shows_pass_and_fail():
    results = qc.run_checks(con_with(broken(has_injury=5)), previous_count=None, now=NOW)
    table = qc.format_results(results)
    assert "has_injury_binary" in table and "FAIL" in table and "PASS" in table
