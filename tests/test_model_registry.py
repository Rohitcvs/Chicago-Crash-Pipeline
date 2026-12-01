"""Model validation gate and version retention (pure functions, no S3)."""
import pytest

from model_registry import gate_failures, versions_to_delete

MIN, DROP = 0.78, 0.01


def test_promote_when_no_current_model():
    assert gate_failures(0.81, None, MIN, DROP) == []


def test_promote_when_better_than_current():
    assert gate_failures(0.83, 0.81, MIN, DROP) == []


@pytest.mark.parametrize("new, current", [(0.814, 0.824), (0.80, 0.81)])
def test_promote_at_exactly_the_allowed_drop(new, current):
    # 0.824 - 0.01 is 0.8139999999999999 in floating point; the gate must not reject 0.814
    assert gate_failures(new, current, MIN, DROP) == []


def test_reject_below_minimum():
    failures = gate_failures(0.75, None, MIN, DROP)
    assert len(failures) == 1 and "below the minimum" in failures[0]


def test_reject_drop_larger_than_allowed():
    failures = gate_failures(0.80, 0.815, MIN, DROP)
    assert len(failures) == 1 and "below the current model" in failures[0]


def test_reject_reports_every_reason():
    assert len(gate_failures(0.70, 0.81, MIN, DROP)) == 2


def versions(n):
    return [f"202612{day:02d}T000000Z" for day in range(1, n + 1)]  # oldest first


def test_keep_newest_versions_and_delete_the_rest():
    v = versions(31)
    assert versions_to_delete(v, keep=30) == [v[0]]  # only the oldest goes


def test_nothing_deleted_under_the_limit():
    assert versions_to_delete(versions(5), keep=30) == []


def test_protected_version_is_never_deleted():
    v = versions(31)
    assert versions_to_delete(v, keep=30, protected=v[0]) == []


def test_order_of_input_does_not_matter():
    v = versions(31)
    assert versions_to_delete(list(reversed(v)), keep=30) == [v[0]]
