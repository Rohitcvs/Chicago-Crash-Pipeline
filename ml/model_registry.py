"""Pure model-registry rules: the validation gate and version retention.

No I/O here, so train.py's decisions can be unit-tested without S3.
"""


def gate_failures(new_auc, current_auc, min_auc, max_drop):
    """Reasons the new model must not be promoted; an empty list means promote.

    current_auc is None when nothing has been promoted yet, which skips the comparison check.
    """
    failures = []
    if new_auc < min_auc:
        failures.append(f"ROC AUC {new_auc:.3f} is below the minimum of {min_auc:.3f}")
    # Round the threshold: 0.824 - 0.01 is 0.8139999999999999 in floating point, which would
    # wrongly reject a model scoring exactly 0.814
    if current_auc is not None and new_auc < round(current_auc - max_drop, 6):
        failures.append(
            f"ROC AUC {new_auc:.3f} is more than {max_drop} below the current model's {current_auc:.3f}"
        )
    return failures


def versions_to_delete(versions, keep, protected=None):
    """Versions to remove so only the newest `keep` remain, never deleting `protected`.

    Versions are UTC timestamps like 20261201T231346Z, which sort chronologically as text.
    """
    newest_first = sorted(versions, reverse=True)
    return [v for v in newest_first[keep:] if v != protected]
