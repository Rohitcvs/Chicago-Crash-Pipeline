"""Publish step of write -> audit -> publish for Gold.

    RUN_ID=<run_id> python gold/publish_gold.py     publish an audited run (or --run-id <run_id>)
    python gold/publish_gold.py --rollback-to <id>  point readers back at an earlier audited run
    python gold/publish_gold.py --list              show runs, row counts and which one is current

Publishing rewrites s3://gold/_current.json in one PUT (see gold_store.publish). Only runs with
checks_passed.json can be published or rolled back to. After publishing, old runs are pruned.
"""
import argparse
import os
import sys

from common import gold_store

KEEP_RUNS = 7  # run folders kept; the published run and the previous one (rollback target) are never deleted


def apply_retention(s3=None, keep=KEEP_RUNS):
    pointer = gold_store.current_gold(s3)
    protected = {pointer["run_id"], pointer.get("previous_run_id")}
    run_ids = [r["run_id"] for r in gold_store.list_runs(s3)]
    doomed = gold_store.runs_to_delete(run_ids, keep, protected)
    for run_id in doomed:
        gold_store.delete_run(run_id, s3)
    print(f"Retention: {len(run_ids) - len(doomed)} runs kept, {len(doomed)} deleted (keep {keep}, "
          f"plus current and previous)" + (f": {', '.join(doomed)}" if doomed else ""))
    return doomed


def rollback_message(target_id, current_id, runs):
    """How to describe a --rollback-to: forward or back depends on build times, not names.

    `runs` is gold_store.list_runs() output. If either build time is unknown (or they tie), say
    "Switched" rather than guess.
    """
    built = {r["run_id"]: r["built_at"] for r in runs}
    target, current = built.get(target_id), built.get(current_id)
    if target is None or current is None or target == current:
        return f"Switched published run to {target_id}"
    return f"Rolled {'forward' if target > current else 'back'} to {target_id}"


def format_runs(s3=None):
    pointer = gold_store.published_or_none(s3) or {}
    rows = []
    for r in reversed(gold_store.list_runs(s3)):  # newest first
        role = "CURRENT" if r["run_id"] == pointer.get("run_id") else (
            "previous" if r["run_id"] == pointer.get("previous_run_id") else "")
        rows.append((r["run_id"], f"{r['built_at']:%Y-%m-%d %H:%M:%S}", "yes" if r["audited"] else "NO",
                     f"{r['row_count']:,}" if r["row_count"] is not None else "-", role))
    header = ("RUN_ID", "BUILT (UTC)", "AUDITED", "ROWS", "")
    widths = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
    lines = ["  ".join(str(v).ljust(w) for v, w in zip(row, widths)).rstrip() for row in [header, *rows]]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Publish, roll back or list Gold runs")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--run-id", default=None, help="run to publish (default: $RUN_ID)")
    group.add_argument("--rollback-to", metavar="RUN_ID", help="re-publish an earlier audited run")
    group.add_argument("--list", action="store_true", help="list runs and exit")
    args = parser.parse_args()

    if args.list:
        print(format_runs())
        return

    if args.rollback_to:
        run_id, action = gold_store.make_run_id(args.rollback_to), "rollback"
    else:
        raw = args.run_id or os.getenv("RUN_ID")
        if not raw:
            sys.exit("publish_gold needs the run to publish: set RUN_ID or pass --run-id")
        run_id, action = gold_store.make_run_id(raw), "publish"

    before = gold_store.published_or_none()
    try:
        pointer = gold_store.publish(run_id, {"action": action})
    except gold_store.RunNotAudited as e:
        sys.exit(f"Refusing to {action}: {e}")

    if action == "rollback":
        headline = rollback_message(run_id, before["run_id"] if before else None, gold_store.list_runs())
    else:
        headline = f"Published Gold run {run_id}"
    print(f"{headline} ({pointer['row_count']:,} rows) -> s3://{gold_store.GOLD_BUCKET}/{gold_store.POINTER_KEY}")
    print(f"Previously published: {before['run_id'] if before else 'nothing'}")
    apply_retention()


if __name__ == "__main__":
    main()
