#!/usr/bin/env python3
"""Replay the rule baseline on the train split and write AgentGym traces.

Eval user_id and order_id values are rejected. The default output is
data/traces/train_rule.jsonl. This does not modify eval.json or train.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from after_sales.traces import (  # noqa: E402
    DEFAULT_EVAL,
    DEFAULT_TRACE_PATH,
    DEFAULT_TRAIN,
    TraceLeakError,
    TraceReplayError,
    collect_rule_traces,
    load_cases,
    write_jsonl,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect rule-baseline train traces.")
    parser.add_argument("--cases", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--eval", type=Path, default=DEFAULT_EVAL)
    parser.add_argument("--output", type=Path, default=DEFAULT_TRACE_PATH)
    args = parser.parse_args(argv)

    cases_path = args.cases.resolve()
    eval_path = args.eval.resolve()
    if cases_path == eval_path:
        sys.stderr.write("refusing to collect traces from the eval file\n")
        return 1
    train_cases = load_cases(cases_path)
    eval_cases = load_cases(eval_path)
    try:
        records, summary = collect_rule_traces(train_cases, eval_cases)
    except (TraceLeakError, TraceReplayError) as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    write_jsonl(args.output, records)
    sys.stdout.write(f"# wrote {args.output} n={summary['n']}\n")
    sys.stdout.write(json.dumps(summary, ensure_ascii=False, sort_keys=True) + "\n")
    sys.stdout.write(
        "train rule baseline "
        f"success {summary['successes']}/{summary['n']} "
        f"policy_violations {summary['policy_violations']}/{summary['n']} "
        f"unnecessary_escalations {summary['unnecessary_escalations']}/{summary['n']}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
