#!/usr/bin/env python3
"""Run GEPA on the train split when the library and a model are available."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from after_sales.context.gepa_adapter import GepaUnavailable, optimize_prompt  # noqa: E402
from after_sales.traces import DEFAULT_EVAL, DEFAULT_TRAIN, TraceLeakError, load_cases  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Optimize the system prompt with GEPA.")
    parser.add_argument("--cases", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--eval", type=Path, default=DEFAULT_EVAL)
    parser.add_argument("--max-metric-calls", type=int, default=30)
    args = parser.parse_args(argv)
    if args.cases.resolve() == args.eval.resolve():
        sys.stderr.write("refusing to optimize on the eval file\n")
        return 1
    try:
        result = optimize_prompt(
            load_cases(args.cases),
            load_cases(args.eval),
            max_metric_calls=args.max_metric_calls,
        )
    except GepaUnavailable as exc:
        sys.stderr.write(f"{exc}\n")
        sys.stderr.write("GEPA did not run. No optimized prompt and no quality or cost numbers were produced.\n")
        return 3
    except TraceLeakError as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    sys.stdout.write(json.dumps({"used_eval_split": result["used_eval_split"]}, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
