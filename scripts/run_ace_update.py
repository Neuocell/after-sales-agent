#!/usr/bin/env python3
"""Build an ACE playbook from train traces. Does not read eval gold."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from after_sales.context.ace_update import (  # noqa: E402
    PLAYBOOK_PATH,
    update_default_playbook,
)
from after_sales.traces import DEFAULT_EVAL, DEFAULT_TRACE_PATH, TraceLeakError  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Update the ACE playbook from train traces.")
    parser.add_argument("--traces", type=Path, default=DEFAULT_TRACE_PATH)
    parser.add_argument("--eval", type=Path, default=DEFAULT_EVAL)
    parser.add_argument("--output", type=Path, default=PLAYBOOK_PATH)
    args = parser.parse_args(argv)
    if args.traces.resolve() == args.eval.resolve():
        sys.stderr.write("refusing to build a playbook from the eval file\n")
        return 1
    try:
        summary = update_default_playbook(args.traces, args.eval, args.output)
    except TraceLeakError as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    sys.stdout.write(json.dumps(summary, ensure_ascii=False, sort_keys=True) + "\n")
    sys.stdout.write("playbook updated from train traces only; no eval quality was measured\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
