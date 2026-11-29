#!/usr/bin/env python3
"""Build an SFT jsonl from rule-baseline traces.

Default filter keeps episodes that the existing scorer marks successful
and free of policy violations, so the partial-refund mistakes are not
copied into the supervised set. Pass --include-failures to keep every
train trace. Eval ids are checked again before the file is written.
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
    DEFAULT_SFT_MANIFEST,
    DEFAULT_SFT_PATH,
    DEFAULT_TRACE_PATH,
    TraceLeakError,
    build_sft_dataset,
    load_cases,
    validate_sft_examples,
    write_jsonl,
)


def _repo_relative(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the week-2 SFT dataset.")
    parser.add_argument("--traces", type=Path, default=DEFAULT_TRACE_PATH)
    parser.add_argument("--eval", type=Path, default=DEFAULT_EVAL)
    parser.add_argument("--output", type=Path, default=DEFAULT_SFT_PATH)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_SFT_MANIFEST)
    parser.add_argument(
        "--include-failures",
        action="store_true",
        help="Keep unsuccessful and policy-violating traces.",
    )
    args = parser.parse_args(argv)

    if not args.traces.exists():
        sys.stderr.write(f"trace file not found: {args.traces}\n")
        sys.stderr.write("run python3 scripts/collect_traces.py first\n")
        return 1
    records = []
    for line in args.traces.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    eval_cases = load_cases(args.eval)
    try:
        examples, manifest = build_sft_dataset(
            records,
            eval_cases,
            include_failures=args.include_failures,
        )
    except TraceLeakError as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    errors = validate_sft_examples(examples, eval_cases)
    if errors:
        sys.stderr.write(f"sft validation failed: {len(errors)} errors\n")
        for error in errors[:20]:
            sys.stderr.write(f"  {error}\n")
        return 1
    write_jsonl(args.output, examples)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest["traces_path"] = _repo_relative(args.traces)
    manifest["output"] = _repo_relative(args.output)
    args.manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    sys.stdout.write(f"# wrote {args.output} n={manifest['sft_examples']}\n")
    sys.stdout.write(json.dumps(manifest, ensure_ascii=False, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
