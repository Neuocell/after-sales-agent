#!/usr/bin/env python3
"""Write the week-4 quality/cost table.

Measures the rule baseline on the frozen eval set. Static prompt, ACE, and
GEPA stay not_run unless a model run is recorded elsewhere. Missing rows are
null, not zeros.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from after_sales.context.compare import TABLE_PATH, build_table, render_markdown  # noqa: E402
from after_sales.paths import ROOT as PACKAGE_ROOT  # noqa: E402
from after_sales.traces import load_cases  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Compare static prompt, ACE, and GEPA.")
    parser.add_argument("--cases", type=Path, default=None, help="Eval cases. Default: data/eval.json")
    parser.add_argument("--output", type=Path, default=PACKAGE_ROOT / TABLE_PATH)
    parser.add_argument("--markdown", type=Path, default=None)
    args = parser.parse_args(argv)
    cases = load_cases(args.cases) if args.cases else None
    table = build_table(cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(table, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    markdown = render_markdown(table)
    if args.markdown:
        args.markdown.write_text(markdown, encoding="utf-8")
    sys.stdout.write(markdown)
    sys.stdout.write(f"# wrote {args.output}\n")
    measured = [row["method"] for row in table["rows"] if row["status"] == "measured"]
    skipped = [row["method"] for row in table["rows"] if row["status"] != "measured"]
    sys.stdout.write(f"# measured: {', '.join(measured) or 'none'}\n")
    sys.stdout.write(f"# not_run: {', '.join(skipped) or 'none'}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
