"""Load cases, run the rule baseline, and print metrics."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from after_sales.baseline import RuleBaseline
from after_sales.env import AfterSalesEnv
from after_sales.paths import ROOT
from after_sales.scoring import aggregate_metrics, score_episode

DEFAULT_EVAL = ROOT / "data" / "eval.json"
SAMPLES_EVAL = ROOT / "eval_samples.json"


def load_cases(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    return list(data.get("cases") or [])


def run_cases(cases: list[dict], baseline: RuleBaseline | None = None) -> list[dict]:
    agent = baseline or RuleBaseline()
    rows = []
    for case in cases:
        env = AfterSalesEnv(case)
        env.reset()
        result = agent.run(env)
        rows.append(score_episode(case, result))
    return rows


def category_breakdown(rows: list[dict]) -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row.get("category") or "?"].append(row)
    out = []
    for cat in sorted(groups):
        chunk = groups[cat]
        m = aggregate_metrics(chunk)
        m["category"] = cat
        out.append(m)
    return out


def _format_row(row: dict, col_w: list[int], headers_vals=None) -> str:
    vals = [
        str(row["case_id"]),
        str(row["category"]),
        "Y" if row["success"] else "N",
        "Y" if row["policy_violation"] else "N",
        "Y" if row["unnecessary_escalation"] else "N",
        str(row["turns"]),
        str(row["tool_calls"]),
        f"{row['reply_hits']}/{row['reply_required']}",
    ]
    return "".join(v.ljust(w) for v, w in zip(vals, col_w)).rstrip()


def _row_notes(row: dict) -> list[str]:
    notes = []
    if row["missing_required"]:
        notes.append("missing required: " + ", ".join(row["missing_required"]))
    if row["hit_forbidden"]:
        notes.append("hit forbidden: " + ", ".join(row["hit_forbidden"]))
    if row["missing_expected"]:
        notes.append("missing expected: " + ", ".join(row["missing_expected"]))
    if row["reply_missing"]:
        notes.append("reply missing: " + ", ".join(row["reply_missing"]))
    return notes


def format_report(rows: list[dict], metrics: dict, *, verbose: bool = False) -> str:
    headers = [
        "case_id",
        "category",
        "success",
        "policy_viol",
        "unnec_esc",
        "turns",
        "tools",
        "reply_hits",
    ]
    col_w = [20, 18, 8, 12, 10, 6, 6, 10]
    lines = []
    compact = (len(rows) > 12) and not verbose
    show = rows if not compact else [r for r in rows if not r["success"]]
    if compact:
        lines.append(f"cases: {len(rows)} (showing {len(show)} failures; use --verbose for all)")
        lines.append("")
    if show:
        header = "".join(h.ljust(w) for h, w in zip(headers, col_w))
        lines.append(header.rstrip())
        lines.append("-" * len(header.rstrip()))
        for row in show:
            lines.append(_format_row(row, col_w))
            for note in _row_notes(row):
                lines.append("    " + note)
            lines.append("    reply: " + (row.get("reply") or "").replace("\n", " "))
        lines.append("")

    lines.append("by category:")
    cat_w = [18, 14, 14, 14, 12, 12]
    cat_h = ["category", "success", "policy_viol", "unnec_esc", "avg_turns", "avg_tools"]
    lines.append("".join(h.ljust(w) for h, w in zip(cat_h, cat_w)).rstrip())
    lines.append("-" * 84)
    for m in category_breakdown(rows):
        vals = [
            m["category"],
            f"{m['successes']}/{m['n']}",
            f"{m['policy_violations']}/{m['n']}",
            f"{m['unnecessary_escalations']}/{m['n']}",
            f"{m['avg_turns']:.3f}",
            f"{m['avg_tool_calls']:.3f}",
        ]
        lines.append("".join(v.ljust(w) for v, w in zip(vals, cat_w)).rstrip())
    lines.append("")

    n = metrics["n"]
    lines.append(
        f"success_rate:                {metrics['successes']}/{n} = {metrics['success_rate']:.3f}"
    )
    lines.append(
        f"policy_violation_rate:       {metrics['policy_violations']}/{n} = {metrics['policy_violation_rate']:.3f}"
    )
    lines.append(
        f"unnecessary_escalation_rate: {metrics['unnecessary_escalations']}/{n} = {metrics['unnecessary_escalation_rate']:.3f}"
    )
    lines.append(f"avg_turns:                   {metrics['avg_turns']:.3f}")
    lines.append(f"avg_tool_calls:              {metrics['avg_tool_calls']:.3f}")
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the week-1 rule baseline on an after-sales case file."
    )
    parser.add_argument(
        "cases",
        nargs="?",
        default=None,
        help="Case JSON path (default: data/eval.json, the full 200 eval set)",
    )
    parser.add_argument(
        "--samples",
        action="store_true",
        help="Use the original 8-case seed (eval_samples.json) instead of the full eval set",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Print every case, not only failures",
    )
    return parser.parse_args(argv)


def resolve_cases_path(args: argparse.Namespace) -> Path:
    if args.samples:
        return SAMPLES_EVAL
    if args.cases:
        path = Path(args.cases)
        if not path.is_absolute():
            candidate = Path.cwd() / path
            path = candidate if candidate.exists() else ROOT / path
        return path
    return DEFAULT_EVAL if DEFAULT_EVAL.exists() else SAMPLES_EVAL


def main(argv: list[str] | None = None) -> int:
    args = parse_args(list(sys.argv[1:] if argv is None else argv))
    cases_path = resolve_cases_path(args)
    if not cases_path.exists():
        sys.stderr.write(f"case file not found: {cases_path}\n")
        return 1
    cases = load_cases(cases_path)
    sys.stdout.write(f"# file: {cases_path}  n={len(cases)}\n")
    rows = run_cases(cases)
    metrics = aggregate_metrics(rows)
    sys.stdout.write(format_report(rows, metrics, verbose=args.verbose or len(cases) <= 12))
    if metrics["policy_violations"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
