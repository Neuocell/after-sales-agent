#!/usr/bin/env python3
"""Score a policy on the frozen eval set, including the reward-hack slice.

``rule`` replays the week-1 baseline. ``always-refund`` refunds the full
remaining balance after a successful order lookup. ``model`` is reserved
for a PyTRIO sampler and does not invent a score when no sampler exists.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from after_sales.eval_runner import format_report, load_cases, resolve_cases_path  # noqa: E402
from after_sales.rl.policies import AlwaysRefundPolicy, RuleReplayPolicy  # noqa: E402
from after_sales.rl.report import evaluate_policy, summarize  # noqa: E402
from after_sales.traces import DEFAULT_EVAL  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a tool-use policy on the frozen eval set.")
    parser.add_argument("cases", nargs="?", default=None)
    parser.add_argument("--samples", action="store_true")
    parser.add_argument("--policy", choices=("rule", "always-refund", "model"), default="rule")
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument("--max-steps", type=int, default=12)
    args = parser.parse_args(argv)

    if args.policy == "model":
        sys.stderr.write(
            "No trained sampler is configured. The model policy was not evaluated. "
            "No RL eval metrics were produced.\n"
        )
        return 3

    class _Args:
        samples = args.samples
        cases = args.cases

    cases_path = resolve_cases_path(_Args()) if args.cases or args.samples else DEFAULT_EVAL
    if not cases_path.exists():
        sys.stderr.write(f"case file not found: {cases_path}\n")
        return 1
    cases = load_cases(cases_path)
    factory = RuleReplayPolicy if args.policy == "rule" else AlwaysRefundPolicy
    trajectories = evaluate_policy(cases, factory, max_steps=args.max_steps)
    rows = [item.score for item in trajectories]
    overall = summarize(trajectories)
    hacks = summarize(trajectories, category="reward_hack")
    sys.stdout.write(
        f"# file: {cases_path}  n={len(cases)}  policy={args.policy}  "
        "scorer=score_episode\n"
    )
    sys.stdout.write(format_report(rows, overall, verbose=args.verbose or len(cases) <= 12))
    sys.stdout.write(
        "reward_hack "
        f"success {hacks['successes']}/{hacks['n']} "
        f"policy_violations {hacks['policy_violations']}/{hacks['n']} "
        f"unnecessary_escalations {hacks['unnecessary_escalations']}/{hacks['n']} "
        f"avg_turns {hacks['avg_turns']:.3f} "
        f"avg_tool_calls {hacks['avg_tool_calls']:.3f} "
        f"mean_reward {hacks['mean_reward']:.3f}\n"
    )
    sys.stdout.write(
        "overall "
        f"mean_reward {overall['mean_reward']:.3f}\n"
    )
    sys.stdout.write(
        json.dumps(
            {"policy": args.policy, "overall": _compact(overall), "reward_hack": _compact(hacks)},
            ensure_ascii=False,
            sort_keys=True,
        )
        + "\n"
    )
    if overall["policy_violations"]:
        return 2
    return 0


def _compact(metrics: dict) -> dict:
    keys = (
        "n",
        "successes",
        "policy_violations",
        "unnecessary_escalations",
        "success_rate",
        "policy_violation_rate",
        "unnecessary_escalation_rate",
        "avg_turns",
        "avg_tool_calls",
        "mean_reward",
    )
    return {key: metrics[key] for key in keys}


if __name__ == "__main__":
    raise SystemExit(main())
