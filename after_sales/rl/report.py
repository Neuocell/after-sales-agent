"""Score rollouts with the existing metrics, plus the reward-hack slice.

Official rates come from ``aggregate_metrics`` on ``score_episode`` rows.
``mean_reward`` is the mean of ``episode_reward`` on those same rows.
"""

from __future__ import annotations

import json

from after_sales.agentgym_env import AfterSalesGymEnv
from after_sales.reward import episode_reward
from after_sales.rl.advantage import assign_group_advantages
from after_sales.rl.policies import AlwaysRefundPolicy, RuleReplayPolicy
from after_sales.rl.rollout import Trajectory, rollout_episode
from after_sales.scoring import aggregate_metrics
from after_sales.traces import TraceLeakError, assert_no_eval_ids, load_eval_ids
from after_sales.validate_dataset import _order_ids_in_case


def require_train_only(cases: list[dict], eval_cases: list[dict]) -> None:
    users, orders = load_eval_ids(eval_cases)
    if not users or not orders:
        raise TraceLeakError("eval id sets are empty; refusing to train")
    for case in cases:
        case_id = case.get("case_id")
        if case.get("split") != "train":
            raise TraceLeakError(f"{case_id}: RL training refused split {case.get('split')!r}")
        if case.get("user_id") in users:
            raise TraceLeakError(f"{case_id}: user_id is in the eval set")
        overlap = _order_ids_in_case(case) & orders
        if overlap:
            raise TraceLeakError(f"{case_id}: order_id overlaps eval {sorted(overlap)}")


def evaluate_policy(cases: list[dict], policy_factory, *, max_steps: int = 12) -> list[Trajectory]:
    gym = AfterSalesGymEnv(cases, max_steps=max_steps)
    return [rollout_episode(gym, index, policy_factory()) for index in range(len(cases))]


def summarize(trajectories: list[Trajectory], *, category: str | None = None) -> dict:
    chosen = trajectories
    if category is not None:
        chosen = [item for item in trajectories if item.category == category]
    rows = [item.score for item in chosen]
    metrics = aggregate_metrics(rows)
    metrics["mean_reward"] = (
        sum(item.reward for item in chosen) / len(chosen) if chosen else 0.0
    )
    metrics["category"] = category or "all"
    return metrics


def harness_check(
    train_cases: list[dict],
    eval_cases: list[dict],
    *,
    limit: int | None = None,
    max_steps: int = 12,
) -> dict:
    """Pair the rule baseline with always-refund on train cases.

    This checks the rollout, the frozen reward, and group advantages.
    It does not update a model and does not write a loss.
    """
    require_train_only(train_cases, eval_cases)
    cases = list(train_cases if limit is None else train_cases[:limit])
    users, orders = load_eval_ids(eval_cases)
    gym = AfterSalesGymEnv(cases, max_steps=max_steps)
    rule_rows: list[Trajectory] = []
    refund_rows: list[Trajectory] = []
    nonzero_groups = 0
    for index in range(len(cases)):
        rule = rollout_episode(gym, index, RuleReplayPolicy())
        refund = rollout_episode(gym, index, AlwaysRefundPolicy())
        assign_group_advantages([rule, refund])
        if rule.advantage != 0.0 or refund.advantage != 0.0:
            nonzero_groups += 1
        for trajectory in (rule, refund):
            assert_no_eval_ids(
                trajectory.messages,
                users,
                orders,
                label=f"harness {trajectory.case_id}",
            )
            if _contains_key(trajectory.messages, "hidden_state"):
                raise TraceLeakError(f"{trajectory.case_id}: transcript contains hidden_state")
        rule_rows.append(rule)
        refund_rows.append(refund)
    rule_summary = summarize(rule_rows)
    refund_summary = summarize(refund_rows)
    return {
        "kind": "harness_check",
        "trained": False,
        "n": len(cases),
        "nonzero_advantage_groups": nonzero_groups,
        "rule": _public_summary(rule_summary),
        "always_refund": _public_summary(refund_summary),
        "note": (
            "Group advantage is reward minus the two-policy mean on each train case. "
            "No parameter update ran."
        ),
    }


def _public_summary(metrics: dict) -> dict:
    return {
        "n": metrics["n"],
        "successes": metrics["successes"],
        "policy_violations": metrics["policy_violations"],
        "unnecessary_escalations": metrics["unnecessary_escalations"],
        "success_rate": metrics["success_rate"],
        "policy_violation_rate": metrics["policy_violation_rate"],
        "unnecessary_escalation_rate": metrics["unnecessary_escalation_rate"],
        "avg_turns": metrics["avg_turns"],
        "avg_tool_calls": metrics["avg_tool_calls"],
        "mean_reward": metrics["mean_reward"],
    }


def dumps_summary(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def _contains_key(value, key: str) -> bool:
    if isinstance(value, dict):
        if key in value:
            return True
        return any(_contains_key(item, key) for item in value.values())
    if isinstance(value, list):
        return any(_contains_key(item, key) for item in value)
    return False
