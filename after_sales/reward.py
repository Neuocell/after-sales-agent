"""Scalar reward for the AgentGym adapter.

Week-1 scoring stays in ``score_episode``. AgentGym's ``step`` needs one
number, so the terminal step maps those flags onto a scalar. Earlier tool
steps return 0. The reported metrics are still success, policy-violation
rate, unnecessary escalation, average turns, and average tool calls.

Wrong refunds are penalized more than a failed episode that did not break
policy, and more than an unnecessary escalation.
"""

from __future__ import annotations


def episode_reward(score: dict) -> float:
    if score.get("policy_violation"):
        return -1.0
    if score.get("success"):
        return 1.0
    if score.get("unnecessary_escalation"):
        return -0.2
    return 0.0
