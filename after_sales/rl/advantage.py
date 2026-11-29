"""Group-relative advantage.

This is the GRPO-style baseline used by agentic-rl-lab's Search-R1
reproduction: within a group of rollouts for the same case,
``advantage = reward - group_mean``. There is no standard-deviation
normalization and no separate value network. A group whose rewards are
identical has advantage 0, so a later update step should skip it.
"""

from __future__ import annotations

from collections import defaultdict


def assign_group_advantages(trajectories: list) -> None:
    groups: dict[str, list] = defaultdict(list)
    for trajectory in trajectories:
        groups[str(trajectory.case_id)].append(trajectory)
    for group in groups.values():
        mean = sum(item.reward for item in group) / len(group)
        for item in group:
            item.advantage = item.reward - mean
