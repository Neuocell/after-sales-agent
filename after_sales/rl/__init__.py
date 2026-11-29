"""Week-3 tool-use RL harness.

The training vehicle is the same shape as Datawhale agentic-rl-lab
(protocol, rollout, outcome reward, group-relative advantage, masked
tool tokens). The environment is the existing AgentGym adapter. PyTRIO
performs the parameter update only when that package and a training
service are available. This package does not vendor the lab.
"""

from after_sales.rl.advantage import assign_group_advantages
from after_sales.rl.policies import AlwaysRefundPolicy, RuleReplayPolicy
from after_sales.rl.rollout import Trajectory, rollout_episode

__all__ = [
    "AlwaysRefundPolicy",
    "RuleReplayPolicy",
    "Trajectory",
    "assign_group_advantages",
    "rollout_episode",
]
