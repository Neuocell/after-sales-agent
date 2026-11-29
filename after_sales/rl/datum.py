"""Build a right-shifted GRPO datum from a multi-turn trajectory.

Mirrors agentic-rl-lab ``experiments/search-r1/train.py`` ``build_datum``:
tool and prompt tokens keep their target ids but receive advantage 0.
Only assistant completion tokens carry the trajectory advantage. The
sequence is then shifted once so input, target, logprobs, and advantages
have the same length. This function does not import PyTRIO.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SampledTurn:
    """One assistant generation, prefixed by the tokens the sampler saw."""

    prompt_tokens: list[int]
    completion_tokens: list[int]
    logprobs: list[float]


def build_loss_arrays(turns: list[SampledTurn], advantage: float) -> dict[str, list]:
    if not turns:
        raise ValueError("cannot build a datum without an assistant turn")
    full_tokens: list[int] = []
    old_logprobs: list[float] = []
    advantages: list[float] = []
    assistant_tokens = 0
    for index, turn in enumerate(turns):
        if len(turn.completion_tokens) != len(turn.logprobs):
            raise ValueError(
                f"turn {index + 1}: completion tokens and logprobs differ in length"
            )
        if index == 0:
            delta = list(turn.prompt_tokens)
        elif turn.prompt_tokens[: len(full_tokens)] == full_tokens:
            delta = list(turn.prompt_tokens[len(full_tokens) :])
        else:
            raise ValueError(
                f"turn {index + 1}: prompt is not a prefix extension of the trajectory"
            )
        full_tokens.extend(delta)
        full_tokens.extend(turn.completion_tokens)
        old_logprobs.extend([0.0] * len(delta))
        old_logprobs.extend(float(value) for value in turn.logprobs)
        advantages.extend([0.0] * len(delta))
        advantages.extend([float(advantage)] * len(turn.completion_tokens))
        assistant_tokens += len(turn.completion_tokens)
    if assistant_tokens == 0:
        raise ValueError("cannot build a datum without assistant tokens")
    if not (len(full_tokens) == len(old_logprobs) == len(advantages)):
        raise ValueError("token, logprob, and advantage lengths differ")
    return {
        "input_tokens": full_tokens[:-1],
        "target_tokens": full_tokens[1:],
        "logprobs": old_logprobs[1:],
        "advantages": advantages[1:],
    }
