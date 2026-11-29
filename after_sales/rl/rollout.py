"""Multi-turn rollout against ``AfterSalesGymEnv``.

Each assistant message is one action. Tool observations stay in the
transcript and are marked non-trainable. The terminal reward is
``episode_reward(score_episode(...))`` from the adapter, not a second
scorer. ``hidden_state`` is never copied into the transcript.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from after_sales.actions import ActionParseError
from after_sales.agentgym_env import AfterSalesGymEnv
from after_sales.prompt import frozen_system_prompt
from after_sales.reward import episode_reward
from after_sales.rl.datum import SampledTurn
from after_sales.rl.protocol import to_env_action


@dataclass
class Trajectory:
    case_id: str
    category: str
    split: str
    messages: list[dict]
    score: dict
    reward: float
    advantage: float = 0.0
    valid_format: bool = True
    agent_steps: int = 0
    segments: list[dict] = field(default_factory=list)


def rollout_episode(
    gym: AfterSalesGymEnv,
    index: int,
    policy,
    *,
    system_prompt: str | None = None,
) -> Trajectory:
    case = gym.cases[index]
    observation = gym.reset(index)
    system = frozen_system_prompt() if system_prompt is None else system_prompt
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": observation},
    ]
    policy.begin(case)
    segments: list[dict] = []
    valid_format = True
    info: dict = {}
    for _ in range(gym.max_steps + 1):
        raw = policy.act(messages)
        try:
            env_action = to_env_action(raw)
        except ActionParseError:
            env_action = raw
            valid_format = False
        obs, _reward, done, info = gym.step(env_action)
        segments.append(
            {"role": "assistant", "content": raw, "trainable": True}
        )
        messages.append({"role": "assistant", "content": raw})
        if done:
            break
        segments.append({"role": "tool", "content": obs, "trainable": False})
        messages.append(
            {
                "role": "tool",
                "name": info.get("tool_name") or "tool",
                "content": obs,
            }
        )
    score = dict(info.get("score") or {})
    if not info.get("done") or not score:
        raise RuntimeError(f"{case.get('case_id')}: rollout ended without a score")
    reward = episode_reward(score)
    if abs(float(info.get("reward") or 0.0) - reward) > 1e-9:
        raise RuntimeError(
            f"{case.get('case_id')}: adapter reward {info.get('reward')} != {reward}"
        )
    return Trajectory(
        case_id=str(case.get("case_id")),
        category=str(case.get("category") or ""),
        split=str(case.get("split") or ""),
        messages=messages,
        score=score,
        reward=reward,
        valid_format=valid_format,
        agent_steps=int(info.get("agent_steps") or 0),
        segments=segments,
    )


def rollout_sampled(
    gym: AfterSalesGymEnv,
    index: int,
    complete,
    encode_text,
) -> tuple[Trajectory, list[SampledTurn]]:
    """Sample assistant turns and append tool observations as token suffixes.

    ``complete(prompt_tokens)`` returns ``(text, completion_tokens, logprobs)``.
    ``encode_text(text)`` tokenizes a message without special tokens. The next
    prompt is the tokens already consumed plus the encoded tool observation,
    so the datum prefix invariant holds without re-tokenizing the whole chat.
    Observation tokens are not part of the completion and therefore receive
    advantage 0 inside ``build_loss_arrays``.
    """
    case = gym.cases[index]
    observation = gym.reset(index)
    messages = [
        {"role": "system", "content": frozen_system_prompt()},
        {"role": "user", "content": observation},
    ]
    prompt_tokens = encode_text(messages[0]["content"]) + encode_text(messages[1]["content"])
    turns: list[SampledTurn] = []
    valid_format = True
    info: dict = {}
    for _ in range(gym.max_steps + 1):
        text, completion_tokens, logprobs = complete(prompt_tokens)
        completion_tokens = [int(token) for token in completion_tokens]
        logprobs = [float(value) for value in logprobs]
        if len(completion_tokens) != len(logprobs):
            raise RuntimeError("sampler completion tokens and logprobs differ in length")
        turns.append(
            SampledTurn(list(prompt_tokens), completion_tokens, logprobs)
        )
        try:
            env_action = to_env_action(text)
        except ActionParseError:
            env_action = text
            valid_format = False
        obs, _reward, done, info = gym.step(env_action)
        messages.append({"role": "assistant", "content": text})
        if done:
            break
        tool_message = {
            "role": "tool",
            "name": info.get("tool_name") or "tool",
            "content": obs,
        }
        messages.append(tool_message)
        prompt_tokens = list(prompt_tokens) + completion_tokens + encode_text(obs)
    score = dict(info.get("score") or {})
    if not info.get("done") or not score:
        raise RuntimeError(f"{case.get('case_id')}: sampled rollout ended without a score")
    reward = episode_reward(score)
    trajectory = Trajectory(
        case_id=str(case.get("case_id")),
        category=str(case.get("category") or ""),
        split=str(case.get("split") or ""),
        messages=messages,
        score=score,
        reward=reward,
        valid_format=valid_format,
        agent_steps=int(info.get("agent_steps") or 0),
    )
    return trajectory, turns
