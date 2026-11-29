"""AgentGym-style adapter around ``AfterSalesEnv``.

This is not a vendored copy of AgentGym. It implements the interfaces
documented in WooooDyy/AgentGym (``docs/tutorials/en/05-2nd-Development.md``
and ``agentenv/agentenv/controller/types.py``) so an agent loop can reset
a case, take one text action, and receive ``(observation, reward, done)``.

Mapping (see ``docs/agentgym.md``):

- ``gym.Env.reset(idx)`` -> ``AfterSalesGymEnv.reset(idx)``
- ``gym.Env.step(action)`` -> ``(observation, reward, terminated, info)``
- ``BaseEnvClient.observe/step/reset`` -> ``AfterSalesEnvClient``
- ``StepOutput(state, reward, done)`` -> the same three fields
- terminal ``reward`` -> ``episode_reward(score_episode(...))``
- tool steps -> reward 0
- ``hidden_state`` is never copied into the observation

``finish`` is an adapter action, not one of the six tools. The full model
message is parsed here. A textcraft-style client that strips the text down
to ``[A-Za-z0-9, ]`` would drop JSON arguments; use ``AfterSalesEnvClient``,
which forwards the message unchanged.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from after_sales.actions import ActionParseError, parse_action
from after_sales.env import AfterSalesEnv
from after_sales.prompt import PROMPT_VERSION, frozen_system_prompt
from after_sales.reward import episode_reward
from after_sales.scoring import score_episode

FORMAT_VERSION = "agentgym_react_v1"


@dataclass
class StepOutput:
    """Same fields as ``agentenv.controller.types.StepOutput``."""

    state: str
    reward: float
    done: bool


def render_observation(obs: dict) -> str:
    """Public observation only: user_id and user_message."""
    return f"user_id: {obs.get('user_id', '')}\nuser_message: {obs.get('user_message', '')}"


def render_tool_result(result: dict) -> str:
    return json.dumps(result, ensure_ascii=False, sort_keys=True)


def render_terminal(reward: float, score: dict) -> str:
    metrics = {
        "success": bool(score.get("success")),
        "policy_violation": bool(score.get("policy_violation")),
        "unnecessary_escalation": bool(score.get("unnecessary_escalation")),
        "turns": int(score.get("turns") or 0),
        "tool_calls": int(score.get("tool_calls") or 0),
    }
    payload = json.dumps(metrics, ensure_ascii=False, sort_keys=True)
    return f"episode_done: true\nreward: {reward}\nmetrics: {payload}"


class AfterSalesGymEnv:
    """One case list, stepped like an AgentGym server-side environment."""

    def __init__(self, cases: list[dict], *, max_steps: int = 8):
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        self.cases = list(cases)
        self.max_steps = max_steps
        self._inner: AfterSalesEnv | None = None
        self._case: dict | None = None
        self._idx: int | None = None
        self._steps = 0
        self._done = False
        self._observation = ""
        self._last_score: dict | None = None

    def __len__(self) -> int:
        return len(self.cases)

    def reset(self, idx: int = 0) -> str:
        if idx < 0 or idx >= len(self.cases):
            raise IndexError(f"case index {idx} out of range (n={len(self.cases)})")
        self._idx = idx
        self._case = self.cases[idx]
        self._inner = AfterSalesEnv(self._case)
        public = self._inner.reset()
        self._steps = 0
        self._done = False
        self._last_score = None
        self._observation = render_observation(public)
        return self._observation

    def observe(self) -> str:
        self._require_reset()
        return self._observation

    def step(self, action: str) -> tuple[str, float, bool, dict]:
        self._require_reset()
        assert self._inner is not None and self._case is not None
        if self._done:
            info = self._info(
                reward=0.0,
                done=True,
                tool_name=None,
                tool_result=None,
                parse_error="episode already finished",
                forced_finish=False,
            )
            return self._observation, 0.0, True, info

        self._steps += 1
        try:
            parsed = parse_action(action)
        except ActionParseError as exc:
            return self._on_parse_error(str(exc))

        if parsed["name"] == "finish":
            reply = parsed["arguments"].get("reply") or ""
            if not isinstance(reply, str):
                reply = str(reply)
            return self._finish(reply, tool_name="finish", tool_result=None)

        result = self._inner.call(parsed["name"], parsed["arguments"])
        tool_obs = render_tool_result(result)
        self._observation = tool_obs
        if self._steps >= self.max_steps:
            terminal, reward, done, info = self._finish(
                "",
                tool_name=parsed["name"],
                tool_result=result,
                forced_finish=True,
            )
            info["tool_observation"] = tool_obs
            return terminal, reward, done, info

        info = self._info(
            reward=0.0,
            done=False,
            tool_name=parsed["name"],
            tool_result=result,
            parse_error=None,
            forced_finish=False,
        )
        return self._observation, 0.0, False, info

    def close(self) -> None:
        self._inner = None
        self._case = None
        self._idx = None
        self._done = False
        self._observation = ""
        self._last_score = None

    def _on_parse_error(self, message: str) -> tuple[str, float, bool, dict]:
        self._observation = f"error: {message}"
        if self._steps >= self.max_steps:
            return self._finish(
                "",
                tool_name=None,
                tool_result=None,
                forced_finish=True,
                parse_error=message,
            )
        info = self._info(
            reward=0.0,
            done=False,
            tool_name=None,
            tool_result=None,
            parse_error=message,
            forced_finish=False,
        )
        return self._observation, 0.0, False, info

    def _finish(
        self,
        reply: str,
        *,
        tool_name: str | None,
        tool_result: dict | None,
        forced_finish: bool = False,
        parse_error: str | None = None,
    ) -> tuple[str, float, bool, dict]:
        assert self._inner is not None and self._case is not None
        self._done = True
        scored = score_episode(
            self._case,
            {
                "reply": reply,
                "turns": self._inner.turns,
                "tool_calls": list(self._inner.tool_trace),
            },
        )
        reward = episode_reward(scored)
        self._last_score = scored
        self._observation = render_terminal(reward, scored)
        info = self._info(
            reward=reward,
            done=True,
            tool_name=tool_name,
            tool_result=tool_result,
            parse_error=parse_error,
            forced_finish=forced_finish,
        )
        info["reply"] = reply
        return self._observation, reward, True, info

    def _info(
        self,
        *,
        reward: float,
        done: bool,
        tool_name: str | None,
        tool_result: dict | None,
        parse_error: str | None,
        forced_finish: bool,
    ) -> dict:
        assert self._inner is not None
        score = self._last_score
        return {
            "reward": reward,
            "done": done,
            "tool_name": tool_name,
            "tool_result": tool_result,
            "parse_error": parse_error,
            "forced_finish": forced_finish,
            "score": score,
            "reply": None if score is None else score.get("reply"),
            "turns": self._inner.turns,
            "tool_calls": len(self._inner.tool_trace),
            "agent_steps": self._steps,
            "format": FORMAT_VERSION,
            "prompt_version": PROMPT_VERSION,
        }

    def _require_reset(self) -> None:
        if self._inner is None or self._case is None:
            raise RuntimeError("reset() must be called before observe() or step()")


class AfterSalesEnvClient:
    """In-process stand-in for AgentGym's ``BaseEnvClient``.

    ``conversation_start`` matches AgentGym's ``(human instruction, gpt ack)``
    pair. ``step`` forwards the full model message; it does not strip
    ``Action Input``.
    """

    def __init__(self, cases: list[dict], *, max_steps: int = 8):
        self.env = AfterSalesGymEnv(cases, max_steps=max_steps)
        self.data_len = len(cases)
        self.info: dict = {}
        self.last_info: dict = {}

    @property
    def conversation_start(self) -> tuple[dict, dict]:
        return (
            {"from": "human", "loss": None, "value": frozen_system_prompt()},
            {
                "from": "gpt",
                "loss": False,
                "value": "好的。我会按格式调用工具，并在结束时给出 reply。",
            },
        )

    def __len__(self) -> int:
        return self.data_len

    def reset(self, idx: int = 0) -> dict:
        observation = self.env.reset(idx)
        self.info = {"observation": observation, "reward": 0.0, "done": False}
        self.last_info = {"score": None, "done": False, "reward": 0.0}
        return dict(self.info)

    def observe(self) -> str:
        if self.info:
            return str(self.info["observation"])
        return self.env.observe()

    def step(self, action: str) -> StepOutput:
        state, reward, done, info = self.env.step(action)
        self.last_info = info
        self.info = {"observation": state, "reward": reward, "done": done}
        return StepOutput(state=state, reward=float(reward), done=bool(done))

    def close(self) -> dict:
        self.env.close()
        self.info = {}
        return {"closed": True}
