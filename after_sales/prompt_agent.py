"""Frozen-prompt tool-use agent.

The loop speaks to ``AfterSalesGymEnv``: each model reply is one action,
tool results come back as the next user message, and the episode ends on
``finish`` or at ``max_steps``. Scoring uses ``score_episode``. No metrics
are invented when a model cannot be called.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from after_sales.agentgym_env import AfterSalesGymEnv
from after_sales.prompt import PROMPT_VERSION, frozen_system_prompt


class PromptBaselineUnavailable(RuntimeError):
    """No hosted model is configured. Do not substitute a score."""


def api_settings_from_env() -> dict | None:
    key = os.environ.get("AFTER_SALES_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not key:
        return None
    model = os.environ.get("AFTER_SALES_MODEL") or ""
    base = (
        os.environ.get("AFTER_SALES_API_BASE")
        or os.environ.get("OPENAI_BASE_URL")
        or "https://api.openai.com/v1"
    )
    return {"api_key": key, "model": model, "base_url": base.rstrip("/")}


def openai_compatible_complete(
    messages: list[dict],
    *,
    base_url: str,
    api_key: str,
    model: str,
    timeout: float = 120.0,
) -> str:
    if not model:
        raise PromptBaselineUnavailable(
            "AFTER_SALES_MODEL is empty. No prompt-baseline metrics were produced."
        )
    url = base_url.rstrip("/") + "/chat/completions"
    payload = json.dumps(
        {"model": model, "temperature": 0, "messages": messages}
    ).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=payload,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"model HTTP {exc.code}: {detail}") from exc
    content = ((body.get("choices") or [{}])[0].get("message") or {}).get("content")
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("model response did not contain message content")
    return content


def run_episode(gym: AfterSalesGymEnv, idx: int, complete, *, prompt: str | None = None) -> dict:
    """Run one case. ``complete(messages) -> str`` is the model call."""
    system = prompt if prompt is not None else frozen_system_prompt()
    observation = gym.reset(idx)
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": observation},
    ]
    info: dict = {}
    # The environment itself stops at max_steps, including a forced finish.
    for _ in range(gym.max_steps + 1):
        action = complete(messages)
        _obs, _reward, done, info = gym.step(action)
        messages.append({"role": "assistant", "content": action})
        if done:
            break
        messages.append({"role": "user", "content": _obs})
    if not info or not info.get("done"):
        raise RuntimeError("episode ended without a terminal environment step")
    score = dict(info.get("score") or {})
    score["prompt_version"] = PROMPT_VERSION
    score["agent_steps"] = info.get("agent_steps")
    return score
