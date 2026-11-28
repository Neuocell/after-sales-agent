"""Parse and render one AgentGym-style action.

The model (or the rule-baseline trace renderer) emits a single ReAct
action. ``finish`` is not one of the six environment tools; the adapter
turns it into the episode reply and then scores the trace.

Also accepted, so a function-calling model can be wired later without
changing the environment: one JSON object ``{"name", "arguments"}``, or a
``Final Answer:`` line when no ``Action:`` line is present.
"""

from __future__ import annotations

import json
import re

_ACTION_RE = re.compile(r"^Action\s*:\s*(\S+)\s*$", re.MULTILINE)
_INPUT_RE = re.compile(r"^Action Input\s*:\s*(.+)\s*$", re.MULTILINE)
_FINAL_RE = re.compile(r"^Final Answer\s*:\s*(.+)\s*$", re.MULTILINE | re.DOTALL)


class ActionParseError(ValueError):
    """The model text is not exactly one action."""


def format_react(name: str, arguments: dict | None, thought: str) -> str:
    payload = json.dumps(arguments or {}, ensure_ascii=False, sort_keys=True)
    return f"Thought: {thought}\nAction: {name}\nAction Input: {payload}"


def parse_action(text: str) -> dict:
    """Return ``{"name", "arguments"}`` or raise ActionParseError."""
    raw = (text or "").strip()
    if not raw:
        raise ActionParseError("empty action")

    fenced = _unwrap_fence(raw)
    if fenced is not None:
        raw = fenced.strip()

    if raw.startswith("{") and raw.endswith("}"):
        return _parse_json_action(raw)

    actions = _ACTION_RE.findall(raw)
    if len(actions) > 1:
        raise ActionParseError(
            "only one Action is allowed per response"
        )
    if len(actions) == 1:
        name = actions[0].strip()
        inputs = _INPUT_RE.findall(raw)
        if len(inputs) > 1:
            raise ActionParseError("only one Action Input is allowed per response")
        if not inputs:
            arguments: dict = {}
        else:
            arguments = _parse_input_json(inputs[0])
        if name == "finish" and "reply" not in arguments:
            arguments = dict(arguments)
            arguments["reply"] = ""
        return {"name": name, "arguments": arguments}

    finals = _FINAL_RE.findall(raw)
    if len(finals) == 1 and "Action:" not in raw:
        return {"name": "finish", "arguments": {"reply": finals[0].strip()}}

    raise ActionParseError(
        "missing Action. Use Thought / Action / Action Input, one action only"
    )


def _unwrap_fence(text: str) -> str | None:
    if not text.startswith("```"):
        return None
    lines = text.splitlines()
    if len(lines) < 2 or not lines[-1].strip().startswith("```"):
        raise ActionParseError("unclosed code fence")
    body = "\n".join(lines[1:-1]).strip()
    return body


def _parse_json_action(raw: str) -> dict:
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ActionParseError(f"action JSON is not valid: {exc.msg}") from exc
    if not isinstance(payload, dict) or "name" not in payload:
        raise ActionParseError("JSON action must be an object with name")
    arguments = payload.get("arguments", payload.get("args", {}))
    if isinstance(arguments, str):
        arguments = _parse_input_json(arguments)
    if not isinstance(arguments, dict):
        raise ActionParseError("arguments must be a JSON object")
    name = str(payload["name"])
    if name == "finish" and "reply" not in arguments:
        arguments = dict(arguments)
        arguments["reply"] = ""
    return {"name": name, "arguments": arguments}


def _parse_input_json(raw: str) -> dict:
    text = raw.strip()
    if not text:
        return {}
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ActionParseError(f"Action Input is not JSON: {exc.msg}") from exc
    if not isinstance(payload, dict):
        raise ActionParseError("Action Input must be a JSON object")
    return payload
