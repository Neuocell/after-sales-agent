"""Tool protocol for the after-sales RL loop.

Agentic-rl-lab experiments declare native tools and parse one
``<tool_call>`` JSON object per assistant turn (see ALFWorld and ReTool).
This module does the same for the six frozen tools, plus the adapter-only
``finish`` action. Parsed calls are rendered as the ReAct text that
``AfterSalesGymEnv.step`` already accepts, so the RL loop does not add a
second environment.
"""

from __future__ import annotations

import json
import re

from after_sales.actions import ActionParseError, format_react, parse_action
from after_sales.paths import TOOLS_SCHEMA_PATH
from after_sales.prompt import redact_identifiers

_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*(\{.*?\})\s*</tool_call>",
    re.DOTALL | re.IGNORECASE,
)

FINISH_TOOL = {
    "type": "function",
    "function": {
        "name": "finish",
        "description": "End the episode and send the user reply. Not an environment tool.",
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "required": ["reply"],
            "properties": {
                "reply": {
                    "type": "string",
                    "description": "Chinese reply shown to the user.",
                }
            },
        },
    },
}


def tool_specs() -> list[dict]:
    """OpenAI-style tool list. Schema examples that look like real ids are redacted."""
    schema = json.loads(TOOLS_SCHEMA_PATH.read_text(encoding="utf-8"))
    specs = []
    for tool in schema.get("tools") or []:
        specs.append(
            {
                "type": "function",
                "function": {
                    "name": tool.get("name"),
                    "description": redact_identifiers(str(tool.get("description") or "")),
                    "parameters": _redact_tree(tool.get("input_schema") or {"type": "object"}),
                },
            }
        )
    specs.append(FINISH_TOOL)
    return specs


def _redact_tree(value):
    if isinstance(value, str):
        return redact_identifiers(value)
    if isinstance(value, list):
        return [_redact_tree(item) for item in value]
    if isinstance(value, dict):
        return {key: _redact_tree(item) for key, item in value.items()}
    return value


def to_env_action(text: str) -> str:
    """Convert one model message into text ``AfterSalesGymEnv.step`` can parse.

    Accepts a single ``<tool_call>{...}</tool_call>`` JSON object, a raw
    JSON action, or the week-2 ReAct block. Raises ActionParseError when
    the message is not exactly one action.
    """
    raw = (text or "").strip()
    calls = list(_TOOL_CALL_RE.finditer(raw))
    if len(calls) > 1:
        raise ActionParseError("only one tool_call is allowed per response")
    if len(calls) == 1:
        payload = _load_call(calls[0].group(1))
        name = str(payload.get("name") or "")
        arguments = payload.get("arguments", payload.get("args", {}))
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        if not isinstance(arguments, dict):
            raise ActionParseError("tool_call arguments must be an object")
        if not name:
            raise ActionParseError("tool_call is missing name")
        thought = raw[: calls[0].start()].strip() or "调用一个工具。"
        return format_react(name, arguments, thought)
    parsed = parse_action(raw)
    if raw.startswith("{") or raw.startswith("```") or raw.lower().startswith("final answer"):
        return format_react(parsed["name"], parsed["arguments"], "调用一个工具。")
    return raw


def _load_call(body: str) -> dict:
    try:
        payload = json.loads(body)
    except json.JSONDecodeError as exc:
        raise ActionParseError(f"tool_call JSON is not valid: {exc.msg}") from exc
    if not isinstance(payload, dict):
        raise ActionParseError("tool_call must be a JSON object")
    return payload
