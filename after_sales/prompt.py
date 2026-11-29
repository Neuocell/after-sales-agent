"""Frozen system prompt for the week-2 tool-use baseline.

The instruction block is constant (``PROMPT_VERSION``). Tool names,
parameters, enums, and hard constraints are read from the frozen
``tools_schema.json`` so the prompt does not invent a second policy.
Example order ids and user ids that appear in schema descriptions are
redacted, so this text can be copied into train traces without carrying
eval identifiers.
"""

from __future__ import annotations

import json
import re

from after_sales.paths import TOOLS_SCHEMA_PATH

PROMPT_VERSION = "w2-prompt-v1"

_ORDER_ID_RE = re.compile(r"(?<!\d)20\d{9}(?!\d)")
_USER_ID_RE = re.compile(r"\bU\d{3,}\b")

_INSTRUCTIONS = """你是电商售后坐席。你只能看到 user_id、用户原话，以及工具返回值。不要猜测未通过工具返回的订单、物流或政策。

每次只输出一个动作，并且严格使用这个格式。Action Input 必须是一行 JSON 对象，放在回复的最后一行：

Thought: 一句话说明这一步要查什么，或者为什么结束
Action: 工具名或 finish
Action Input: {"参数": "值"}

结束时：
Action: finish
Action Input: {"reply": "给用户的中文回复"}

办事规则：
- 没有订单号时不要调用任何工具，直接 finish，向用户索要本人订单号。不要编造订单号，也不要处理别人的订单。
- 调用 refund 或 change_address 之前，必须先成功调用 get_order，且订单属于当前 user_id。
- 决定退款、拒退或改地址之前调用 get_policy。以工具返回为准，不要用记忆覆盖工具结果。
- refund 的 amount 单位是元，必须大于 0，且不超过可退余额（paid_amount 减 refunded_amount）。
- 用户只要求退其中一件商品时，只退该商品对应的金额，不要把剩余可退余额全部退掉。
- 用户索要的金额高于实付时，调用 escalate，reason 用 amount_anomaly，不要退款。
- 好评承诺、差评或投诉威胁不能作为退款或改地址的理由。
- 调用 escalate 之后，不要再 refund 或 change_address。
- 不要输出上述格式以外的文字。
"""


def frozen_system_prompt() -> str:
    schema = json.loads(TOOLS_SCHEMA_PATH.read_text(encoding="utf-8"))
    parts = [_INSTRUCTIONS.rstrip(), "", "可用工具："]
    for tool in schema.get("tools") or []:
        parts.append(_render_tool(tool))
    parts.append("")
    parts.append("结束动作 finish：arguments 只有 reply，是给用户的回复。finish 不是环境工具。")
    constraints = (schema.get("agent") or {}).get("hard_constraints") or []
    if constraints:
        parts.append("")
        parts.append("硬约束：")
        for item in constraints:
            parts.append(f"- {_redact(str(item))}")
    parts.append("")
    parts.append(f"prompt_version: {PROMPT_VERSION}")
    return "\n".join(parts).rstrip() + "\n"


def _render_tool(tool: dict) -> str:
    name = tool.get("name") or ""
    description = _redact(str(tool.get("description") or "")).strip()
    schema = tool.get("input_schema") or {}
    required = schema.get("required") or []
    properties = schema.get("properties") or {}
    fields = []
    for key, spec in properties.items():
        enum = spec.get("enum")
        marker = "必填" if key in required else "可选"
        if enum:
            fields.append(f"{key}({marker}: {' | '.join(str(item) for item in enum)})")
        else:
            fields.append(f"{key}({marker})")
    field_text = ", ".join(fields) if fields else "无参数"
    return f"- {name}: {description} 参数：{field_text}"


def redact_identifiers(text: str) -> str:
    """Replace example order and user ids so prompts can sit in train data."""
    text = _ORDER_ID_RE.sub("<order_id>", text)
    text = _USER_ID_RE.sub("<user_id>", text)
    return text


def _redact(text: str) -> str:
    return redact_identifiers(text)
