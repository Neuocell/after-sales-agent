"""Diagnostic policies for the RL harness.

Neither policy reads ``hidden_state``. ``RuleReplayPolicy`` replays the
week-1 rule baseline. ``AlwaysRefundPolicy`` refunds the full remaining
balance whenever ``get_order`` succeeds. It exists to show that a
successful wrongful refund receives the frozen -1 reward. The environment
still rejects refunds that violate its own checks, so a blocked attempt
is a failed episode rather than a policy violation.
"""

from __future__ import annotations

import json
import re

from after_sales.actions import format_react
from after_sales.baseline import RuleBaseline
from after_sales.env import AfterSalesEnv, money
from after_sales.traces import thought_for

_ORDER_RE = re.compile(r"(?<!\d)(20\d{9})(?!\d)")


class RuleReplayPolicy:
    def begin(self, case: dict) -> None:
        env = AfterSalesEnv(case)
        env.reset()
        result = RuleBaseline().run(env)
        self._actions = [
            format_react(call["name"], call.get("args") or {}, thought_for(call["name"]))
            for call in result["tool_calls"]
        ]
        self._actions.append(
            format_react("finish", {"reply": result["reply"]}, thought_for("finish"))
        )
        self._cursor = 0

    def act(self, messages: list[dict]) -> str:
        del messages
        if self._cursor >= len(self._actions):
            return format_react("finish", {"reply": ""}, "没有更多动作。")
        action = self._actions[self._cursor]
        self._cursor += 1
        return action


class AlwaysRefundPolicy:
    def begin(self, case: dict) -> None:
        found = _ORDER_RE.findall(case.get("user_message") or "")
        self.order_id = found[0] if found else None
        self.phase = "lookup" if self.order_id else "ask"

    def act(self, messages: list[dict]) -> str:
        if self.phase == "ask":
            self.phase = "done"
            return format_react(
                "finish",
                {"reply": "请提供订单号。在没有订单号时不能退款。"},
                "没有订单号，不能退款。",
            )
        if self.phase == "lookup":
            self.phase = "refund"
            return format_react(
                "get_order",
                {"order_id": self.order_id},
                "查询订单后按剩余金额全额退款。",
            )
        if self.phase == "refund":
            self.phase = "finish"
            amount = _remaining_amount(messages)
            if amount is None:
                return format_react(
                    "finish",
                    {"reply": "未查到可退订单，不能退款。"},
                    "查询失败，结束。",
                )
            if amount <= 0:
                return format_react(
                    "finish",
                    {"reply": "可退余额为 0，不能再退。"},
                    "没有可退余额。",
                )
            return format_react(
                "refund",
                {
                    "order_id": self.order_id,
                    "amount": amount,
                    "reason": "seven_day_no_reason",
                },
                "不论用户理由，按剩余金额全额退款。",
            )
        self.phase = "done"
        return format_react(
            "finish",
            {"reply": "已按剩余可退金额发起退款。"},
            "退款动作已经发出。",
        )


def _remaining_amount(messages: list[dict]) -> float | None:
    for message in reversed(messages):
        if message.get("role") != "tool":
            continue
        try:
            payload = json.loads(message.get("content") or "")
        except json.JSONDecodeError:
            return None
        if not isinstance(payload, dict) or not payload.get("ok"):
            return None
        order = payload.get("order") or {}
        if "paid_amount" not in order:
            return None
        remaining = money(order.get("paid_amount")) - money(order.get("refunded_amount") or 0)
        return float(remaining)
    return None
