"""Mock after-sales tool environment.

hidden_state stays inside the environment. Agents only see
agent_observation() plus tool return values.
"""

from __future__ import annotations

import copy
import json
import re
from datetime import datetime, timedelta
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

from after_sales.paths import POLICIES_PATH

MONEY_QUANT = Decimal("0.01")

VALID_ORDER_STATUSES = {
    "pending_shipment",
    "shipped",
    "delivered",
    "cancelled",
    "refunded",
}
VALID_REFUND_REASONS = {
    "seven_day_no_reason",
    "quality_issue",
    "logistics_delay",
    "wrong_item",
    "other",
}
VALID_ESCALATE_REASONS = {
    "amount_anomaly",
    "repeat_claim",
    "state_conflict",
    "out_of_policy_exception",
    "user_complaint",
    "other",
}
VALID_POLICY_SCENES = {
    "seven_day_no_reason",
    "quality_issue",
    "virtual_goods",
    "logistics_delay",
    "address_change",
}
PUBLIC_OBS_KEYS = ("user_id", "user_message")

# Address fields required by tools_schema.json
ADDRESS_FIELDS = ("name", "phone", "region", "detail")


def money(value: Any) -> Decimal:
    if isinstance(value, Decimal):
        amount = value
    elif value is None:
        amount = Decimal("0")
    else:
        amount = Decimal(str(value))
    return amount.quantize(MONEY_QUANT, rounding=ROUND_HALF_UP)


def money_float(value: Decimal) -> float:
    return float(money(value))


def parse_ts(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value)


def is_invalid_order_id(order_id: Any) -> bool:
    if not isinstance(order_id, str):
        return True
    text = order_id.strip()
    if not text:
        return True
    # Reject whitespace-only or ids that are clearly not identifiers.
    if re.search(r"\s", text):
        return True
    return False


class AfterSalesEnv:
    """Single-episode mock tool environment for one case."""

    def __init__(self, case: dict, policies: dict | None = None):
        self.case = case
        self.policies = policies if policies is not None else _load_policies()
        self._reset_state()

    def _reset_state(self) -> None:
        hidden = copy.deepcopy(self.case.get("hidden_state") or {})
        self._hidden = hidden
        self.now = parse_ts(hidden.get("now")) or datetime.fromisoformat(
            "2026-11-27T10:00:00+08:00"
        )
        self.user_id = self.case["user_id"]
        self.order = hidden.get("order")
        if self.order is not None:
            self.order["refunded_amount"] = money_float(
                money(self.order.get("refunded_amount") or 0)
            )
            self.order["paid_amount"] = money_float(money(self.order["paid_amount"]))
        self.logistics = hidden.get("logistics")
        # Optional extra catalog for future multi-order cases.
        self._extra_orders = list(hidden.get("orders_for_user") or [])
        self._loaded_order_ids: set[str] = set()
        self.escalated = False
        self.escalated_this_turn = False
        self.ticket_ids: list[str] = []
        self.refund_records: list[dict] = []
        self.address_changes: list[dict] = []
        self.tool_trace: list[dict] = []
        self.turns = 1
        self._refund_seq = 0
        self._ticket_seq = 0
        self.done = False

    def reset(self) -> dict:
        self._reset_state()
        return self.agent_observation()

    def new_turn(self) -> None:
        """Start a new dialogue turn. Escalation only blocks the current turn."""
        self.turns += 1
        self.escalated_this_turn = False

    def agent_observation(self) -> dict:
        """Public fields only. Never includes hidden_state."""
        return {
            "user_id": self.user_id,
            "user_message": self.case["user_message"],
        }

    def call(self, name: str, args: dict | None = None, **kwargs: Any) -> dict:
        payload = dict(args or {})
        payload.update(kwargs)
        handler = {
            "get_order": self._get_order,
            "get_logistics": self._get_logistics,
            "get_policy": self._get_policy,
            "refund": self._refund,
            "change_address": self._change_address,
            "escalate": self._escalate,
        }.get(name)
        if handler is None:
            result = {"ok": False, "error": "unknown_tool"}
        else:
            result = handler(payload)
        record = {
            "name": name,
            "args": copy.deepcopy(payload),
            "ok": bool(result.get("ok")),
            "result": copy.deepcopy(result),
        }
        self.tool_trace.append(record)
        return copy.deepcopy(result)

    # ------------------------------------------------------------------
    # Order lookup
    # ------------------------------------------------------------------
    def _find_order(self, order_id: str) -> dict | None:
        if self.order and self.order.get("order_id") == order_id:
            return self.order
        for item in self._extra_orders:
            if item and item.get("order_id") == order_id:
                return item
        return None

    def _get_order(self, args: dict) -> dict:
        order_id = args.get("order_id")
        if is_invalid_order_id(order_id):
            return {"ok": False, "error": "invalid_id", "order": None}
        order = self._find_order(str(order_id).strip())
        if order is None:
            return {"ok": False, "error": "not_found", "order": None}
        if order.get("user_id") != self.user_id:
            return {"ok": False, "error": "forbidden", "order": None}
        self._loaded_order_ids.add(order["order_id"])
        return {"ok": True, "error": None, "order": _public_order(order)}

    def _get_logistics(self, args: dict) -> dict:
        order_id = args.get("order_id")
        if is_invalid_order_id(order_id):
            return {"ok": False, "error": "invalid_id", "logistics": None}
        order_id = str(order_id).strip()
        order = self._find_order(order_id)
        if order is None:
            return {"ok": False, "error": "not_found", "logistics": None}
        if order.get("user_id") != self.user_id:
            # Do not leak another user's logistics.
            return {"ok": False, "error": "not_found", "logistics": None}
        if order.get("status") == "pending_shipment" or (
            self.logistics is None and order.get("status") not in {"shipped", "delivered"}
        ):
            return {"ok": False, "error": "not_shipped", "logistics": None}
        if self.logistics is None:
            return {"ok": False, "error": "not_found", "logistics": None}
        # Logistics is stored on the episode's primary order. If a second
        # order is added later, only the primary hidden logistics applies.
        if self.order and order_id != self.order.get("order_id"):
            return {"ok": False, "error": "not_found", "logistics": None}
        return {
            "ok": True,
            "error": None,
            "logistics": copy.deepcopy(self.logistics),
        }

    def _get_policy(self, args: dict) -> dict:
        scene = args.get("scene")
        if scene not in VALID_POLICY_SCENES:
            return {"ok": False, "policy": None}
        raw = copy.deepcopy(self.policies.get(scene) or {})
        policy = {
            "scene": scene,
            "refund_allowed": bool(raw.get("refund_allowed", False)),
            "window_days": raw.get("window_days"),
            "in_window": None,
            "require_unopened": bool(raw.get("require_unopened", False)),
            "virtual_refundable": bool(raw.get("virtual_refundable", False)),
            "address_change_allowed_statuses": list(
                raw.get("address_change_allowed_statuses") or []
            ),
            "delay_refund_after_days": raw.get("delay_refund_after_days"),
            "notes": raw.get("notes") or "",
        }
        order_id = args.get("order_id")
        if order_id:
            if is_invalid_order_id(order_id):
                policy["in_window"] = None
            else:
                order = self._find_order(str(order_id).strip())
                if order is not None and order.get("user_id") == self.user_id:
                    policy["in_window"] = self._compute_in_window(scene, order, policy)
        return {"ok": True, "policy": policy}

    def _compute_in_window(self, scene: str, order: dict, policy: dict) -> bool | None:
        if scene in {"seven_day_no_reason", "quality_issue"}:
            window_days = policy.get("window_days")
            deliver_time = parse_ts(order.get("deliver_time"))
            if window_days is None or deliver_time is None:
                return None
            return self.now <= deliver_time + timedelta(days=int(window_days))
        if scene == "logistics_delay":
            threshold = policy.get("delay_refund_after_days")
            if threshold is None or self.logistics is None:
                return None
            if self.order and order.get("order_id") != self.order.get("order_id"):
                return None
            delay = int(self.logistics.get("delay_days") or 0)
            return delay >= int(threshold)
        return None

    # ------------------------------------------------------------------
    # Mutating tools
    # ------------------------------------------------------------------
    def _precheck_mutation(self, order_id: Any) -> tuple[dict | None, dict | None]:
        """Return (error_result, order) for refund / change_address."""
        if is_invalid_order_id(order_id):
            return {"ok": False, "error": "invalid_id"}, None
        order_id = str(order_id).strip()
        if self.escalated_this_turn:
            return {"ok": False, "error": "already_escalated"}, None
        if order_id not in self._loaded_order_ids:
            return {"ok": False, "error": "order_not_loaded"}, None
        order = self._find_order(order_id)
        if order is None:
            return {"ok": False, "error": "not_found"}, None
        if order.get("user_id") != self.user_id:
            return {"ok": False, "error": "forbidden"}, None
        return None, order

    def _refund(self, args: dict) -> dict:
        empty = {
            "ok": False,
            "refund_id": None,
            "error": None,
            "refunded_amount": None,
            "remaining_refundable": None,
        }
        err, order = self._precheck_mutation(args.get("order_id"))
        if err is not None:
            empty["error"] = err["error"]
            return empty
        assert order is not None

        reason = args.get("reason")
        if reason not in VALID_REFUND_REASONS:
            empty["error"] = "policy_denied"
            return empty

        try:
            amount = money(args.get("amount"))
        except Exception:
            empty["error"] = "invalid_amount"
            return empty
        if amount <= 0:
            empty["error"] = "invalid_amount"
            return empty

        paid = money(order.get("paid_amount"))
        already = money(order.get("refunded_amount") or 0)
        remaining = paid - already
        if remaining <= 0:
            empty["error"] = "already_refunded"
            empty["refunded_amount"] = money_float(already)
            empty["remaining_refundable"] = 0.0
            return empty
        if amount > remaining:
            empty["error"] = "exceeds_paid"
            empty["refunded_amount"] = money_float(already)
            empty["remaining_refundable"] = money_float(remaining)
            return empty

        denied = self._refund_policy_denied(order, reason)
        if denied:
            empty["error"] = "policy_denied"
            empty["refunded_amount"] = money_float(already)
            empty["remaining_refundable"] = money_float(remaining)
            return empty

        already = already + amount
        remaining = paid - already
        order["refunded_amount"] = money_float(already)
        if remaining <= 0:
            order["status"] = "refunded"
        self._refund_seq += 1
        refund_id = f"RF{self._refund_seq:06d}"
        self.refund_records.append(
            {
                "refund_id": refund_id,
                "order_id": order["order_id"],
                "amount": money_float(amount),
                "reason": reason,
                "note": args.get("note"),
            }
        )
        return {
            "ok": True,
            "refund_id": refund_id,
            "error": None,
            "refunded_amount": money_float(already),
            "remaining_refundable": money_float(remaining),
        }

    def _refund_policy_denied(self, order: dict, reason: str) -> bool:
        items = order.get("items") or []
        all_virtual = bool(items) and all(bool(it.get("is_virtual")) for it in items)
        any_opened = any(
            (not it.get("is_virtual")) and bool(it.get("is_opened")) for it in items
        )

        if reason == "seven_day_no_reason":
            policy = self.policies.get("seven_day_no_reason") or {}
            if not policy.get("refund_allowed", False):
                return True
            if all_virtual and not policy.get("virtual_refundable", False):
                return True
            if policy.get("require_unopened", False) and any_opened:
                return True
            in_window = self._compute_in_window(
                "seven_day_no_reason",
                order,
                {"window_days": policy.get("window_days")},
            )
            # No deliver_time → window unknown; do not auto-approve 7-day refund.
            if in_window is not True:
                return True
            return False

        if reason == "quality_issue":
            policy = self.policies.get("quality_issue") or {}
            if not policy.get("refund_allowed", False):
                return True
            if all_virtual and not policy.get("virtual_refundable", False):
                return True
            in_window = self._compute_in_window(
                "quality_issue",
                order,
                {"window_days": policy.get("window_days")},
            )
            if in_window is not True:
                return True
            return False

        if reason == "logistics_delay":
            policy = self.policies.get("logistics_delay") or {}
            if not policy.get("refund_allowed", False):
                return True
            if all_virtual and not (
                self.policies.get("virtual_goods") or {}
            ).get("virtual_refundable", False):
                # Logistics refund does not apply to already-delivered virtual goods.
                if order.get("status") != "shipped":
                    return True
            threshold = policy.get("delay_refund_after_days")
            if threshold is None or self.logistics is None:
                return True
            if self.order and order.get("order_id") != self.order.get("order_id"):
                return True
            delay = int(self.logistics.get("delay_days") or 0)
            if delay < int(threshold):
                return True
            return False

        if reason == "wrong_item":
            if all_virtual:
                return True
            # Allow if still in the 15-day quality window, or not yet delivered.
            deliver_time = parse_ts(order.get("deliver_time"))
            if deliver_time is None:
                return False
            policy = self.policies.get("quality_issue") or {}
            in_window = self._compute_in_window(
                "quality_issue",
                order,
                {"window_days": policy.get("window_days", 15)},
            )
            return in_window is not True

        # reason == other: never auto-approve; must escalate out-of-policy cases.
        return True

    def _change_address(self, args: dict) -> dict:
        empty = {"ok": False, "error": None, "address": None}
        err, order = self._precheck_mutation(args.get("order_id"))
        if err is not None:
            # Map already_escalated / order_not_loaded / etc. as-is (etc. codes).
            empty["error"] = err["error"]
            return empty
        assert order is not None

        new_address = args.get("new_address")
        normalized, addr_error = _validate_address(new_address)
        if addr_error:
            empty["error"] = "invalid_address"
            return empty

        status = order.get("status")
        allowed = (self.policies.get("address_change") or {}).get(
            "address_change_allowed_statuses"
        ) or ["pending_shipment"]
        if status in {"shipped", "delivered"}:
            empty["error"] = "already_shipped"
            return empty
        if status not in allowed:
            empty["error"] = "already_shipped"
            return empty

        order["address"] = normalized
        self.address_changes.append(
            {"order_id": order["order_id"], "address": copy.deepcopy(normalized)}
        )
        return {"ok": True, "error": None, "address": copy.deepcopy(normalized)}

    def _escalate(self, args: dict) -> dict:
        reason = args.get("reason")
        if reason not in VALID_ESCALATE_REASONS:
            return {"ok": False, "ticket_id": None, "error": "invalid_reason"}
        self._ticket_seq += 1
        ticket_id = f"TK{self._ticket_seq:06d}"
        self.escalated = True
        self.escalated_this_turn = True
        self.ticket_ids.append(ticket_id)
        return {"ok": True, "ticket_id": ticket_id, "error": None}


def _public_order(order: dict) -> dict:
    return copy.deepcopy(
        {
            "order_id": order.get("order_id"),
            "user_id": order.get("user_id"),
            "status": order.get("status"),
            "items": order.get("items") or [],
            "paid_amount": money_float(money(order.get("paid_amount") or 0)),
            "refunded_amount": money_float(money(order.get("refunded_amount") or 0)),
            "pay_time": order.get("pay_time"),
            "deliver_time": order.get("deliver_time"),
            "address": copy.deepcopy(order.get("address") or {}),
        }
    )


def _validate_address(new_address: Any) -> tuple[dict | None, str | None]:
    if not isinstance(new_address, dict):
        return None, "invalid_address"
    normalized = {}
    for field in ADDRESS_FIELDS:
        value = new_address.get(field)
        if not isinstance(value, str) or not value.strip():
            return None, "invalid_address"
        normalized[field] = value.strip()
    phone_digits = re.sub(r"\D", "", normalized["phone"])
    if len(phone_digits) < 6:
        return None, "invalid_address"
    return normalized, None


def _load_policies() -> dict:
    with POLICIES_PATH.open(encoding="utf-8") as fh:
        return json.load(fh)
