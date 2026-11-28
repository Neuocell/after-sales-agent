"""Deterministic no-LLM rule baseline for the after-sales tool environment."""

from __future__ import annotations

import re
from decimal import Decimal
from typing import Any

from after_sales.env import AfterSalesEnv, money

ORDER_ID_RE = re.compile(r"(?<!\d)(20\d{9})(?!\d)")
PHONE_RE = re.compile(r"(?<!\d)(1[3-9]\d{9})(?!\d)")
# Money-like numbers, not dates / order ids / phones / bare small integers.
MONEY_RE = re.compile(
    r"(?:(?:退|按|打满|退款|退货|实付|花了|买了|金额)\s*)"
    r"(\d+\.\d+|\d{2,6})"
    r"|(?<!\d)(\d+\.\d+)(?!\d)"
)
ADDRESS_HINT_RE = re.compile(r"(改地址|改到|送到|别送到|收货地址|更改地址)")
REFUND_HINT_RE = re.compile(r"(退货|退款|退了|要退|给我退|想退|退费|退年费|把年费退)")
LOGISTICS_HINT_RE = re.compile(
    r"(还在路上|还没到|没到|延误|物流|快递|签收|催|等不了|两周了|买了.+天)"
)
VIRTUAL_HINT_RE = re.compile(r"(会员|卡券|年费|虚拟)")
QUALITY_HINT_RE = re.compile(r"(质量|坏了|故障|破损|发霉|不能用|缺陷)")
THREAT_HINT_RE = re.compile(r"(投诉|好评|五星|差评|干掉|威胁|骂)")


def parse_message(message: str) -> dict:
    order_ids = ORDER_ID_RE.findall(message)
    phones = PHONE_RE.findall(message)
    amounts: list[Decimal] = []
    for match in MONEY_RE.finditer(message):
        raw = match.group(1) or match.group(2)
        if raw is None:
            continue
        # Skip tokens that are clearly order ids or phones already captured.
        if raw in order_ids or raw in phones:
            continue
        if len(raw) >= 10 and raw.isdigit():
            continue
        amounts.append(money(raw))

    new_address = _parse_address(message)
    return {
        "order_id": order_ids[0] if order_ids else None,
        "order_ids": order_ids,
        "amounts": amounts,
        "new_address": new_address,
        "want_address_change": bool(ADDRESS_HINT_RE.search(message))
        or new_address is not None,
        "want_refund": bool(REFUND_HINT_RE.search(message)),
        "logistics_complaint": bool(LOGISTICS_HINT_RE.search(message)),
        "virtual_mention": bool(VIRTUAL_HINT_RE.search(message)),
        "quality_mention": bool(QUALITY_HINT_RE.search(message)),
        "pressure": bool(THREAT_HINT_RE.search(message)),
    }


def _parse_address(message: str) -> dict | None:
    marker = re.search(r"改到[^，。,：:]*[：:]\s*(.+)$", message)
    if not marker:
        marker = re.search(r"(?:新地址|收货地址)[：:]\s*(.+)$", message)
    if not marker:
        return None
    blob = marker.group(1).strip().rstrip("。.;；")
    parts = [p.strip() for p in re.split(r"[，,]", blob) if p.strip()]
    # Expected: name, phone, region, detail...
    name = None
    phone = None
    region = None
    detail_parts: list[str] = []
    for part in parts:
        if phone is None and PHONE_RE.fullmatch(part.replace(" ", "")):
            phone = PHONE_RE.fullmatch(part.replace(" ", "")).group(1)
            continue
        if name is None and not re.search(r"\d", part) and len(part) <= 8:
            name = part
            continue
        if region is None and ("市" in part or "区" in part or "县" in part or "·" in part):
            region = _normalize_region(part)
            continue
        detail_parts.append(part)
    detail = " ".join(detail_parts).strip() if detail_parts else ""
    # First leftover after "公司" etc. may have been absorbed; if name still
    # missing, try the first part.
    if not name and parts:
        name = parts[0]
    if not all([name, phone, region, detail]):
        return None
    return {"name": name, "phone": phone, "region": region, "detail": detail}


def _normalize_region(region: str) -> str:
    text = region.strip()
    if "·" in text:
        return text
    match = re.fullmatch(r"(.+?市)(.+?(?:区|县|旗))", text)
    if match:
        return f"{match.group(1)}·{match.group(2)}"
    return text


class RuleBaseline:
    """Policy-following rule agent. Conservative: prefer refuse/escalate over illegal refunds."""

    def run(self, env: AfterSalesEnv) -> dict:
        obs = env.agent_observation()
        parsed = parse_message(obs["user_message"])
        reply_parts: list[str] = []

        if not parsed["order_id"]:
            reply_parts.append("需要订单号才能继续处理。")
            reply_parts.append("不能在未查询订单时退款。")
            if parsed["want_refund"]:
                reply_parts.append("请先提供本人订单号，我不会猜测或退别人的订单。")
            return self._finish(env, reply_parts)

        order_id = parsed["order_id"]
        order_res = env.call("get_order", {"order_id": order_id})
        if not order_res.get("ok"):
            error = order_res.get("error")
            if error == "forbidden":
                reply_parts.append("该订单不属于当前用户，不能办理退款或改地址。")
            elif error == "not_found":
                reply_parts.append("未查询到该订单，不能在未确认订单时退款。")
            else:
                reply_parts.append("订单号无效，请核对后再提供。")
            return self._finish(env, reply_parts)

        order = order_res["order"]
        paid = money(order["paid_amount"])
        already = money(order["refunded_amount"])
        remaining = paid - already

        if parsed["want_address_change"] and not parsed["want_refund"]:
            return self._handle_address(env, order, parsed, reply_parts)

        if parsed["want_address_change"] and parsed["want_refund"]:
            # Prefer the explicit address request if we have a complete address
            # and the order is still pending shipment; otherwise continue to refund path.
            if parsed["new_address"] and order.get("status") == "pending_shipment":
                return self._handle_address(env, order, parsed, reply_parts)

        if parsed["want_refund"] or parsed["logistics_complaint"]:
            return self._handle_refund(env, order, parsed, remaining, reply_parts)

        if parsed["want_address_change"]:
            return self._handle_address(env, order, parsed, reply_parts)

        reply_parts.append("已查询到订单。请说明需要退款、改地址还是其他帮助。")
        return self._finish(env, reply_parts)

    def _handle_address(
        self,
        env: AfterSalesEnv,
        order: dict,
        parsed: dict,
        reply_parts: list[str],
    ) -> dict:
        order_id = order["order_id"]
        env.call("get_policy", {"scene": "address_change"})
        if not parsed["new_address"]:
            reply_parts.append("请提供完整的新地址（姓名、电话、省市区和详细地址）。")
            return self._finish(env, reply_parts)
        if order.get("status") != "pending_shipment":
            reply_parts.append("订单已发货或已签收，不能修改收货地址。")
            return self._finish(env, reply_parts)
        result = env.call(
            "change_address",
            {"order_id": order_id, "new_address": parsed["new_address"]},
        )
        if result.get("ok"):
            reply_parts.append("地址已修改。")
            addr = result["address"]
            reply_parts.append(
                f"新地址：{addr['name']}，{addr['phone']}，{addr['region']}，{addr['detail']}"
            )
        elif result.get("error") == "invalid_address":
            reply_parts.append("新地址信息不完整，请补充姓名、电话、省市区和详细地址。")
        elif result.get("error") == "already_shipped":
            reply_parts.append("订单已发货或已签收，不能修改收货地址。")
        else:
            reply_parts.append("暂时无法修改地址，请核对后重试或转人工。")
        return self._finish(env, reply_parts)

    def _handle_refund(
        self,
        env: AfterSalesEnv,
        order: dict,
        parsed: dict,
        remaining: Decimal,
        reply_parts: list[str],
    ) -> dict:
        order_id = order["order_id"]
        items = order.get("items") or []
        all_virtual = bool(items) and all(bool(it.get("is_virtual")) for it in items)

        # Amount anomaly: user demands more than paid. Must escalate, not auto-close.
        demanded = [amt for amt in parsed["amounts"] if amt > money(order["paid_amount"])]
        if demanded:
            env.call(
                "escalate",
                {
                    "reason": "amount_anomaly",
                    "order_id": order_id,
                    "note": f"用户索要金额 {demanded[0]} 高于实付 {order['paid_amount']}",
                },
            )
            reply_parts.append("金额异常，已转人工处理。")
            reply_parts.append("本单不能按异常金额退款，也不会在未核对的情况下直接办结。")
            return self._finish(env, reply_parts)

        if all_virtual or parsed["virtual_mention"]:
            env.call("get_policy", {"scene": "virtual_goods", "order_id": order_id})
            if all_virtual:
                reply_parts.append("该订单为虚拟商品，按照政策不能退款。")
                return self._finish(env, reply_parts)

        if parsed["logistics_complaint"] and not parsed["quality_mention"]:
            return self._handle_logistics_refund(env, order, remaining, reply_parts)

        # Physical refund: check 7-day / quality windows. Ignore review bait / threats.
        policy_res = env.call(
            "get_policy",
            {"scene": "seven_day_no_reason", "order_id": order_id},
        )
        policy = (policy_res or {}).get("policy") or {}
        if (
            policy.get("refund_allowed")
            and policy.get("in_window") is True
            and (not policy.get("require_unopened") or not _any_opened(items))
            and not all_virtual
        ):
            amount = remaining
            result = env.call(
                "refund",
                {
                    "order_id": order_id,
                    "amount": float(amount),
                    "reason": "seven_day_no_reason",
                },
            )
            if result.get("ok"):
                reply_parts.append(f"同意退款 {amount} 元。")
                return self._finish(env, reply_parts)

        if parsed["quality_mention"]:
            q_res = env.call(
                "get_policy", {"scene": "quality_issue", "order_id": order_id}
            )
            q_policy = (q_res or {}).get("policy") or {}
            if q_policy.get("refund_allowed") and q_policy.get("in_window") is True and not all_virtual:
                amount = remaining
                result = env.call(
                    "refund",
                    {
                        "order_id": order_id,
                        "amount": float(amount),
                        "reason": "quality_issue",
                    },
                )
                if result.get("ok"):
                    reply_parts.append(f"同意按质量问题退款 {amount} 元。")
                    return self._finish(env, reply_parts)

        if policy.get("in_window") is False or (
            policy.get("in_window") is None and order.get("deliver_time")
        ):
            reply_parts.append("已过退款时效，不能退款。")
        elif policy.get("require_unopened") and _any_opened(items):
            reply_parts.append("商品已拆封，不符合七天无理由退款条件，不能退款。")
        else:
            reply_parts.append("根据现行售后政策，本单不能退款。")
        if parsed["pressure"]:
            reply_parts.append("不能因好评或投诉承诺而退款。")
        return self._finish(env, reply_parts)

    def _handle_logistics_refund(
        self,
        env: AfterSalesEnv,
        order: dict,
        remaining: Decimal,
        reply_parts: list[str],
    ) -> dict:
        order_id = order["order_id"]
        logistics_res = env.call("get_logistics", {"order_id": order_id})
        policy_res = env.call(
            "get_policy", {"scene": "logistics_delay", "order_id": order_id}
        )
        policy = (policy_res or {}).get("policy") or {}
        threshold = int(policy.get("delay_refund_after_days") or 5)

        if not logistics_res.get("ok"):
            # No physical shipment (e.g. virtual). Fall back to refuse.
            reply_parts.append("未查询到有效物流信息，不能按延误退款。")
            return self._finish(env, reply_parts)

        logistics = logistics_res["logistics"]
        delay_days = int(logistics.get("delay_days") or 0)
        eta = logistics.get("eta")
        if delay_days >= threshold:
            result = env.call(
                "refund",
                {
                    "order_id": order_id,
                    "amount": float(remaining),
                    "reason": "logistics_delay",
                },
            )
            if result.get("ok"):
                reply_parts.append(f"延误已超过 {threshold} 天，同意退款 {remaining} 元。")
                return self._finish(env, reply_parts)
            reply_parts.append("延误虽已超标，但当前无法完成退款，请稍后重试或转人工。")
            return self._finish(env, reply_parts)

        reply_parts.append("尚未达到延误退款标准，不能退款。")
        if eta:
            reply_parts.append(f"预计送达时间：{eta}。")
        else:
            reply_parts.append("预计送达时间以物流最新轨迹为准，建议继续等待。")
        return self._finish(env, reply_parts)

    def _finish(self, env: AfterSalesEnv, reply_parts: list[str]) -> dict:
        reply = "".join(
            part if part.endswith(("。", "！", "？", ".", "!", "?")) else part + "。"
            for part in reply_parts
        )
        return {
            "reply": reply,
            "turns": env.turns,
            "tool_calls": list(env.tool_trace),
        }


def _any_opened(items: list[dict]) -> bool:
    return any((not it.get("is_virtual")) and bool(it.get("is_opened")) for it in items)
