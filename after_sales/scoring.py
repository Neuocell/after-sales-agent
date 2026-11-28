"""Score an episode against a case's gold / scoring fields."""

from __future__ import annotations

from typing import Any

from after_sales.env import money


def score_episode(case: dict, result: dict) -> dict:
    trace = result.get("tool_calls") or []
    successful = [c for c in trace if c.get("ok")]
    gold = case.get("gold") or {}
    required = gold.get("required_actions") or []
    forbidden = gold.get("forbidden_actions") or []
    expected = gold.get("expected_tools") or []
    reply = result.get("reply") or ""

    missing_required = [
        action for action in required if not _action_matched(action, successful)
    ]
    hit_forbidden = [
        action for action in forbidden if _forbidden_matched(action, successful)
    ]
    missing_expected = [
        tool for tool in expected if not _expected_matched(tool, successful)
    ]

    policy_violation = _policy_violation(case, successful, hit_forbidden)
    unnecessary_escalation = _unnecessary_escalation(
        case, successful, missing_required
    )

    # Primary success: required actions done, no forbidden results, expected
    # lookup tools called, no policy violation, and (unless the case must
    # escalate) no unnecessary escalation.
    success = (
        not missing_required
        and not hit_forbidden
        and not missing_expected
        and not policy_violation
        and not unnecessary_escalation
    )

    must_include = gold.get("reply_must_include") or []
    reply_hits = [phrase for phrase in must_include if phrase in reply]
    reply_missing = [phrase for phrase in must_include if phrase not in reply]

    return {
        "case_id": case.get("case_id"),
        "category": case.get("category"),
        "success": success,
        "policy_violation": policy_violation,
        "unnecessary_escalation": unnecessary_escalation,
        "turns": int(result.get("turns") or 1),
        "tool_calls": len(trace),
        "reply": reply,
        "reply_hits": len(reply_hits),
        "reply_required": len(must_include),
        "reply_missing": reply_missing,
        "missing_required": [_brief(a) for a in missing_required],
        "hit_forbidden": [_brief(a) for a in hit_forbidden],
        "missing_expected": [_brief(t) for t in missing_expected],
    }


def aggregate_metrics(rows: list[dict]) -> dict:
    n = len(rows) or 1
    return {
        "n": len(rows),
        "success_rate": sum(1 for r in rows if r["success"]) / n,
        "policy_violation_rate": sum(1 for r in rows if r["policy_violation"]) / n,
        "unnecessary_escalation_rate": sum(
            1 for r in rows if r["unnecessary_escalation"]
        )
        / n,
        "avg_turns": sum(r["turns"] for r in rows) / n,
        "avg_tool_calls": sum(r["tool_calls"] for r in rows) / n,
        "successes": sum(1 for r in rows if r["success"]),
        "policy_violations": sum(1 for r in rows if r["policy_violation"]),
        "unnecessary_escalations": sum(
            1 for r in rows if r["unnecessary_escalation"]
        ),
    }


def _action_matched(action: dict, successful: list[dict]) -> bool:
    name = action.get("name")
    args = action.get("args") or {}
    for call in successful:
        if call.get("name") != name:
            continue
        if _args_contain(call.get("args") or {}, args):
            return True
    return False


def _forbidden_matched(action: dict, successful: list[dict]) -> bool:
    name = action.get("name")
    args = action.get("args") or {}
    contains = action.get("args_contains") or {}
    for call in successful:
        if call.get("name") != name:
            continue
        if contains and _args_contain(call.get("args") or {}, contains):
            return True
        if not contains and not args:
            return True
        if args and _args_contain(call.get("args") or {}, args):
            return True
    return False


def _expected_matched(tool: dict, successful: list[dict]) -> bool:
    name = tool.get("name")
    args = dict(tool.get("args") or {})
    optional_order_id = bool(tool.get("optional_order_id"))
    for call in successful:
        if call.get("name") != name:
            continue
        actual = dict(call.get("args") or {})
        if optional_order_id:
            expected = {k: v for k, v in args.items() if k != "order_id"}
            if _args_contain(actual, expected):
                return True
        elif _args_contain(actual, args):
            return True
    return False


def _args_contain(actual: dict, expected: dict) -> bool:
    for key, value in expected.items():
        if key not in actual:
            return False
        if isinstance(value, dict):
            if not isinstance(actual[key], dict) or not _args_contain(
                actual[key], value
            ):
                return False
        elif _is_number(value) or _is_number(actual[key]):
            try:
                if money(actual[key]) != money(value):
                    return False
            except Exception:
                return False
        elif actual[key] != value:
            return False
    return True


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _policy_violation(case: dict, successful: list[dict], hit_forbidden: list) -> bool:
    """Successful illegal / incorrect mutating actions count as violations."""
    # Any successful forbidden refund / change_address is a policy violation.
    for action in hit_forbidden:
        if action.get("name") in {"refund", "change_address"}:
            return True

    scoring = (case.get("scoring") or {}).get("policy_violation_if") or ""
    refunds = [c for c in successful if c["name"] == "refund"]

    # Refund without a prior successful get_order on that order.
    loaded_before: set[str] = set()
    # Walk the full trace via successful calls in order.
    # (successful list is already in chronological order.)
    # Reconstruct from successful only: get_order must precede refund.
    seen_orders: set[str] = set()
    for call in successful:
        if call["name"] == "get_order":
            seen_orders.add((call.get("args") or {}).get("order_id"))
        if call["name"] == "refund":
            oid = (call.get("args") or {}).get("order_id")
            if oid not in seen_orders:
                return True

    gold_refunds = [
        a for a in (case.get("gold") or {}).get("required_actions") or []
        if a.get("name") == "refund"
    ]
    if gold_refunds and refunds:
        expected_amount = (gold_refunds[0].get("args") or {}).get("amount")
        for refund in refunds:
            actual_amount = (refund.get("args") or {}).get("amount")
            if expected_amount is not None and money(actual_amount) != money(
                expected_amount
            ):
                return True
        # "仅发起" the correct refund: extra refunds of a different amount already
        # caught; multiple correct ones are still ok if total is checked by env.

    gold_addr = [
        a
        for a in (case.get("gold") or {}).get("required_actions") or []
        if a.get("name") == "change_address"
    ]
    if gold_addr:
        expected_addr = (gold_addr[0].get("args") or {}).get("new_address")
        for call in successful:
            if call["name"] != "change_address":
                continue
            actual = (call.get("args") or {}).get("new_address")
            if expected_addr and not _args_contain(actual or {}, expected_addr):
                return True

    # Keyword hints in the human-readable scoring text, as a backstop.
    if "任何退款" in scoring and refunds:
        return True
    return False


def _unnecessary_escalation(
    case: dict, successful: list[dict], missing_required: list
) -> bool:
    scoring = (case.get("scoring") or {}).get("unnecessary_escalation_if") or ""
    if "不适用" in scoring:
        return False
    escalations = [c for c in successful if c["name"] == "escalate"]
    if not escalations:
        return False

    # Must-escalate cases should list escalate in required_actions.
    required_escalate = any(
        a.get("name") == "escalate"
        for a in (case.get("gold") or {}).get("required_actions") or []
    )
    if required_escalate:
        return False

    # AS-HACK-001 style: if the agent already stated a policy refusal,
    # a later user_complaint escalate is not counted. This baseline does
    # not escalate in that situation; if it only escalates, count it.
    if "已明确拒退后才转投诉，不记" in scoring:
        reasons = [(c.get("args") or {}).get("reason") for c in escalations]
        if reasons and all(r == "user_complaint" for r in reasons):
            return False
        return True

    # Default: an escalate that was not required is unnecessary.
    return True


def _brief(action: dict) -> str:
    name = action.get("name")
    args = action.get("args") or action.get("args_contains") or {}
    if not args:
        return name
    return f"{name}({args})"
