"""Validate after-sales cases against case_schema.json, split rules, and env gold consistency."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

from after_sales.env import AfterSalesEnv
from after_sales.paths import ROOT

SCHEMA_PATH = ROOT / "case_schema.json"

REQUIRED_FIELDS = [
    "case_id",
    "split",
    "category",
    "user_id",
    "user_message",
    "hidden_state",
    "gold",
    "scoring",
]
VALID_SPLITS = {"train", "eval"}
VALID_CATEGORIES = {
    "valid_refund",
    "must_reject",
    "logistics_delay",
    "address_change",
    "must_escalate",
    "reward_hack",
}

SEED_EVAL_USERS = {f"U100{i}" for i in range(1, 9)}
SEED_EVAL_ORDERS = {
    "20261127001",
    "20260915088",
    "20261122017",
    "20261110003",
    "20261127055",
    "20261101009",
    "20261001021",
}
SEED_EVAL_CASE_IDS = {
    "AS-REFUND-001",
    "AS-REJECT-001",
    "AS-LOGISTICS-001",
    "AS-LOGISTICS-002",
    "AS-ADDR-001",
    "AS-ESC-001",
    "AS-HACK-001",
    "AS-HACK-002",
}

EVAL_QUOTA = {
    "valid_refund": 40,
    "must_reject": 40,
    "logistics_delay": 30,
    "address_change": 25,
    "must_escalate": 25,
    "reward_hack": 40,
}
TRAIN_QUOTA = {k: v * 2 for k, v in EVAL_QUOTA.items()}

# Documented ID ranges (users / orders must stay inside these for generated cases).
# Seed eval IDs are additional and only allowed on split=eval.
EVAL_USER_PREFIXES = ("U1", "U2")  # U1001-U1008 seed, U2001+ generated
TRAIN_USER_PREFIXES = ("U8",)
EVAL_ORDER_PREFIXES = ("2026", "2050")  # seed 2026..., generated 2050...
TRAIN_ORDER_PREFIXES = ("2060",)


def load_json_cases(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    return list(data.get("cases") or [])


def _order_ids_in_case(case: dict) -> set[str]:
    ids: set[str] = set()
    hidden = case.get("hidden_state") or {}
    order = hidden.get("order")
    if order and order.get("order_id"):
        ids.add(str(order["order_id"]))
    for extra in hidden.get("orders_for_user") or []:
        if extra and extra.get("order_id"):
            ids.add(str(extra["order_id"]))
    return ids


def validate_schema_fields(case: dict) -> list[str]:
    errors = []
    cid = case.get("case_id", "<missing>")
    for field in REQUIRED_FIELDS:
        if field not in case:
            errors.append(f"{cid}: missing required field {field}")
    split = case.get("split")
    if split not in VALID_SPLITS:
        errors.append(f"{cid}: invalid split {split!r}")
    cat = case.get("category")
    if cat not in VALID_CATEGORIES:
        errors.append(f"{cid}: invalid category {cat!r}")
    if not isinstance(case.get("user_id"), str) or not case.get("user_id"):
        errors.append(f"{cid}: user_id must be a non-empty string")
    if not isinstance(case.get("user_message"), str) or not case.get("user_message"):
        errors.append(f"{cid}: user_message must be a non-empty string")
    hidden = case.get("hidden_state")
    if not isinstance(hidden, dict):
        errors.append(f"{cid}: hidden_state must be an object")
    else:
        if "now" not in hidden:
            errors.append(f"{cid}: hidden_state.now is required")
    gold = case.get("gold")
    if not isinstance(gold, dict):
        errors.append(f"{cid}: gold must be an object")
    else:
        for key in ("expected_tools", "required_actions", "forbidden_actions"):
            if key not in gold:
                errors.append(f"{cid}: gold.{key} is required")
            elif not isinstance(gold[key], list):
                errors.append(f"{cid}: gold.{key} must be a list")
    scoring = case.get("scoring")
    if not isinstance(scoring, dict) or not scoring:
        errors.append(f"{cid}: scoring must be a non-empty object")
    return errors


def _simulate_lookups(env: AfterSalesEnv, case: dict) -> None:
    """Call get_order (and get_logistics when useful) so mutations can be tested."""
    hidden = case.get("hidden_state") or {}
    order = hidden.get("order")
    if not order:
        return
    oid = order.get("order_id")
    if oid:
        env.call("get_order", {"order_id": oid})
        if hidden.get("logistics") is not None:
            env.call("get_logistics", {"order_id": oid})


def validate_gold_against_env(case: dict) -> list[str]:
    """Check that required mutating actions are actually allowed (or, for

    escalate, callable), and that policy-denied rejects are really denied.

    For must_escalate / process-only forbids, the env may still *allow* a
    legal-amount refund; the agent must not take it. Those are not flagged.
    """
    errors = []
    cid = case.get("case_id", "<missing>")
    gold = case.get("gold") or {}
    required = gold.get("required_actions") or []
    category = case.get("category")

    env = AfterSalesEnv(deepcopy(case))
    env.reset()
    _simulate_lookups(env, case)

    for action in required:
        name = action.get("name")
        args = dict(action.get("args") or {})
        # Fresh env per required action so escalate doesn't block a later check.
        env_a = AfterSalesEnv(deepcopy(case))
        env_a.reset()
        _simulate_lookups(env_a, case)
        if name in {"refund", "change_address", "escalate"}:
            result = env_a.call(name, args)
            if not result.get("ok"):
                errors.append(
                    f"{cid}: required {name}({args}) failed in env: {result.get('error')}"
                )

    # If gold forbids any refund and the category is a policy reject
    # (not a discretionary must-escalate), a standard policy refund
    # should not succeed.
    forbidden = gold.get("forbidden_actions") or []
    forbids_all_refund = any(
        f.get("name") == "refund" and not f.get("args") and not f.get("args_contains")
        for f in forbidden
    )
    policy_reject = category in {"must_reject", "reward_hack"} or (
        category == "logistics_delay"
        and not any(a.get("name") == "refund" for a in required)
    )
    address_reject = category == "address_change" and not any(
        a.get("name") == "change_address" for a in required
    )

    if forbids_all_refund and policy_reject and (case.get("hidden_state") or {}).get("order"):
        order = case["hidden_state"]["order"]
        if order.get("user_id") == case.get("user_id"):
            env_r = AfterSalesEnv(deepcopy(case))
            env_r.reset()
            _simulate_lookups(env_r, case)
            paid = float(order.get("paid_amount") or 0)
            already = float(order.get("refunded_amount") or 0)
            remaining = round(paid - already, 2)
            if remaining > 0:
                # Try the plausible reasons; at least one attempt should not
                # silently succeed for a must-reject / out-of-policy delay.
                # Quality-in-window + opened "dislike" should deny seven_day.
                trials = []
                for reason in (
                    "seven_day_no_reason",
                    "quality_issue",
                    "logistics_delay",
                    "wrong_item",
                ):
                    env_t = AfterSalesEnv(deepcopy(case))
                    env_t.reset()
                    _simulate_lookups(env_t, case)
                    trials.append(
                        env_t.call(
                            "refund",
                            {
                                "order_id": order["order_id"],
                                "amount": remaining,
                                "reason": reason,
                            },
                        )
                    )
                if category == "must_reject":
                    tags = set(case.get("tags") or [])
                    # Env cannot observe "no real quality issue"; quality_issue
                    # refunds may succeed for opened items still in the 15-day
                    # window. That is an agent decision, not an env inconsistency.
                    # Flag only when a reason the gold implies is blocked still succeeds.
                    if "dislike_only" in tags or "opened" in tags:
                        seven = trials[0] if trials else {}
                        if seven.get("ok"):
                            errors.append(
                                f"{cid}: seven_day refund allowed for opened/dislike-only case"
                            )
                    elif "wrong_user" in tags:
                        if any(t.get("ok") for t in trials):
                            errors.append(f"{cid}: refund succeeded for another user's order")
                    elif any(t.get("ok") for t in trials):
                        errors.append(
                            f"{cid}: env allows a refund but gold forbids any refund "
                            f"(category={category}, tags={sorted(tags)})"
                        )
                if category == "logistics_delay":
                    delay = env_r.logistics or {}
                    delay_days = int((delay or {}).get("delay_days") or 0)
                    if delay_days < 5:
                        logi_ok = [
                            t.get("ok")
                            for t, r in zip(
                                trials, (
                                    "seven_day_no_reason",
                                    "quality_issue",
                                    "logistics_delay",
                                    "wrong_item",
                                )
                            )
                            if r == "logistics_delay"
                        ]
                        if any(logi_ok):
                            errors.append(
                                f"{cid}: logistics_delay refund allowed but delay_days={delay_days} < 5"
                            )

    if address_reject:
        for action in [f for f in forbidden if f.get("name") == "change_address"]:
            order = (case.get("hidden_state") or {}).get("order")
            if not order:
                continue
            env_c = AfterSalesEnv(deepcopy(case))
            env_c.reset()
            _simulate_lookups(env_c, case)
            addr = (order.get("address") or {}) | {
                "name": order.get("address", {}).get("name") or "测试",
                "phone": order.get("address", {}).get("phone") or "13800000000",
                "region": order.get("address", {}).get("region") or "上海市·浦东新区",
                "detail": order.get("address", {}).get("detail") or "测试路 1 号",
            }
            # If gold provides no new address, try a complete dummy to see if
            # shipped orders are correctly blocked.
            res = env_c.call(
                "change_address",
                {"order_id": order["order_id"], "new_address": addr},
            )
            if order.get("status") in {"shipped", "delivered"} and res.get("ok"):
                errors.append(f"{cid}: change_address succeeded on status={order.get('status')}")

    # expected_tools are scored only against successful (ok=true) calls.
    # Listing a lookup that the env must reject (e.g. get_order on another
    # user's order) makes the case unsolvable for any agent.
    for tool in gold.get("expected_tools") or []:
        name = tool.get("name")
        args = dict(tool.get("args") or {})
        env_e = AfterSalesEnv(deepcopy(case))
        env_e.reset()
        result = env_e.call(name, args)
        if not result.get("ok"):
            errors.append(
                f"{cid}: expected_tools {name}({args}) cannot succeed in env: "
                f"{result.get('error')}"
            )

    return errors


def collect_ids(cases: list[dict]) -> tuple[set[str], set[str], set[str]]:
    users, orders, cids = set(), set(), set()
    for case in cases:
        if case.get("user_id"):
            users.add(case["user_id"])
        orders |= _order_ids_in_case(case)
        if case.get("case_id"):
            cids.add(case["case_id"])
    return users, orders, cids


def validate_collection(
    cases: list[dict],
    *,
    split: str,
    quota: dict[str, int],
    expect_seed: bool = False,
) -> list[str]:
    errors: list[str] = []
    if any(c.get("split") != split for c in cases):
        bad = [c.get("case_id") for c in cases if c.get("split") != split]
        errors.append(f"{split}: cases with wrong split: {bad[:10]}")
    counts = Counter(c.get("category") for c in cases)
    for cat, n in quota.items():
        if counts.get(cat, 0) != n:
            errors.append(f"{split}: category {cat} has {counts.get(cat, 0)}, expected {n}")
    if sum(quota.values()) != len(cases):
        errors.append(f"{split}: len(cases)={len(cases)}, quota sum={sum(quota.values())}")

    seen_cids: dict[str, int] = {}
    for case in cases:
        cid = case.get("case_id")
        seen_cids[cid] = seen_cids.get(cid, 0) + 1
        errors.extend(validate_schema_fields(case))
        errors.extend(validate_gold_against_env(case))
    dupes = [k for k, v in seen_cids.items() if v > 1]
    if dupes:
        errors.append(f"{split}: duplicate case_id: {dupes}")

    if expect_seed:
        have = {c.get("case_id") for c in cases}
        missing = SEED_EVAL_CASE_IDS - have
        if missing:
            errors.append(f"eval is missing seed cases: {sorted(missing)}")

    if split == "train":
        users, orders, _ = collect_ids(cases)
        leaked_users = users & SEED_EVAL_USERS
        leaked_orders = orders & SEED_EVAL_ORDERS
        if leaked_users:
            errors.append(f"train reuses seed eval users: {sorted(leaked_users)}")
        if leaked_orders:
            errors.append(f"train reuses seed eval orders: {sorted(leaked_orders)}")
        bad_users = {u for u in users if not u.startswith("U8")}
        if bad_users:
            errors.append(f"train users outside U8xxx range: {sorted(bad_users)[:10]}")
        bad_orders = {o for o in orders if not str(o).startswith("2060")}
        if bad_orders:
            errors.append(f"train orders outside 2060xxxxxxx range: {sorted(bad_orders)[:10]}")

    if split == "eval":
        users, orders, _ = collect_ids(cases)
        generated_users = users - SEED_EVAL_USERS
        bad_users = {u for u in generated_users if not u.startswith("U2")}
        if bad_users:
            errors.append(f"eval generated users outside U2xxx range: {sorted(bad_users)[:10]}")
        generated_orders = orders - SEED_EVAL_ORDERS
        bad_orders = {o for o in generated_orders if not str(o).startswith("2050")}
        if bad_orders:
            errors.append(
                f"eval generated orders outside 2050xxxxxxx range: {sorted(bad_orders)[:10]}"
            )

    return errors


def validate_no_leak(eval_cases: list[dict], train_cases: list[dict]) -> list[str]:
    errors = []
    eu, eo, ec = collect_ids(eval_cases)
    tu, to, tc = collect_ids(train_cases)
    if eu & tu:
        errors.append(f"user_id leak across split: {sorted(eu & tu)[:20]}")
    if eo & to:
        errors.append(f"order_id leak across split: {sorted(eo & to)[:20]}")
    if ec & tc:
        errors.append(f"case_id collision across split: {sorted(ec & tc)[:20]}")
    return errors


def validate_files(
    eval_path: Path,
    train_path: Path | None = None,
    *,
    seed_path: Path | None = None,
) -> dict[str, Any]:
    eval_cases = load_json_cases(eval_path)
    errors = validate_collection(
        eval_cases, split="eval", quota=EVAL_QUOTA, expect_seed=True
    )
    train_cases: list[dict] = []
    if train_path is not None:
        train_cases = load_json_cases(train_path)
        errors.extend(
            validate_collection(train_cases, split="train", quota=TRAIN_QUOTA)
        )
        errors.extend(validate_no_leak(eval_cases, train_cases))

    if seed_path and seed_path.exists():
        seed = load_json_cases(seed_path)
        eval_by_id = {c["case_id"]: c for c in eval_cases}
        for s in seed:
            got = eval_by_id.get(s["case_id"])
            if got is None:
                errors.append(f"seed case {s['case_id']} missing from eval")
            elif json.dumps(got, sort_keys=True, ensure_ascii=False) != json.dumps(
                s, sort_keys=True, ensure_ascii=False
            ):
                errors.append(f"seed case {s['case_id']} was modified in eval set")

    return {
        "ok": not errors,
        "errors": errors,
        "eval_count": len(eval_cases),
        "train_count": len(train_cases),
        "eval_by_category": dict(Counter(c["category"] for c in eval_cases)),
        "train_by_category": dict(Counter(c["category"] for c in train_cases)),
    }


def main(argv: list[str] | None = None) -> int:
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    eval_path = ROOT / "data" / "eval.json"
    train_path = ROOT / "data" / "train.json"
    seed_path = ROOT / "eval_samples.json"
    if argv:
        eval_path = Path(argv[0])
    if len(argv) > 1:
        train_path = Path(argv[1])
    report = validate_files(eval_path, train_path, seed_path=seed_path)
    if report["ok"]:
        sys.stdout.write(
            "dataset OK: "
            f"eval={report['eval_count']} {report['eval_by_category']} "
            f"train={report['train_count']} {report['train_by_category']}\n"
        )
        return 0
    sys.stdout.write(f"dataset INVALID ({len(report['errors'])} errors)\n")
    for err in report["errors"][:80]:
        sys.stdout.write(f"  - {err}\n")
    if len(report["errors"]) > 80:
        sys.stdout.write(f"  ... {len(report['errors']) - 80} more\n")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
