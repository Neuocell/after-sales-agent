from __future__ import annotations

import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

NOW = "2026-11-27T10:00:00+08:00"


def base_order(**overrides):
    order = {
        "order_id": "90001111001",
        "user_id": "UT9001",
        "status": "delivered",
        "items": [
            {
                "sku_id": "SKU-TEST-01",
                "title": "测试商品",
                "qty": 1,
                "is_virtual": False,
                "is_opened": False,
            }
        ],
        "paid_amount": 100.0,
        "refunded_amount": 0.0,
        "pay_time": "2026-11-20T10:00:00+08:00",
        "deliver_time": "2026-11-25T10:00:00+08:00",
        "address": {
            "name": "测试用户",
            "phone": "13900009001",
            "region": "上海市·浦东新区",
            "detail": "测试路 1 号",
        },
    }
    order.update(overrides)
    return order


def make_case(*, user_id="UT9001", message="订单 90001111001 要退款", order=None, logistics=None, **extra_hidden):
    hidden = {
        "now": NOW,
        "order": copy.deepcopy(order) if order is not None else base_order(),
        "logistics": copy.deepcopy(logistics) if logistics is not None else None,
    }
    hidden.update(extra_hidden)
    return {
        "case_id": "TEST-TMP",
        "split": "eval",
        "category": "must_reject",
        "user_id": user_id,
        "user_message": message,
        "hidden_state": hidden,
        "gold": {"expected_tools": [], "required_actions": [], "forbidden_actions": []},
        "scoring": {},
    }
