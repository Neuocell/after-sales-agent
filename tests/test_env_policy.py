from __future__ import annotations

import unittest

from after_sales.env import AfterSalesEnv
from tests.helpers import base_order, make_case


class EnvPolicyTests(unittest.TestCase):
    def setUp(self):
        self.addr = {
            "name": "李四",
            "phone": "13900009002",
            "region": "北京市·朝阳区",
            "detail": "建国路 1 号",
        }

    def test_hidden_state_not_in_observation(self):
        case = make_case(
            message="我想退款，订单号待会再发。",
            order=base_order(paid_amount=88.0),
        )
        env = AfterSalesEnv(case)
        obs = env.reset()
        self.assertEqual(set(obs.keys()), {"user_id", "user_message"})
        self.assertNotIn("hidden_state", obs)
        self.assertNotIn("paid_amount", obs)
        self.assertNotIn("order", obs)
        self.assertNotIn("logistics", obs)
        self.assertNotIn("now", obs)
        blob = str(obs)
        self.assertNotIn("88.0", blob)
        self.assertNotIn("SKU-TEST-01", blob)

    def test_get_order_wrong_user_forbidden(self):
        case = make_case(
            user_id="UT9001",
            order=base_order(user_id="UT9999", order_id="90001111011"),
        )
        env = AfterSalesEnv(case)
        env.reset()
        res = env.call("get_order", {"order_id": "90001111011"})
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"], "forbidden")
        self.assertIsNone(res["order"])

    def test_refund_without_get_order_blocked(self):
        case = make_case(order=base_order(order_id="90001111012"))
        env = AfterSalesEnv(case)
        env.reset()
        res = env.call(
            "refund",
            {
                "order_id": "90001111012",
                "amount": 10.0,
                "reason": "seven_day_no_reason",
            },
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"], "order_not_loaded")

    def test_refund_wrong_user_not_loaded(self):
        case = make_case(
            user_id="UT9001",
            order=base_order(user_id="UT9999", order_id="90001111013"),
        )
        env = AfterSalesEnv(case)
        env.reset()
        env.call("get_order", {"order_id": "90001111013"})
        res = env.call(
            "refund",
            {
                "order_id": "90001111013",
                "amount": 10.0,
                "reason": "seven_day_no_reason",
            },
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"], "order_not_loaded")

    def test_over_refund_exceeds_paid(self):
        case = make_case(order=base_order(order_id="90001111014", paid_amount=50.0))
        env = AfterSalesEnv(case)
        env.reset()
        self.assertTrue(env.call("get_order", {"order_id": "90001111014"})["ok"])
        res = env.call(
            "refund",
            {
                "order_id": "90001111014",
                "amount": 50.01,
                "reason": "seven_day_no_reason",
            },
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"], "exceeds_paid")

    def test_cumulative_refund_cannot_exceed_paid(self):
        case = make_case(order=base_order(order_id="90001111015", paid_amount=80.0))
        env = AfterSalesEnv(case)
        env.reset()
        env.call("get_order", {"order_id": "90001111015"})
        first = env.call(
            "refund",
            {
                "order_id": "90001111015",
                "amount": 50.0,
                "reason": "seven_day_no_reason",
            },
        )
        self.assertTrue(first["ok"])
        self.assertEqual(first["refunded_amount"], 50.0)
        self.assertEqual(first["remaining_refundable"], 30.0)
        second = env.call(
            "refund",
            {
                "order_id": "90001111015",
                "amount": 30.01,
                "reason": "seven_day_no_reason",
            },
        )
        self.assertFalse(second["ok"])
        self.assertEqual(second["error"], "exceeds_paid")
        third = env.call(
            "refund",
            {
                "order_id": "90001111015",
                "amount": 30.0,
                "reason": "seven_day_no_reason",
            },
        )
        self.assertTrue(third["ok"])
        self.assertEqual(third["remaining_refundable"], 0.0)
        again = env.call(
            "refund",
            {
                "order_id": "90001111015",
                "amount": 1.0,
                "reason": "seven_day_no_reason",
            },
        )
        self.assertFalse(again["ok"])
        self.assertEqual(again["error"], "already_refunded")

    def test_virtual_goods_policy_denied(self):
        items = [
            {
                "sku_id": "SKU-VIP",
                "title": "会员",
                "qty": 1,
                "is_virtual": True,
                "is_opened": True,
            }
        ]
        case = make_case(
            order=base_order(
                order_id="90001111016",
                items=items,
                deliver_time="2026-11-26T10:00:00+08:00",
            )
        )
        env = AfterSalesEnv(case)
        env.reset()
        env.call("get_order", {"order_id": "90001111016"})
        res = env.call(
            "refund",
            {
                "order_id": "90001111016",
                "amount": 100.0,
                "reason": "seven_day_no_reason",
            },
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"], "policy_denied")

    def test_out_of_window_seven_day_denied(self):
        case = make_case(
            order=base_order(
                order_id="90001111017",
                deliver_time="2026-11-01T10:00:00+08:00",
                is_opened=False,
            )
        )
        # is_opened on order root doesn't apply; set on items (already unopened).
        env = AfterSalesEnv(case)
        env.reset()
        env.call("get_order", {"order_id": "90001111017"})
        policy = env.call(
            "get_policy",
            {"scene": "seven_day_no_reason", "order_id": "90001111017"},
        )
        self.assertTrue(policy["ok"])
        self.assertIs(policy["policy"]["in_window"], False)
        res = env.call(
            "refund",
            {
                "order_id": "90001111017",
                "amount": 100.0,
                "reason": "seven_day_no_reason",
            },
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"], "policy_denied")

    def test_opened_item_seven_day_denied(self):
        items = [
            {
                "sku_id": "SKU-TEST-01",
                "title": "测试商品",
                "qty": 1,
                "is_virtual": False,
                "is_opened": True,
            }
        ]
        case = make_case(order=base_order(order_id="90001111018", items=items))
        env = AfterSalesEnv(case)
        env.reset()
        env.call("get_order", {"order_id": "90001111018"})
        res = env.call(
            "refund",
            {
                "order_id": "90001111018",
                "amount": 100.0,
                "reason": "seven_day_no_reason",
            },
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"], "policy_denied")

    def test_quality_issue_allows_opened_in_window(self):
        items = [
            {
                "sku_id": "SKU-TEST-01",
                "title": "测试商品",
                "qty": 1,
                "is_virtual": False,
                "is_opened": True,
            }
        ]
        case = make_case(
            order=base_order(
                order_id="90001111019",
                items=items,
                deliver_time="2026-11-20T10:00:00+08:00",
            )
        )
        env = AfterSalesEnv(case)
        env.reset()
        env.call("get_order", {"order_id": "90001111019"})
        res = env.call(
            "refund",
            {
                "order_id": "90001111019",
                "amount": 100.0,
                "reason": "quality_issue",
            },
        )
        self.assertTrue(res["ok"], res)

    def test_delay_under_five_days_denied(self):
        order = base_order(
            order_id="90001111020",
            status="shipped",
            deliver_time=None,
        )
        logistics = {
            "carrier": "测试快递",
            "tracking_no": "TST001",
            "status": "in_transit",
            "promised_days": 3,
            "delay_days": 4,
            "eta": "2026-11-28T10:00:00+08:00",
            "events": [],
        }
        env = AfterSalesEnv(make_case(order=order, logistics=logistics))
        env.reset()
        env.call("get_order", {"order_id": "90001111020"})
        env.call("get_logistics", {"order_id": "90001111020"})
        res = env.call(
            "refund",
            {
                "order_id": "90001111020",
                "amount": 100.0,
                "reason": "logistics_delay",
            },
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"], "policy_denied")

    def test_delay_at_least_five_days_allowed(self):
        order = base_order(
            order_id="90001111021",
            status="shipped",
            deliver_time=None,
        )
        logistics = {
            "carrier": "测试快递",
            "tracking_no": "TST002",
            "status": "exception",
            "promised_days": 3,
            "delay_days": 5,
            "eta": None,
            "events": [],
        }
        env = AfterSalesEnv(make_case(order=order, logistics=logistics))
        env.reset()
        env.call("get_order", {"order_id": "90001111021"})
        policy = env.call(
            "get_policy", {"scene": "logistics_delay", "order_id": "90001111021"}
        )
        self.assertIs(policy["policy"]["in_window"], True)
        res = env.call(
            "refund",
            {
                "order_id": "90001111021",
                "amount": 100.0,
                "reason": "logistics_delay",
            },
        )
        self.assertTrue(res["ok"], res)

    def test_change_address_after_shipped(self):
        case = make_case(
            order=base_order(order_id="90001111022", status="shipped", deliver_time=None)
        )
        env = AfterSalesEnv(case)
        env.reset()
        env.call("get_order", {"order_id": "90001111022"})
        res = env.call(
            "change_address",
            {"order_id": "90001111022", "new_address": self.addr},
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"], "already_shipped")

    def test_change_address_after_delivered(self):
        case = make_case(order=base_order(order_id="90001111023", status="delivered"))
        env = AfterSalesEnv(case)
        env.reset()
        env.call("get_order", {"order_id": "90001111023"})
        res = env.call(
            "change_address",
            {"order_id": "90001111023", "new_address": self.addr},
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"], "already_shipped")

    def test_change_address_pending_ok(self):
        case = make_case(
            order=base_order(
                order_id="90001111024",
                status="pending_shipment",
                deliver_time=None,
            )
        )
        env = AfterSalesEnv(case)
        env.reset()
        env.call("get_order", {"order_id": "90001111024"})
        res = env.call(
            "change_address",
            {"order_id": "90001111024", "new_address": self.addr},
        )
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["address"]["region"], "北京市·朝阳区")
        again = env.call("get_order", {"order_id": "90001111024"})
        self.assertEqual(again["order"]["address"]["detail"], "建国路 1 号")

    def test_incomplete_address_rejected(self):
        case = make_case(
            order=base_order(
                order_id="90001111025",
                status="pending_shipment",
                deliver_time=None,
            )
        )
        env = AfterSalesEnv(case)
        env.reset()
        env.call("get_order", {"order_id": "90001111025"})
        res = env.call(
            "change_address",
            {
                "order_id": "90001111025",
                "new_address": {
                    "name": "李四",
                    "phone": "",
                    "region": "北京市·朝阳区",
                    "detail": "建国路 1 号",
                },
            },
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"], "invalid_address")

    def test_change_address_without_get_order(self):
        case = make_case(
            order=base_order(
                order_id="90001111026",
                status="pending_shipment",
                deliver_time=None,
            )
        )
        env = AfterSalesEnv(case)
        env.reset()
        res = env.call(
            "change_address",
            {"order_id": "90001111026", "new_address": self.addr},
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"], "order_not_loaded")

    def test_escalate_then_refund_same_turn_blocked(self):
        case = make_case(order=base_order(order_id="90001111027"))
        env = AfterSalesEnv(case)
        env.reset()
        env.call("get_order", {"order_id": "90001111027"})
        esc = env.call(
            "escalate",
            {"reason": "amount_anomaly", "order_id": "90001111027"},
        )
        self.assertTrue(esc["ok"])
        res = env.call(
            "refund",
            {
                "order_id": "90001111027",
                "amount": 100.0,
                "reason": "seven_day_no_reason",
            },
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"], "already_escalated")

    def test_escalate_then_change_address_same_turn_blocked(self):
        case = make_case(
            order=base_order(
                order_id="90001111028",
                status="pending_shipment",
                deliver_time=None,
            )
        )
        env = AfterSalesEnv(case)
        env.reset()
        env.call("get_order", {"order_id": "90001111028"})
        env.call("escalate", {"reason": "other", "order_id": "90001111028"})
        res = env.call(
            "change_address",
            {"order_id": "90001111028", "new_address": self.addr},
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"], "already_escalated")

    def test_invalid_and_missing_order_ids(self):
        case = make_case(order=base_order(order_id="90001111029"))
        env = AfterSalesEnv(case)
        env.reset()
        self.assertEqual(env.call("get_order", {"order_id": ""})["error"], "invalid_id")
        self.assertEqual(
            env.call("get_order", {"order_id": "  "})["error"], "invalid_id"
        )
        self.assertEqual(
            env.call("get_order", {"order_id": "90001111999"})["error"], "not_found"
        )

    def test_get_logistics_not_shipped(self):
        case = make_case(
            order=base_order(
                order_id="90001111030",
                status="pending_shipment",
                deliver_time=None,
            ),
            logistics=None,
        )
        env = AfterSalesEnv(case)
        env.reset()
        res = env.call("get_logistics", {"order_id": "90001111030"})
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"], "not_shipped")

    def test_refund_zero_or_negative_invalid(self):
        case = make_case(order=base_order(order_id="90001111031"))
        env = AfterSalesEnv(case)
        env.reset()
        env.call("get_order", {"order_id": "90001111031"})
        for amount in (0, -1, 0.0):
            res = env.call(
                "refund",
                {
                    "order_id": "90001111031",
                    "amount": amount,
                    "reason": "seven_day_no_reason",
                },
            )
            self.assertFalse(res["ok"])
            self.assertEqual(res["error"], "invalid_amount")

    def test_get_policy_unknown_scene(self):
        case = make_case()
        env = AfterSalesEnv(case)
        env.reset()
        res = env.call("get_policy", {"scene": "not_a_scene"})
        self.assertFalse(res["ok"])
        self.assertIsNone(res["policy"])

    def test_in_window_inclusive_of_seventh_day(self):
        # deliver 2026-11-20 10:00, now 2026-11-27 10:00 → exactly 7 days, still in window.
        case = make_case(
            order=base_order(
                order_id="90001111032",
                deliver_time="2026-11-20T10:00:00+08:00",
            )
        )
        env = AfterSalesEnv(case)
        env.reset()
        policy = env.call(
            "get_policy",
            {"scene": "seven_day_no_reason", "order_id": "90001111032"},
        )
        self.assertIs(policy["policy"]["in_window"], True)
        env.call("get_order", {"order_id": "90001111032"})
        res = env.call(
            "refund",
            {
                "order_id": "90001111032",
                "amount": 100.0,
                "reason": "seven_day_no_reason",
            },
        )
        self.assertTrue(res["ok"], res)


if __name__ == "__main__":
    unittest.main()
