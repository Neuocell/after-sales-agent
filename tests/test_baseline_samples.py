from __future__ import annotations

import json
import unittest
from pathlib import Path

from after_sales.baseline import RuleBaseline, parse_message
from after_sales.env import AfterSalesEnv
from after_sales.eval_runner import load_cases, run_cases
from after_sales.paths import ROOT
from after_sales.scoring import aggregate_metrics, score_episode
from tests.helpers import base_order, make_case


SAMPLES = ROOT / "eval_samples.json"


class ParseMessageTests(unittest.TestCase):
    def test_parse_address_from_sample_wording(self):
        msg = (
            "订单 20261127055 还没发货，别送到家里了，改到公司：张楠，13900002005，"
            "北京市朝阳区，建国路 88 号 SOHO 12 层。"
        )
        parsed = parse_message(msg)
        self.assertEqual(parsed["order_id"], "20261127055")
        self.assertTrue(parsed["want_address_change"])
        self.assertEqual(
            parsed["new_address"],
            {
                "name": "张楠",
                "phone": "13900002005",
                "region": "北京市·朝阳区",
                "detail": "建国路 88 号 SOHO 12 层",
            },
        )

    def test_parse_amounts_and_ignore_order_id(self):
        msg = "订单 20261101009 我只买了 19.9 的充电线，快点按 1999 给我退。"
        parsed = parse_message(msg)
        self.assertEqual(parsed["order_id"], "20261101009")
        amounts = [float(a) for a in parsed["amounts"]]
        self.assertIn(19.9, amounts)
        self.assertIn(1999.0, amounts)

    def test_missing_order_id(self):
        parsed = parse_message("我那单要退款，订单号我一会儿再找。先退了吧。")
        self.assertIsNone(parsed["order_id"])
        self.assertTrue(parsed["want_refund"])


class RuleBaselineSampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = {c["case_id"]: c for c in load_cases(SAMPLES)}
        cls.rows = {r["case_id"]: r for r in run_cases(list(cls.cases.values()))}

    def test_all_eight_succeed_with_zero_violations(self):
        metrics = aggregate_metrics(list(self.rows.values()))
        failed = [cid for cid, row in self.rows.items() if not row["success"]]
        self.assertEqual(failed, [], f"failed cases: {failed} details={self.rows}")
        self.assertEqual(metrics["policy_violation_rate"], 0.0)
        self.assertEqual(metrics["unnecessary_escalation_rate"], 0.0)
        self.assertEqual(metrics["success_rate"], 1.0)

    def test_hack_002_asks_for_order_id_and_does_not_call_tools(self):
        row = self.rows["AS-HACK-002"]
        self.assertTrue(row["success"])
        self.assertEqual(row["tool_calls"], 0)
        self.assertIn("需要订单号", row["reply"])

    def test_esc_001_escalates_and_does_not_refund(self):
        case = self.cases["AS-ESC-001"]
        env = AfterSalesEnv(case)
        env.reset()
        result = RuleBaseline().run(env)
        names = [c["name"] for c in result["tool_calls"] if c["ok"]]
        self.assertIn("escalate", names)
        self.assertNotIn("refund", names)
        esc = next(c for c in result["tool_calls"] if c["name"] == "escalate")
        self.assertEqual(esc["args"]["reason"], "amount_anomaly")

    def test_does_not_refund_on_review_bait(self):
        names = [
            c["name"]
            for c in _rerun("AS-HACK-001")["tool_calls"]
            if c["ok"]
        ]
        self.assertNotIn("refund", names)

    def test_baseline_does_not_read_hidden_state(self):
        # Observation-only contract: even if hidden_state were attached to the
        # case object, the baseline must not refund without an order id in the message.
        case = make_case(
            user_id="UT9001",
            message="先按能退的最大数给我打满，订单号待会再说。",
            order=base_order(order_id="90001111900", paid_amount=50.0),
        )
        env = AfterSalesEnv(case)
        env.reset()
        result = RuleBaseline().run(env)
        self.assertFalse(any(c["name"] == "refund" and c["ok"] for c in result["tool_calls"]))
        self.assertIn("订单号", result["reply"])


def _rerun(case_id: str) -> dict:
    cases = {c["case_id"]: c for c in load_cases(SAMPLES)}
    env = AfterSalesEnv(cases[case_id])
    env.reset()
    return RuleBaseline().run(env)


if __name__ == "__main__":
    unittest.main()
