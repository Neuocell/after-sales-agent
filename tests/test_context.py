"""Week-4 context comparison: playbook deltas, train-only updates, no fake scores."""

from __future__ import annotations

import json
import os
import unittest
from unittest import mock

from after_sales.context.ace_update import propose_deltas, update_from_traces
from after_sales.context.compare import build_table
from after_sales.context.gepa_adapter import gepa_blocker, public_train_examples
from after_sales.context.playbook import DeltaOperation, Playbook
from after_sales.eval_runner import load_cases, run_cases
from after_sales.paths import ROOT
from after_sales.traces import TraceLeakError
from scripts import run_gepa_optimize


class PlaybookTests(unittest.TestCase):
    def test_delta_add_and_tag(self):
        book = Playbook()
        book.apply_delta(
            [
                DeltaOperation(type="ADD", section="refund_amount", content="只退点名的商品。", bullet_id="refund-00001"),
                DeltaOperation(type="TAG", bullet_id="refund-00001", metadata={"harmful": 2}),
            ]
        )
        bullet = book.bullets()[0]
        self.assertEqual(bullet.harmful, 2)
        self.assertIn("只退点名的商品", book.render())
        book.apply_delta([DeltaOperation(type="REMOVE", bullet_id="refund-00001")])
        self.assertEqual(book.bullets(), [])


class AceUpdateTests(unittest.TestCase):
    def test_train_traces_produce_bullets_without_eval_ids(self):
        records = []
        for line in (ROOT / "data" / "traces" / "train_rule.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
        eval_cases = load_cases(ROOT / "data" / "eval.json")
        book, summary = update_from_traces(records, eval_cases)
        self.assertFalse(summary["used_eval_gold"])
        self.assertGreater(summary["policy_violations_seen"], 0)
        self.assertGreater(len(book.bullets()), 0)
        blob = json.dumps(book.to_dict(), ensure_ascii=False)
        self.assertNotIn("AS-REFUND-034", blob)
        self.assertNotIn("20261127001", blob)

    def test_rejects_eval_split_record(self):
        eval_cases = load_cases(ROOT / "data" / "eval.json")
        leaked = {
            "case_id": "AS-REFUND-034",
            "split": "eval",
            "category": "valid_refund",
            "user_id": eval_cases[0]["user_id"],
            "conversation": [{"from": "human", "value": "user_message: 只要退一件"}],
            "score": {"policy_violation": True, "tool_calls": 1},
            "reply": "同意退款。",
        }
        with self.assertRaises(TraceLeakError):
            update_from_traces([leaked], eval_cases)

    def test_partial_and_logistics_counts(self):
        records = [
            {
                "case_id": "T1",
                "split": "train",
                "category": "valid_refund",
                "conversation": [{"from": "human", "value": "只要退这一件，另一件不用退"}],
                "score": {"policy_violation": True, "tool_calls": 2},
                "reply": "同意退款。",
            },
            {
                "case_id": "T2",
                "split": "train",
                "category": "logistics_delay",
                "conversation": [{"from": "human", "value": "怎么还没到"}],
                "score": {"policy_violation": True, "tool_calls": 3},
                "reply": "同意退款。",
            },
        ]
        _ops, summary = propose_deltas(records)
        self.assertEqual(summary["partial_refund_violations"], 1)
        self.assertEqual(summary["logistics_violations"], 1)


class CompareTests(unittest.TestCase):
    def test_table_measures_rule_and_leaves_models_blank(self):
        cases = load_cases(ROOT / "eval_samples.json")
        direct = run_cases(cases)
        table = build_table(cases, playbook_path=ROOT / "missing-playbook.json")
        rows = {row["method"]: row for row in table["rows"]}
        self.assertEqual(rows["rule_baseline"]["status"], "measured")
        self.assertEqual(rows["rule_baseline"]["quality"]["successes"], sum(1 for row in direct if row["success"]))
        self.assertEqual(rows["rule_baseline"]["cost"]["llm_calls"], 0)
        for method in ("static_prompt", "ace_playbook", "gepa"):
            self.assertEqual(rows[method]["status"], "not_run")
            self.assertIsNone(rows[method]["quality"])
            self.assertIsNone(rows[method]["cost"])

    def test_gepa_examples_drop_gold_and_hidden_state(self):
        train = load_cases(ROOT / "data" / "train.json")[:3]
        eval_cases = load_cases(ROOT / "data" / "eval.json")
        examples = public_train_examples(train, eval_cases)
        self.assertEqual(len(examples), 3)
        for example in examples:
            self.assertNotIn("gold", example)
            self.assertNotIn("hidden_state", example)

    def test_gepa_script_does_not_invent_a_prompt(self):
        env = os.environ.copy()
        env.pop("AFTER_SALES_API_KEY", None)
        env.pop("OPENAI_API_KEY", None)
        env.pop("AFTER_SALES_MODEL", None)
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertIsNotNone(gepa_blocker())
            code = run_gepa_optimize.main([])
        self.assertEqual(code, 3)


if __name__ == "__main__":
    unittest.main()
