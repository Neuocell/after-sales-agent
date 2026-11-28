"""Train traces stay on the train split and replay the rule baseline."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from after_sales.actions import parse_action
from after_sales.prompt import PROMPT_VERSION, frozen_system_prompt
from after_sales.traces import (
    TraceLeakError,
    assert_no_eval_ids,
    build_sft_dataset,
    collect_rule_traces,
    load_cases,
    load_eval_ids,
    validate_sft_examples,
    write_jsonl,
)
from after_sales.paths import ROOT


class TraceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = load_cases(ROOT / "data" / "train.json")
        cls.eval = load_cases(ROOT / "data" / "eval.json")
        cls.records, cls.summary = collect_rule_traces(cls.train, cls.eval)

    def test_counts_and_split(self):
        self.assertEqual(self.summary["n"], 400)
        self.assertEqual(len(self.records), 400)
        self.assertEqual({row["split"] for row in self.records}, {"train"})
        self.assertEqual(self.summary["source"], "rule_baseline")
        self.assertGreater(self.summary["successes"], 0)
        self.assertLess(self.summary["successes"], 400)

    def test_no_eval_ids_and_no_hidden_state(self):
        users, orders = load_eval_ids(self.eval)
        blob = "\n".join(json.dumps(row, ensure_ascii=False) for row in self.records)
        assert_no_eval_ids(blob, users, orders, label="train traces")
        self.assertNotIn("hidden_state", blob)
        prompt = frozen_system_prompt()
        assert_no_eval_ids(prompt, users, orders, label="prompt")
        self.assertIn(PROMPT_VERSION, prompt)

    def test_conversation_parses_and_ends_on_assistant(self):
        for record in self.records:
            conversation = record["conversation"]
            self.assertEqual(conversation[0]["from"], "human")
            self.assertFalse(conversation[0]["loss"])
            self.assertEqual(conversation[-1]["from"], "gpt")
            self.assertTrue(conversation[-1]["loss"])
            for turn in conversation:
                if turn["from"] == "gpt":
                    parsed = parse_action(turn["value"])
                    self.assertIn(parsed["name"], {
                        "get_order",
                        "get_logistics",
                        "get_policy",
                        "refund",
                        "change_address",
                        "escalate",
                        "finish",
                    })
            self.assertEqual(parse_action(conversation[-1]["value"])["name"], "finish")

    def test_rejects_eval_user_and_eval_split(self):
        leaked = copy.deepcopy(self.train[0])
        leaked["user_id"] = self.eval[0]["user_id"]
        with self.assertRaises(TraceLeakError):
            collect_rule_traces([leaked], self.eval)
        wrong_split = copy.deepcopy(self.train[0])
        wrong_split["split"] = "eval"
        with self.assertRaises(TraceLeakError):
            collect_rule_traces([wrong_split], self.eval)

    def test_sft_filter_drops_violations_and_keeps_parseable_actions(self):
        examples, manifest = build_sft_dataset(self.records, self.eval)
        self.assertEqual(manifest["traces"], 400)
        self.assertEqual(
            manifest["sft_examples"],
            self.summary["successes"],
        )
        self.assertGreater(manifest["excluded_policy_violations"], 0)
        self.assertEqual(len(examples), manifest["sft_examples"])
        errors = validate_sft_examples(examples, self.eval)
        self.assertEqual(errors, [])
        self.assertEqual(examples[0]["messages"][0]["role"], "system")
        self.assertEqual(examples[0]["messages"][-1]["role"], "assistant")

    def test_committed_artifacts_exclude_eval_ids(self):
        users, orders = load_eval_ids(self.eval)
        trace_path = ROOT / "data" / "traces" / "train_rule.jsonl"
        sft_path = ROOT / "data" / "sft" / "train.jsonl"
        trace_text = trace_path.read_text(encoding="utf-8")
        sft_text = sft_path.read_text(encoding="utf-8")
        assert_no_eval_ids(trace_text, users, orders, label="committed traces")
        assert_no_eval_ids(sft_text, users, orders, label="committed sft")
        self.assertEqual(sum(1 for line in trace_text.splitlines() if line.strip()), 400)
        self.assertEqual(sum(1 for line in sft_text.splitlines() if line.strip()), self.summary["successes"])
        self.assertNotIn("hidden_state", trace_text)

    def test_roundtrip_jsonl_still_has_no_eval_ids(self):
        users, orders = load_eval_ids(self.eval)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train_rule.jsonl"
            write_jsonl(path, self.records)
            text = path.read_text(encoding="utf-8")
        assert_no_eval_ids(text, users, orders, label="jsonl")
        self.assertEqual(text.count("\n"), 400)


if __name__ == "__main__":
    unittest.main()
