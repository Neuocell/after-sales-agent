from __future__ import annotations

import unittest
from pathlib import Path

from after_sales.paths import ROOT
from after_sales.validate_dataset import (
    EVAL_QUOTA,
    SEED_EVAL_CASE_IDS,
    SEED_EVAL_ORDERS,
    SEED_EVAL_USERS,
    TRAIN_QUOTA,
    load_json_cases,
    validate_files,
)

EVAL_PATH = ROOT / "data" / "eval.json"
TRAIN_PATH = ROOT / "data" / "train.json"
SEED_PATH = ROOT / "eval_samples.json"


@unittest.skipUnless(EVAL_PATH.exists() and TRAIN_PATH.exists(), "dataset files not generated")
class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = validate_files(EVAL_PATH, TRAIN_PATH, seed_path=SEED_PATH)
        cls.eval_cases = load_json_cases(EVAL_PATH)
        cls.train_cases = load_json_cases(TRAIN_PATH)

    def test_validator_ok(self):
        self.assertTrue(
            self.report["ok"],
            self.report["errors"][:20],
        )

    def test_quotas_and_counts(self):
        self.assertEqual(len(self.eval_cases), 200)
        self.assertEqual(len(self.train_cases), 400)
        self.assertEqual(self.report["eval_by_category"], EVAL_QUOTA)
        self.assertEqual(self.report["train_by_category"], TRAIN_QUOTA)

    def test_seed_eight_included_unmodified(self):
        have = {c["case_id"] for c in self.eval_cases}
        self.assertTrue(SEED_EVAL_CASE_IDS <= have)
        eval_by = {c["case_id"]: c for c in self.eval_cases}
        for seed in load_json_cases(SEED_PATH):
            self.assertEqual(eval_by[seed["case_id"]], seed)

    def test_no_train_reuse_of_seed_ids(self):
        users = {c["user_id"] for c in self.train_cases}
        orders = set()
        for c in self.train_cases:
            order = (c.get("hidden_state") or {}).get("order")
            if order and order.get("order_id"):
                orders.add(order["order_id"])
        self.assertFalse(users & SEED_EVAL_USERS)
        self.assertFalse(orders & SEED_EVAL_ORDERS)

    def test_all_eval_split_and_unique_ids(self):
        self.assertTrue(all(c["split"] == "eval" for c in self.eval_cases))
        self.assertTrue(all(c["split"] == "train" for c in self.train_cases))
        eval_cids = [c["case_id"] for c in self.eval_cases]
        train_cids = [c["case_id"] for c in self.train_cases]
        self.assertEqual(len(eval_cids), len(set(eval_cids)))
        self.assertEqual(len(train_cids), len(set(train_cids)))
        self.assertFalse(set(eval_cids) & set(train_cids))


if __name__ == "__main__":
    unittest.main()
