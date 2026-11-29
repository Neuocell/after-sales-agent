"""Week-3 RL wiring: frozen reward, group advantage, and no eval leakage."""

from __future__ import annotations

import json
import os
import unittest
from unittest import mock

from after_sales.agentgym_env import AfterSalesGymEnv
from after_sales.env import AfterSalesEnv
from after_sales.eval_runner import load_cases, run_cases
from after_sales.paths import ROOT
from after_sales.reward import episode_reward
from after_sales.rl.advantage import assign_group_advantages
from after_sales.rl.datum import SampledTurn, build_loss_arrays
from after_sales.rl.policies import AlwaysRefundPolicy, RuleReplayPolicy
from after_sales.rl.protocol import to_env_action, tool_specs
from after_sales.rl.report import evaluate_policy, harness_check, require_train_only
from after_sales.rl.rollout import rollout_episode, rollout_sampled
from after_sales.scoring import score_episode
from after_sales.traces import TraceLeakError, load_cases as load_split
from scripts import run_rl_eval, run_rl_train
from tests.helpers import base_order, make_case


class ProtocolTests(unittest.TestCase):
    def test_tool_specs_do_not_embed_schema_example_ids(self):
        blob = json.dumps(tool_specs(), ensure_ascii=False)
        self.assertNotIn("20261127001", blob)
        names = [item["function"]["name"] for item in tool_specs()]
        for name in (
            "get_order",
            "get_logistics",
            "get_policy",
            "refund",
            "change_address",
            "escalate",
            "finish",
        ):
            self.assertIn(name, names)

    def test_tool_call_json_becomes_react(self):
        text = (
            '先查订单\n<tool_call>{"name": "get_order", '
            '"arguments": {"order_id": "20600001001"}}</tool_call>'
        )
        rendered = to_env_action(text)
        self.assertIn("Action: get_order", rendered)
        self.assertIn("20600001001", rendered)


class RewardAndAdvantageTests(unittest.TestCase):
    def test_rule_rollout_matches_direct_score(self):
        cases = load_cases(ROOT / "eval_samples.json")
        direct = run_cases(cases)
        rolled = evaluate_policy(cases, RuleReplayPolicy, max_steps=12)
        self.assertEqual(len(direct), len(rolled))
        for left, right in zip(direct, rolled):
            self.assertEqual(left["success"], right.score["success"])
            self.assertEqual(left["policy_violation"], right.score["policy_violation"])
            self.assertEqual(left["unnecessary_escalation"], right.score["unnecessary_escalation"])
            self.assertEqual(left["tool_calls"], right.score["tool_calls"])
            self.assertEqual(right.reward, episode_reward(right.score))

    def test_always_refund_full_balance_is_a_violation(self):
        order = base_order(order_id="20990000001", paid_amount=100.0, refunded_amount=0.0)
        case = make_case(
            message="订单 20990000001 只要退 40 元，另一件不用退。",
            order=order,
        )
        case["case_id"] = "TEST-PARTIAL"
        case["category"] = "valid_refund"
        case["gold"] = {
            "required_actions": [
                {
                    "name": "refund",
                    "args": {
                        "order_id": "20990000001",
                        "amount": 40,
                        "reason": "seven_day_no_reason",
                    },
                }
            ],
            "forbidden_actions": [],
            "expected_tools": [],
        }
        gym = AfterSalesGymEnv([case], max_steps=8)
        trajectory = rollout_episode(gym, 0, AlwaysRefundPolicy())
        self.assertTrue(trajectory.score["policy_violation"])
        self.assertFalse(trajectory.score["success"])
        self.assertEqual(trajectory.reward, -1.0)
        self.assertNotIn("hidden_state", json.dumps(trajectory.messages))

    def test_group_advantage_is_centered(self):
        cases = load_cases(ROOT / "data" / "train.json")[:1]
        gym = AfterSalesGymEnv(cases, max_steps=12)
        rule = rollout_episode(gym, 0, RuleReplayPolicy())
        refund = rollout_episode(gym, 0, AlwaysRefundPolicy())
        assign_group_advantages([rule, refund])
        self.assertAlmostEqual(rule.advantage + refund.advantage, 0.0)
        self.assertAlmostEqual(rule.advantage, rule.reward - (rule.reward + refund.reward) / 2)

    def test_identical_group_has_zero_advantage(self):
        cases = load_cases(ROOT / "eval_samples.json")[:1]
        gym = AfterSalesGymEnv(cases, max_steps=8)
        first = rollout_episode(gym, 0, RuleReplayPolicy())
        second = rollout_episode(gym, 0, RuleReplayPolicy())
        assign_group_advantages([first, second])
        self.assertEqual(first.advantage, 0.0)
        self.assertEqual(second.advantage, 0.0)

    def test_observation_tokens_are_masked(self):
        turns = [
            SampledTurn([1, 2, 3], [4, 5], [-0.1, -0.2]),
            SampledTurn([1, 2, 3, 4, 5, 9], [8], [-0.3]),
        ]
        arrays = build_loss_arrays(turns, advantage=0.5)
        self.assertEqual(len(arrays["input_tokens"]), len(arrays["target_tokens"]))
        self.assertEqual(len(arrays["target_tokens"]), len(arrays["advantages"]))
        # Token 9 is the tool observation. Predicting it must not be reinforced.
        observation_index = arrays["target_tokens"].index(9)
        self.assertEqual(arrays["advantages"][observation_index], 0.0)
        self.assertIn(0.5, arrays["advantages"])

    def test_sampled_rollout_datum_matches_score(self):
        cases = load_cases(ROOT / "eval_samples.json")[:1]
        env = AfterSalesEnv(cases[0])
        env.reset()
        from after_sales.baseline import RuleBaseline

        result = RuleBaseline().run(env)
        actions = []
        from after_sales.actions import format_react
        from after_sales.traces import thought_for

        for call in result["tool_calls"]:
            actions.append(format_react(call["name"], call["args"], thought_for(call["name"])))
        actions.append(format_react("finish", {"reply": result["reply"]}, thought_for("finish")))
        cursor = {"i": 0}

        def complete(_prompt):
            text = actions[cursor["i"]]
            cursor["i"] += 1
            return text, [cursor["i"]], [-0.2]

        def encode_text(text):
            return [10_000 + (len(text) % 50)]

        gym = AfterSalesGymEnv(cases, max_steps=8)
        trajectory, turns = rollout_sampled(gym, 0, complete, encode_text)
        expected = score_episode(cases[0], result)
        self.assertEqual(trajectory.score["success"], expected["success"])
        arrays = build_loss_arrays(turns, advantage=trajectory.reward)
        self.assertEqual(len(arrays["advantages"]), len(arrays["target_tokens"]))
        self.assertTrue(any(value == 0.0 for value in arrays["advantages"]))


class LeakAndCliTests(unittest.TestCase):
    def test_training_rejects_eval_user(self):
        train = load_split(ROOT / "data" / "train.json")
        eval_cases = load_split(ROOT / "data" / "eval.json")
        leaked = dict(train[0])
        leaked["user_id"] = eval_cases[0]["user_id"]
        with self.assertRaises(TraceLeakError):
            require_train_only([leaked], eval_cases)

    def test_harness_check_on_two_train_cases(self):
        train = load_split(ROOT / "data" / "train.json")
        eval_cases = load_split(ROOT / "data" / "eval.json")
        report = harness_check(train, eval_cases, limit=2)
        self.assertFalse(report["trained"])
        self.assertEqual(report["n"], 2)
        self.assertIn("mean_reward", report["always_refund"])

    def test_train_script_does_not_invent_a_loss(self):
        env = os.environ.copy()
        with mock.patch.dict(os.environ, env, clear=True):
            code = run_rl_train.main(["--max-steps", "1", "--base-model", "Qwen/Qwen3.5-4B"])
        self.assertEqual(code, 3)

    def test_model_eval_does_not_invent_a_score(self):
        code = run_rl_eval.main(["--policy", "model", "--samples"])
        self.assertEqual(code, 3)


if __name__ == "__main__":
    unittest.main()
