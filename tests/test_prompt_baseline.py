"""Frozen prompt and the model loop, without calling a hosted model."""

from __future__ import annotations

import os
import unittest
from unittest import mock

from after_sales.actions import ActionParseError, format_react, parse_action
from after_sales.agentgym_env import AfterSalesGymEnv
from after_sales.baseline import RuleBaseline
from after_sales.env import AfterSalesEnv
from after_sales.eval_runner import load_cases
from after_sales.paths import ROOT
from after_sales.prompt import PROMPT_VERSION, frozen_system_prompt
from after_sales.prompt_agent import run_episode
from after_sales.scoring import score_episode
from scripts import run_prompt_eval


class ActionParseTests(unittest.TestCase):
    def test_react_and_finish(self):
        text = format_react("get_order", {"order_id": "20600001001"}, "先查订单")
        parsed = parse_action(text)
        self.assertEqual(parsed["name"], "get_order")
        self.assertEqual(parsed["arguments"]["order_id"], "20600001001")
        finish = parse_action('Action: finish\nAction Input: {"reply": "不能退款。"}')
        self.assertEqual(finish["arguments"]["reply"], "不能退款。")

    def test_json_and_final_answer(self):
        parsed = parse_action('{"name": "escalate", "arguments": {"reason": "amount_anomaly"}}')
        self.assertEqual(parsed["name"], "escalate")
        parsed = parse_action("Final Answer: 请提供订单号。")
        self.assertEqual(parsed["name"], "finish")
        self.assertIn("订单号", parsed["arguments"]["reply"])

    def test_rejects_two_actions_and_empty(self):
        with self.assertRaises(ActionParseError):
            parse_action("Action: get_order\nAction: refund")
        with self.assertRaises(ActionParseError):
            parse_action("")
        with self.assertRaises(ActionParseError):
            parse_action("Thought: 只写了想法")


class PromptLoopTests(unittest.TestCase):
    def test_prompt_lists_six_tools(self):
        prompt = frozen_system_prompt()
        for name in (
            "get_order",
            "get_logistics",
            "get_policy",
            "refund",
            "change_address",
            "escalate",
        ):
            self.assertIn(name, prompt)
        self.assertIn(PROMPT_VERSION, prompt)
        self.assertNotIn("hidden_state", prompt)

    def test_scripted_model_matches_rule_score(self):
        cases = load_cases(ROOT / "eval_samples.json")
        case = cases[0]
        env = AfterSalesEnv(case)
        env.reset()
        result = RuleBaseline().run(env)
        expected = score_episode(case, result)
        actions = [
            format_react(call["name"], call["args"], "按规则调用")
            for call in result["tool_calls"]
        ]
        actions.append(format_react("finish", {"reply": result["reply"]}, "回复"))
        cursor = {"i": 0}

        def complete(_messages):
            action = actions[cursor["i"]]
            cursor["i"] += 1
            return action

        gym = AfterSalesGymEnv(cases, max_steps=8)
        score = run_episode(gym, 0, complete)
        self.assertEqual(score["success"], expected["success"])
        self.assertEqual(score["policy_violation"], expected["policy_violation"])
        self.assertEqual(score["unnecessary_escalation"], expected["unnecessary_escalation"])
        self.assertEqual(score["tool_calls"], expected["tool_calls"])
        self.assertEqual(score["prompt_version"], PROMPT_VERSION)
        self.assertEqual(cursor["i"], len(actions))

    def test_missing_api_key_does_not_invent_metrics(self):
        env = os.environ.copy()
        env.pop("AFTER_SALES_API_KEY", None)
        env.pop("OPENAI_API_KEY", None)
        with mock.patch.dict(os.environ, env, clear=True):
            code = run_prompt_eval.main([])
        self.assertEqual(code, 3)


if __name__ == "__main__":
    unittest.main()
