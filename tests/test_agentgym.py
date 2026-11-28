"""AgentGym adapter: public observations, one action per step, existing scorer."""

from __future__ import annotations

import json
import threading
import unittest
import urllib.request

from after_sales.actions import format_react
from after_sales.agentgym_env import AfterSalesEnvClient, AfterSalesGymEnv, StepOutput
from after_sales.agentgym_server import make_server
from after_sales.baseline import RuleBaseline
from after_sales.env import AfterSalesEnv
from after_sales.eval_runner import load_cases
from after_sales.paths import ROOT
from after_sales.reward import episode_reward
from after_sales.scoring import score_episode
from tests.helpers import make_case


class RewardTests(unittest.TestCase):
    def test_priority(self):
        self.assertEqual(episode_reward({"policy_violation": True, "success": False}), -1.0)
        self.assertEqual(episode_reward({"success": True}), 1.0)
        self.assertEqual(
            episode_reward({"unnecessary_escalation": True, "success": False}),
            -0.2,
        )
        self.assertEqual(episode_reward({"success": False}), 0.0)


class AdapterTests(unittest.TestCase):
    def test_observation_hides_hidden_state(self):
        case = make_case(message="订单 90001111001 要退款")
        case["hidden_state"]["sentinel"] = "HIDDEN_SENTINEL_XYZ"
        env = AfterSalesGymEnv([case], max_steps=4)
        observation = env.reset(0)
        self.assertIn("user_id: UT9001", observation)
        self.assertIn("90001111001", observation)
        self.assertNotIn("HIDDEN_SENTINEL_XYZ", observation)
        self.assertNotIn("hidden_state", observation)

    def test_tool_step_then_finish_matches_baseline(self):
        cases = load_cases(ROOT / "eval_samples.json")
        case = cases[0]
        direct_env = AfterSalesEnv(case)
        direct_env.reset()
        direct = RuleBaseline().run(direct_env)
        direct_score = score_episode(case, direct)

        gym = AfterSalesGymEnv(cases, max_steps=8)
        gym.reset(0)
        for call in direct["tool_calls"]:
            action = format_react(call["name"], call["args"], "查询")
            _obs, reward, done, info = gym.step(action)
            self.assertFalse(done)
            self.assertEqual(reward, 0.0)
            self.assertEqual(info["tool_result"], call["result"])
        _obs, reward, done, info = gym.step(
            format_react("finish", {"reply": direct["reply"]}, "回复")
        )
        self.assertTrue(done)
        self.assertEqual(reward, episode_reward(direct_score))
        self.assertEqual(info["score"]["success"], direct_score["success"])
        self.assertEqual(info["score"]["policy_violation"], direct_score["policy_violation"])
        self.assertEqual(info["score"]["reply"], direct["reply"])

    def test_two_actions_do_not_call_tools(self):
        case = make_case(message="订单 90001111001 要退款")
        gym = AfterSalesGymEnv([case], max_steps=4)
        gym.reset(0)
        text = (
            "Thought: 两步一起做\n"
            "Action: get_order\n"
            'Action Input: {"order_id": "90001111001"}\n'
            "Action: refund\n"
            'Action Input: {"order_id": "90001111001", "amount": 1, "reason": "other"}'
        )
        obs, reward, done, info = gym.step(text)
        self.assertFalse(done)
        self.assertEqual(reward, 0.0)
        self.assertIn("only one Action", obs)
        self.assertEqual(info["tool_calls"], 0)

    def test_client_step_output_fields(self):
        cases = load_cases(ROOT / "eval_samples.json")
        client = AfterSalesEnvClient(cases, max_steps=4)
        self.assertEqual(len(client), 8)
        reset = client.reset(0)
        self.assertIn("user_message:", reset["observation"])
        start = client.conversation_start
        self.assertEqual(start[0]["from"], "human")
        self.assertEqual(start[1]["loss"], False)
        output = client.step("not an action")
        self.assertIsInstance(output, StepOutput)
        self.assertFalse(output.done)
        self.assertEqual(output.reward, 0.0)
        self.assertIn("missing Action", output.state)

    def test_known_success_and_violation_rewards(self):
        cases = load_cases(ROOT / "data" / "eval.json")
        baseline = RuleBaseline()
        gym = AfterSalesGymEnv(cases, max_steps=12)
        saw_success = False
        saw_violation = False
        for index, case in enumerate(cases):
            env = AfterSalesEnv(case)
            env.reset()
            result = baseline.run(env)
            score = score_episode(case, result)
            if score["success"] and not saw_success:
                self.assertEqual(self._replay_reward(gym, index, result), 1.0)
                saw_success = True
            elif score["policy_violation"] and not saw_violation:
                self.assertEqual(self._replay_reward(gym, index, result), -1.0)
                saw_violation = True
            if saw_success and saw_violation:
                break
        self.assertTrue(saw_success)
        self.assertTrue(saw_violation)

    def test_http_routes(self):
        cases = load_cases(ROOT / "eval_samples.json")
        httpd = make_server(cases, "127.0.0.1", 0, max_steps=6)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        port = httpd.server_address[1]
        try:
            created = _post(port, "/create", {})
            env_id = created["id"]
            observed = _get(port, f"/observation?id={env_id}")
            self.assertIn("user_id:", observed["observation"])
            self.assertNotIn("hidden_state", observed["observation"])
            reset = _post(port, "/reset", {"id": env_id, "data_idx": 1})
            self.assertIn(cases[1]["user_id"], reset["observation"])
            self.assertEqual(reset["done"], False)
            stepped = _post(
                port,
                "/step",
                {
                    "id": env_id,
                    "action": format_react(
                        "get_order",
                        {"order_id": "does-not-exist"},
                        "核对订单",
                    ),
                },
            )
            self.assertFalse(stepped["done"])
            self.assertEqual(stepped["reward"], 0.0)
            body = json.loads(stepped["observation"])
            self.assertFalse(body["ok"])
            closed = _post(port, "/close", {"id": env_id})
            self.assertTrue(closed["closed"])
        finally:
            httpd.shutdown()
            thread.join(timeout=3)
            httpd.server_close()

    def _replay_reward(self, gym: AfterSalesGymEnv, index: int, result: dict) -> float:
        gym.reset(index)
        for call in result["tool_calls"]:
            _obs, reward, done, _info = gym.step(
                format_react(call["name"], call["args"], "查询")
            )
            self.assertFalse(done)
            self.assertEqual(reward, 0.0)
        _obs, reward, done, _info = gym.step(
            format_react("finish", {"reply": result["reply"]}, "回复")
        )
        self.assertTrue(done)
        return reward


def _post(port: int, path: str, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=5) as response:
        return json.loads(response.read().decode("utf-8"))


def _get(port: int, path: str) -> dict:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as response:
        return json.loads(response.read().decode("utf-8"))


if __name__ == "__main__":
    unittest.main()
