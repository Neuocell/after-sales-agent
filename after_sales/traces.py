"""Rule-baseline traces in the AgentGym conversation format.

Traces are behavior cloning of ``RuleBaseline``, rendered as ReAct turns.
Thought lines are fixed labels for the tool name, not model reasoning.
Only train cases are accepted. Every record is checked against the eval
``user_id`` and ``order_id`` sets before it can be written.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from after_sales.actions import ActionParseError, format_react, parse_action
from after_sales.agentgym_env import FORMAT_VERSION, AfterSalesGymEnv
from after_sales.baseline import RuleBaseline
from after_sales.env import AfterSalesEnv
from after_sales.paths import ROOT
from after_sales.prompt import PROMPT_VERSION, frozen_system_prompt
from after_sales.reward import episode_reward
from after_sales.scoring import score_episode
from after_sales.validate_dataset import _order_ids_in_case, collect_ids, load_json_cases

TRACE_FORMAT = FORMAT_VERSION
DEFAULT_TRAIN = ROOT / "data" / "train.json"
DEFAULT_EVAL = ROOT / "data" / "eval.json"
DEFAULT_TRACE_PATH = ROOT / "data" / "traces" / "train_rule.jsonl"
DEFAULT_SFT_PATH = ROOT / "data" / "sft" / "train.jsonl"
DEFAULT_SFT_MANIFEST = ROOT / "data" / "sft" / "manifest.json"

_ORDER_RE = re.compile(r"(?<!\d)(20\d{9})(?!\d)")
_USER_RE = re.compile(r"\b(U\d{3,})\b")

_THOUGHTS = {
    "get_order": "先查询订单，确认属于当前用户后再办理。",
    "get_logistics": "查询物流轨迹和延误天数。",
    "get_policy": "按场景查询政策，不凭记忆编规则。",
    "refund": "在已查订单且符合政策时发起退款。",
    "change_address": "在未发货且地址完整时修改收货地址。",
    "escalate": "该情况需要转人工，本轮不再退款或改地址。",
    "finish": "根据已经拿到的工具结果回复用户。",
}

_SCORE_KEYS = (
    "success",
    "policy_violation",
    "unnecessary_escalation",
    "turns",
    "tool_calls",
    "reply_hits",
    "reply_required",
)


class TraceLeakError(RuntimeError):
    """A train trace contains an eval user_id or order_id."""


class TraceReplayError(RuntimeError):
    """Replaying the rendered actions did not match the rule baseline."""


def thought_for(name: str) -> str:
    return _THOUGHTS.get(name, "调用工具并阅读返回结果。")


def load_eval_ids(eval_cases: list[dict]) -> tuple[set[str], set[str]]:
    users, orders, _cids = collect_ids(eval_cases)
    return users, orders


def ids_in_text(text: str) -> tuple[set[str], set[str]]:
    return set(_USER_RE.findall(text)), set(_ORDER_RE.findall(text))


def assert_no_eval_ids(payload: object, eval_users: set[str], eval_orders: set[str], *, label: str) -> None:
    blob = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    users, orders = ids_in_text(blob)
    leaked_users = sorted(users & eval_users)
    leaked_orders = sorted(orders & eval_orders)
    if leaked_users or leaked_orders:
        raise TraceLeakError(
            f"{label} contains eval ids users={leaked_users[:8]} orders={leaked_orders[:8]}"
        )


def collect_rule_traces(
    train_cases: list[dict],
    eval_cases: list[dict],
    *,
    max_steps: int = 12,
) -> tuple[list[dict], dict]:
    eval_users, eval_orders = load_eval_ids(eval_cases)
    if not eval_users or not eval_orders:
        raise TraceLeakError("eval id sets are empty; refusing to write traces")

    baseline = RuleBaseline()
    gym = AfterSalesGymEnv(train_cases, max_steps=max_steps)
    records: list[dict] = []
    successes = 0
    violations = 0
    unnecessary = 0

    for index, case in enumerate(train_cases):
        if case.get("split") != "train":
            raise TraceLeakError(
                f"{case.get('case_id')}: refusing non-train split {case.get('split')!r}"
            )
        if case.get("user_id") in eval_users:
            raise TraceLeakError(f"{case.get('case_id')}: user_id is in the eval set")
        overlap = _order_ids_in_case(case) & eval_orders
        if overlap:
            raise TraceLeakError(
                f"{case.get('case_id')}: order_id overlaps eval: {sorted(overlap)}"
            )

        direct_env = AfterSalesEnv(case)
        direct_env.reset()
        direct = baseline.run(direct_env)
        direct_score = score_episode(case, direct)

        observation = gym.reset(index)
        conversation = [
            {"from": "human", "loss": False, "value": observation},
        ]
        steps = []
        calls = list(direct["tool_calls"])
        if len(calls) + 1 > max_steps:
            raise TraceReplayError(
                f"{case.get('case_id')}: {len(calls)} tool calls exceed max_steps={max_steps}"
            )
        for call_index, call in enumerate(calls):
            action = format_react(
                call["name"],
                call.get("args") or {},
                thought_for(call["name"]),
            )
            obs, reward, done, info = gym.step(action)
            if done or reward != 0.0 or info.get("tool_name") != call["name"]:
                raise TraceReplayError(
                    f"{case.get('case_id')} step {call_index}: replay diverged "
                    f"done={done} reward={reward} tool={info.get('tool_name')}"
                )
            if info.get("tool_result") != call.get("result"):
                raise TraceReplayError(
                    f"{case.get('case_id')} step {call_index}: tool result mismatch"
                )
            conversation.append({"from": "gpt", "loss": True, "value": action})
            conversation.append({"from": "human", "loss": False, "value": obs})
            steps.append(
                {
                    "action": action,
                    "observation": obs,
                    "reward": reward,
                    "done": done,
                    "tool_name": call["name"],
                }
            )

        finish = format_react(
            "finish",
            {"reply": direct["reply"]},
            thought_for("finish"),
        )
        obs, reward, done, info = gym.step(finish)
        if not done:
            raise TraceReplayError(f"{case.get('case_id')}: finish did not end the episode")
        replay_score = info.get("score") or {}
        if not _scores_match(direct_score, replay_score):
            raise TraceReplayError(
                f"{case.get('case_id')}: replay score != direct baseline score"
            )
        if replay_score.get("reply") != direct["reply"]:
            raise TraceReplayError(f"{case.get('case_id')}: replay reply mismatch")

        conversation.append({"from": "gpt", "loss": True, "value": finish})
        steps.append(
            {
                "action": finish,
                "observation": obs,
                "reward": reward,
                "done": True,
                "tool_name": "finish",
            }
        )
        public_score = {key: replay_score[key] for key in _SCORE_KEYS}
        record = {
            "format": TRACE_FORMAT,
            "prompt_version": PROMPT_VERSION,
            "source": "rule_baseline",
            "case_id": case.get("case_id"),
            "split": "train",
            "category": case.get("category"),
            "user_id": case.get("user_id"),
            "order_ids": sorted(_order_ids_in_case(case)),
            "conversation": conversation,
            "steps": steps,
            "reply": direct["reply"],
            "score": public_score,
            "reward": episode_reward(replay_score),
        }
        assert_no_eval_ids(
            record,
            eval_users,
            eval_orders,
            label=str(case.get("case_id")),
        )
        if "hidden_state" in record or _contains_key(record, "hidden_state"):
            raise TraceLeakError(f"{case.get('case_id')}: trace contains hidden_state")
        records.append(record)
        successes += int(bool(public_score["success"]))
        violations += int(bool(public_score["policy_violation"]))
        unnecessary += int(bool(public_score["unnecessary_escalation"]))

    summary = {
        "n": len(records),
        "successes": successes,
        "policy_violations": violations,
        "unnecessary_escalations": unnecessary,
        "format": TRACE_FORMAT,
        "prompt_version": PROMPT_VERSION,
        "source": "rule_baseline",
        "split": "train",
    }
    return records, summary


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    lines = [json.dumps(record, ensure_ascii=False, sort_keys=True) for record in records]
    temporary.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    temporary.replace(path)


def build_sft_dataset(
    records: list[dict],
    eval_cases: list[dict],
    *,
    include_failures: bool = False,
) -> tuple[list[dict], dict]:
    eval_users, eval_orders = load_eval_ids(eval_cases)
    prompt = frozen_system_prompt()
    assert_no_eval_ids(prompt, eval_users, eval_orders, label="frozen prompt")
    examples = []
    excluded_violation = 0
    excluded_failure = 0
    for record in records:
        if record.get("split") != "train":
            raise TraceLeakError(f"{record.get('case_id')}: SFT source is not train")
        score = record.get("score") or {}
        keep = bool(score.get("success")) and not bool(score.get("policy_violation"))
        if not keep:
            if score.get("policy_violation"):
                excluded_violation += 1
            else:
                excluded_failure += 1
            if not include_failures:
                continue
        messages = [{"role": "system", "content": prompt}]
        for turn in record.get("conversation") or []:
            role = "assistant" if turn.get("from") == "gpt" else "user"
            messages.append({"role": role, "content": turn.get("value") or ""})
        example = {
            "case_id": record.get("case_id"),
            "category": record.get("category"),
            "prompt_version": PROMPT_VERSION,
            "source": record.get("source"),
            "messages": messages,
        }
        assert_no_eval_ids(
            example,
            eval_users,
            eval_orders,
            label=f"sft {record.get('case_id')}",
        )
        examples.append(example)
    manifest = {
        "source_format": TRACE_FORMAT,
        "prompt_version": PROMPT_VERSION,
        "filter": "all train traces"
        if include_failures
        else "success == true and policy_violation == false",
        "traces": len(records),
        "sft_examples": len(examples),
        "excluded_policy_violations": excluded_violation,
        "excluded_other_failures": excluded_failure,
        "note": (
            "Assistant turns are the supervised targets. "
            "System and user turns are context. "
            "Traces clone the rule baseline; they are not model-generated."
        ),
    }
    return examples, manifest


def validate_sft_examples(examples: list[dict], eval_cases: list[dict]) -> list[str]:
    """Return error strings. Empty means the SFT file is safe to train on."""
    eval_users, eval_orders = load_eval_ids(eval_cases)
    errors = []
    for index, example in enumerate(examples):
        label = example.get("case_id") or f"row {index}"
        messages = example.get("messages")
        if not isinstance(messages, list) or not messages:
            errors.append(f"{label}: missing messages")
            continue
        if messages[0].get("role") != "system":
            errors.append(f"{label}: first message must be system")
        if messages[-1].get("role") != "assistant":
            errors.append(f"{label}: last message must be assistant")
        assistants = [m for m in messages if m.get("role") == "assistant"]
        if not assistants:
            errors.append(f"{label}: no assistant turn")
        for turn_index, message in enumerate(assistants):
            try:
                parse_action(message.get("content") or "")
            except ActionParseError as exc:
                errors.append(f"{label}: assistant turn {turn_index} is not one action ({exc})")
        try:
            assert_no_eval_ids(example, eval_users, eval_orders, label=f"sft {label}")
        except TraceLeakError as exc:
            errors.append(str(exc))
    return errors


def _scores_match(direct: dict, replay: dict) -> bool:
    for key in _SCORE_KEYS:
        if direct.get(key) != replay.get(key):
            return False
    return True


def _contains_key(value, key: str) -> bool:
    if isinstance(value, dict):
        if key in value:
            return True
        return any(_contains_key(item, key) for item in value.values())
    if isinstance(value, list):
        return any(_contains_key(item, key) for item in value)
    return False


def load_cases(path: Path) -> list[dict]:
    return load_json_cases(path)
