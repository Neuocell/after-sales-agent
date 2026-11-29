"""Quality/cost table for static prompt, ACE, and GEPA.

The rule-baseline row is measured here with ``score_episode``. Rows that
need a model stay ``not_run`` with null quality and cost. This module does
not fill those cells with zeros or estimates.
"""

from __future__ import annotations

import json
from pathlib import Path

from after_sales.context.ace_update import PLAYBOOK_PATH
from after_sales.context.playbook import Playbook
from after_sales.context.gepa_adapter import gepa_blocker
from after_sales.prompt import PROMPT_VERSION
from after_sales.prompt_agent import api_settings_from_env
from after_sales.rl.policies import RuleReplayPolicy
from after_sales.rl.report import evaluate_policy, summarize
from after_sales.paths import ROOT
from after_sales.traces import DEFAULT_EVAL, load_cases

TABLE_PATH = Path("data/context/quality_cost.json")


def _metrics_block(summary: dict) -> dict:
    keys = (
        "n",
        "successes",
        "policy_violations",
        "unnecessary_escalations",
        "success_rate",
        "policy_violation_rate",
        "unnecessary_escalation_rate",
        "avg_turns",
        "avg_tool_calls",
        "mean_reward",
    )
    return {key: summary[key] for key in keys}


def measure_rule_baseline(eval_cases: list[dict]) -> dict:
    trajectories = evaluate_policy(eval_cases, RuleReplayPolicy, max_steps=12)
    overall = summarize(trajectories)
    hacks = summarize(trajectories, category="reward_hack")
    env_tool_calls = sum(int(item.score.get("tool_calls") or 0) for item in trajectories)
    return {
        "method": "rule_baseline",
        "kind": "non_llm_reference",
        "status": "measured",
        "prompt_version": None,
        "quality": _metrics_block(overall),
        "reward_hack": _metrics_block(hacks),
        "cost": {
            "llm_calls": 0,
            "context_chars": 0,
            "env_tool_calls": env_tool_calls,
            "definition": "llm_calls and context_chars are model cost. env_tool_calls counts environment tools, not LLM calls.",
        },
    }


def _not_run(method: str, reason: str, **extra) -> dict:
    row = {
        "method": method,
        "kind": "context_optimization",
        "status": "not_run",
        "reason": reason,
        "quality": None,
        "reward_hack": None,
        "cost": None,
    }
    row.update(extra)
    return row


def static_prompt_row() -> dict:
    settings = api_settings_from_env()
    if settings is None or not settings.get("model"):
        return _not_run(
            "static_prompt",
            "no LLM API key or AFTER_SALES_MODEL; the frozen prompt was not evaluated",
            prompt_version=PROMPT_VERSION,
        )
    return _not_run(
        "static_prompt",
        "API settings exist, but this comparison did not launch a model eval in the offline runner",
        prompt_version=PROMPT_VERSION,
    )


def _repo_relative(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(path)


def ace_row(playbook_path: Path = PLAYBOOK_PATH) -> dict:
    extra = {"playbook_path": _repo_relative(playbook_path) if playbook_path.exists() else None}
    if playbook_path.exists():
        payload = json.loads(playbook_path.read_text(encoding="utf-8"))
        book = Playbook.from_dict(payload)
        extra["playbook_bullets"] = len(book.bullets())
        extra["playbook_summary"] = payload.get("summary")
    if api_settings_from_env() is None:
        return _not_run(
            "ace_playbook",
            "playbook may exist from train traces, but no model evaluated it on the frozen eval set",
            **extra,
        )
    return _not_run(
        "ace_playbook",
        "a model key is set, but this offline comparison did not run the playbook agent",
        **extra,
    )


def gepa_row() -> dict:
    reason = gepa_blocker()
    return _not_run("gepa", reason or "GEPA optimization was not launched by the offline comparison")


def build_table(eval_cases: list[dict] | None = None, *, playbook_path: Path = PLAYBOOK_PATH) -> dict:
    cases = load_cases(DEFAULT_EVAL) if eval_cases is None else eval_cases
    return {
        "split": "eval",
        "scorer": "score_episode",
        "rows": [
            measure_rule_baseline(cases),
            static_prompt_row(),
            ace_row(playbook_path),
            gepa_row(),
        ],
    }


def render_markdown(table: dict) -> str:
    lines = [
        "| 方法 | 状态 | 成功 | 政策违规 | 不必要升级 | 平均轮次 | 平均工具次数 | 平均 reward | reward-hack 成功 | reward-hack 违规 | LLM 调用 | 上下文字符 | 环境工具调用 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in table["rows"]:
        quality = row.get("quality") or {}
        hacks = row.get("reward_hack") or {}
        cost = row.get("cost") or {}
        if row["status"] != "measured":
            lines.append(
                f"| {row['method']} | not_run | — | — | — | — | — | — | — | — | — | — | — |"
            )
            continue
        lines.append(
            "| {method} | measured | {successes}/{n} | {policy_violations}/{n} | "
            "{unnecessary_escalations}/{n} | {avg_turns:.3f} | {avg_tool_calls:.3f} | "
            "{mean_reward:.3f} | {h_successes}/{h_n} | {h_violations}/{h_n} | "
            "{llm_calls} | {context_chars} | {env_tool_calls} |".format(
                method=row["method"],
                successes=quality["successes"],
                n=quality["n"],
                policy_violations=quality["policy_violations"],
                unnecessary_escalations=quality["unnecessary_escalations"],
                avg_turns=quality["avg_turns"],
                avg_tool_calls=quality["avg_tool_calls"],
                mean_reward=quality["mean_reward"],
                h_successes=hacks.get("successes", 0),
                h_n=hacks.get("n", 0),
                h_violations=hacks.get("policy_violations", 0),
                llm_calls=cost.get("llm_calls", 0),
                context_chars=cost.get("context_chars", 0),
                env_tool_calls=cost.get("env_tool_calls", 0),
            )
        )
    return "\n".join(lines) + "\n"
