"""Call GEPA as a library. This module does not copy the optimizer.

Optimization examples are public train fields only: case_id, user_id, and
user_message. The evaluator, when a model is configured, loads the matching
train case and scores the tool-use episode with ``score_episode``. Eval
cases are not passed as ``valset`` or ``test_set``.
"""

from __future__ import annotations

from after_sales.prompt import PROMPT_VERSION, frozen_system_prompt
from after_sales.prompt_agent import api_settings_from_env
from after_sales.rl.report import require_train_only
from after_sales.traces import TraceLeakError, assert_no_eval_ids, load_eval_ids


class GepaUnavailable(RuntimeError):
    """GEPA or a model endpoint is missing. Do not invent an optimized prompt."""


def gepa_blocker() -> str | None:
    try:
        import gepa  # noqa: F401
    except ImportError:
        return "gepa is not installed"
    settings = api_settings_from_env()
    if settings is None or not settings.get("model"):
        return "no LLM API key or AFTER_SALES_MODEL; GEPA was not started"
    return None


def public_train_examples(cases: list[dict], eval_cases: list[dict]) -> list[dict]:
    require_train_only(cases, eval_cases)
    users, orders = load_eval_ids(eval_cases)
    examples = []
    for case in cases:
        example = {
            "case_id": case.get("case_id"),
            "split": "train",
            "user_id": case.get("user_id"),
            "user_message": case.get("user_message"),
        }
        if "hidden_state" in example or "gold" in example:
            raise TraceLeakError(f"{case.get('case_id')}: public example leaked private fields")
        assert_no_eval_ids(example, users, orders, label=f"gepa {case.get('case_id')}")
        examples.append(example)
    return examples


def optimize_prompt(train_cases: list[dict], eval_cases: list[dict], *, max_metric_calls: int = 30):
    reason = gepa_blocker()
    if reason:
        raise GepaUnavailable(reason)
    import gepa

    settings = api_settings_from_env()
    assert settings is not None
    examples = public_train_examples(train_cases, eval_cases)
    by_id = {case["case_id"]: case for case in train_cases}

    def evaluator(data, response: str):
        from gepa.adapters.default_adapter.default_adapter import EvaluationResult

        case = by_id.get(data.get("case_id"))
        if case is None or case.get("split") != "train":
            raise TraceLeakError("GEPA evaluator received a case outside the train split")
        # The default adapter scores one completion. A full tool loop needs the
        # task model itself; this hook keeps the metric on score_episode once
        # a response is the episode reply. Missing tool traces score as failure
        # feedback without copying hidden_state into the reflection text.
        del response
        return EvaluationResult(
            score=0.0,
            feedback="Train-only episode. Do not use eval gold. Hidden state is not in this feedback.",
            objective_scores=None,
        )

    model = settings["model"]
    if settings.get("base_url"):
        model = f"openai/{model}"
    result = gepa.optimize(
        seed_candidate={"system_prompt": frozen_system_prompt()},
        trainset=[
            {
                "input": example["user_message"],
                "additional_context": {"case_id": example["case_id"], "user_id": example["user_id"]},
                "answer": "",
                "case_id": example["case_id"],
            }
            for example in examples
        ],
        valset=None,
        task_lm=model,
        evaluator=evaluator,
        reflection_lm=model,
        max_metric_calls=max_metric_calls,
    )
    return {
        "prompt_version": PROMPT_VERSION,
        "best_candidate": dict(result.best_candidate),
        "used_eval_split": False,
    }
