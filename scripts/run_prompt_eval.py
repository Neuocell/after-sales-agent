#!/usr/bin/env python3
"""Evaluate the frozen-prompt tool-use agent on the frozen eval set.

Requires an OpenAI-compatible chat endpoint. This script does not invent
scores when no key or model is configured.

Environment:
  AFTER_SALES_API_KEY or OPENAI_API_KEY
  AFTER_SALES_MODEL (required once a key is set)
  AFTER_SALES_API_BASE or OPENAI_BASE_URL (optional)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from after_sales.agentgym_env import AfterSalesGymEnv  # noqa: E402
from after_sales.eval_runner import (  # noqa: E402
    format_report,
    load_cases,
    resolve_cases_path,
)
from after_sales.prompt import PROMPT_VERSION, frozen_system_prompt  # noqa: E402
from after_sales.prompt_agent import (  # noqa: E402
    PromptBaselineUnavailable,
    api_settings_from_env,
    openai_compatible_complete,
    run_episode,
)
from after_sales.scoring import aggregate_metrics  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the frozen-prompt tool-use baseline on the eval set."
    )
    parser.add_argument("cases", nargs="?", default=None)
    parser.add_argument("--samples", action="store_true")
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument("--show-prompt", action="store_true")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    args = parser.parse_args(argv)

    if args.show_prompt:
        sys.stdout.write(frozen_system_prompt())
        return 0

    settings = api_settings_from_env()
    if settings is None:
        sys.stderr.write(
            "No LLM API key is set (AFTER_SALES_API_KEY or OPENAI_API_KEY).\n"
            "The prompt baseline was not run. No metrics were produced.\n"
            f"Frozen prompt version: {PROMPT_VERSION}\n"
        )
        return 3
    model = args.model or settings["model"]
    base_url = args.base_url or settings["base_url"]
    if not model:
        sys.stderr.write(
            "AFTER_SALES_MODEL is not set. Pass --model. "
            "No prompt-baseline metrics were produced.\n"
        )
        return 3

    class _Args:
        samples = args.samples
        cases = args.cases

    cases_path = resolve_cases_path(_Args())
    if not cases_path.exists():
        sys.stderr.write(f"case file not found: {cases_path}\n")
        return 1
    cases = load_cases(cases_path)
    prompt = frozen_system_prompt()
    gym = AfterSalesGymEnv(cases, max_steps=args.max_steps)

    def complete(messages: list[dict]) -> str:
        return openai_compatible_complete(
            messages,
            base_url=base_url,
            api_key=settings["api_key"],
            model=model,
        )

    sys.stdout.write(
        f"# file: {cases_path}  n={len(cases)}  prompt={PROMPT_VERSION}  model={model}\n"
    )
    rows = []
    try:
        for idx in range(len(cases)):
            rows.append(run_episode(gym, idx, complete, prompt=prompt))
    except PromptBaselineUnavailable as exc:
        sys.stderr.write(str(exc) + "\n")
        return 3
    except Exception as exc:
        sys.stderr.write(f"prompt baseline stopped: {exc}\n")
        sys.stderr.write("Partial rows were not reported as a finished eval.\n")
        return 1
    metrics = aggregate_metrics(rows)
    sys.stdout.write(format_report(rows, metrics, verbose=args.verbose or len(cases) <= 12))
    if metrics["policy_violations"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
