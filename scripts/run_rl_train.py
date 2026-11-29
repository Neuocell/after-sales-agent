#!/usr/bin/env python3
"""GRPO-style tool-use training entry point.

The rollout and the reward stay in this repository. The parameter update
is PyTRIO's ``importance_sampling`` loss, the same loop shape as
agentic-rl-lab's Search-R1 chapter. Without PyTRIO this command does not
train and does not write a loss.

``--check-harness`` rolls the rule baseline and an always-refund policy
over the train split, checks group advantages, and prints those rewards.
That is a wiring check, not a trained model.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from after_sales.rl.datum import SampledTurn, build_loss_arrays  # noqa: E402
from after_sales.rl.report import dumps_summary, harness_check  # noqa: E402
from after_sales.traces import (  # noqa: E402
    DEFAULT_EVAL,
    DEFAULT_TRAIN,
    TraceLeakError,
    load_cases,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tool-use GRPO entry point for after-sales.")
    parser.add_argument("--check-harness", action="store_true")
    parser.add_argument("--cases", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--eval", type=Path, default=DEFAULT_EVAL)
    parser.add_argument("--limit", type=int, default=0, help="Train cases to check. 0 means all.")
    parser.add_argument("--max-steps", type=int, default=0, help="GRPO steps. Required to train.")
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--base-model", default="")
    parser.add_argument("--learning-rate", type=float, default=4e-5)
    args = parser.parse_args(argv)

    if args.cases.resolve() == args.eval.resolve():
        sys.stderr.write("refusing to train on the eval file\n")
        return 1
    try:
        train_cases = load_cases(args.cases)
        eval_cases = load_cases(args.eval)
    except OSError as exc:
        sys.stderr.write(f"{exc}\n")
        return 1

    if args.check_harness:
        limit = args.limit if args.limit > 0 else None
        try:
            report = harness_check(train_cases, eval_cases, limit=limit)
        except TraceLeakError as exc:
            sys.stderr.write(f"{exc}\n")
            return 1
        sys.stdout.write(dumps_summary(report) + "\n")
        sys.stdout.write("harness check only: no training ran, no training loss was produced\n")
        return 0

    reason = _training_blocker(args)
    if reason:
        sys.stderr.write(reason + "\n")
        sys.stderr.write("No RL training ran. No training loss or eval comparison was produced.\n")
        return 3
    try:
        return run_grpo(args, train_cases)
    except Exception as exc:
        sys.stderr.write(f"RL training stopped: {exc}\n")
        sys.stderr.write("No completed training metrics were produced.\n")
        return 1


def _training_blocker(args: argparse.Namespace) -> str | None:
    if args.max_steps <= 0:
        return "Pass --max-steps to train, or --check-harness to verify the loop without a model."
    if args.group_size < 2:
        return "GRPO needs --group-size of at least 2."
    if not args.base_model:
        return "Pass --base-model. No training client was created."
    try:
        import pytrio  # noqa: F401
    except ImportError:
        return (
            "pytrio is not installed. The lab update loop is "
            "ServiceClient + importance_sampling. No local verl/OpenRLHF run was started."
        )
    return None


def run_grpo(args: argparse.Namespace, train_cases: list[dict]) -> int:
    """PyTRIO GRPO loop. Caller has already confirmed pytrio imports.

    Each step samples ``group_size`` trajectories per train case, scores
    them with the frozen reward, centers advantages inside the group, and
    calls ``forward_backward(..., loss_fn='importance_sampling')`` only when
    some advantage is non-zero. Printed trainer metrics are the values
    PyTRIO returns. This function does not synthesize them.
    """
    import asyncio

    import pytrio as trio

    from after_sales.agentgym_env import AfterSalesGymEnv
    from after_sales.rl.advantage import assign_group_advantages
    from after_sales.rl.report import require_train_only
    from after_sales.rl.rollout import rollout_sampled

    require_train_only(train_cases, load_cases(args.eval))
    service = trio.ServiceClient()
    training_client = service.create_lora_training_client(
        base_model=args.base_model,
        rank=8,
        seed=0,
    )
    tokenizer = training_client.get_tokenizer()
    adam = trio.AdamParams(learning_rate=args.learning_rate, beta1=0.9, beta2=0.95)
    gym = AfterSalesGymEnv(train_cases, max_steps=8)
    sys.stdout.write(
        f"# pytrio client ready model={args.base_model} steps={args.max_steps} "
        "loss=importance_sampling\n"
    )

    def encode_text(text: str) -> list[int]:
        encoded = tokenizer.encode(text, add_special_tokens=False)
        if hasattr(encoded, "tolist"):
            encoded = encoded.tolist()
        if encoded and isinstance(encoded[0], list):
            encoded = encoded[0]
        return [int(token) for token in encoded]

    def complete_factory(sampling_client, seed: int):
        counter = {"n": 0}

        def complete(prompt_tokens: list[int]):
            params = trio.SamplingParams(
                max_tokens=256,
                temperature=1.0,
                seed=seed + counter["n"],
            )
            counter["n"] += 1
            response = asyncio.run(
                sampling_client.sample_async(
                    prompt=trio.ModelInput.from_ints(prompt_tokens),
                    num_samples=1,
                    sampling_params=params,
                    return_text=True,
                )
            )
            sequence = response.sequences[0]
            tokens = [int(token) for token in sequence.tokens]
            logprobs = [float(value) for value in sequence.logprobs]
            text = sequence.text
            if text is None:
                text = tokenizer.decode(tokens, skip_special_tokens=True)
            return text, tokens, logprobs

        return complete

    for step in range(args.max_steps):
        sampling_client = training_client.save_weights_and_get_sampling_client()
        start = step % len(train_cases)
        group = []
        sampled_turns = []
        for offset in range(args.group_size):
            # Same train case, different sample seeds. Identical rewards make
            # every advantage 0 and the update below is skipped.
            trajectory, turns = rollout_sampled(
                gym,
                start,
                complete_factory(sampling_client, seed=step * 1000 + offset),
                encode_text,
            )
            group.append(trajectory)
            sampled_turns.append(turns)
        assign_group_advantages(group)
        datums = [
            pytrio_datum(turns, trajectory.advantage)
            for trajectory, turns in zip(group, sampled_turns)
            if turns
        ]
        rewards = [item.reward for item in group]
        sys.stdout.write(
            f"step={step + 1}/{args.max_steps} "
            f"mean_reward={sum(rewards) / len(rewards):.3f} "
            f"nonzero_advantage={sum(item.advantage != 0.0 for item in group)}\n"
        )
        if not any(item.advantage != 0.0 for item in group):
            sys.stdout.write("update skipped: group advantages are all 0\n")
            continue
        result = training_client.forward_backward(
            datums,
            loss_fn="importance_sampling",
        ).result()
        training_client.optim_step(adam).result()
        metrics = {key: value for key, value in dict(result.metrics).items()}
        sys.stdout.write(json.dumps(metrics, ensure_ascii=False, sort_keys=True) + "\n")
    return 0


def pytrio_datum(turns: list[SampledTurn], advantage: float):
    """Build a PyTRIO Datum. Importing pytrio is the caller's job."""
    import numpy as np
    import pytrio as trio

    arrays = build_loss_arrays(turns, advantage)
    return trio.Datum(
        model_input=trio.ModelInput.from_ints(arrays["input_tokens"]),
        loss_fn_inputs={
            "target_tokens": np.asarray(arrays["target_tokens"], dtype=np.int64),
            "logprobs": np.asarray(arrays["logprobs"], dtype=np.float32),
            "advantages": np.asarray(arrays["advantages"], dtype=np.float32),
        },
    )


if __name__ == "__main__":
    raise SystemExit(main())
