#!/usr/bin/env python3
"""LoRA supervised fine-tune on data/sft/train.jsonl.

This is a real training entry point for a CUDA machine with torch,
transformers, and peft installed. It does not download a model or start
training unless those imports succeed and CUDA is available.

``--prepare-only`` checks the jsonl (roles, one action per assistant
turn, no eval user_id or order_id) and prints the example count. That
path does not produce training metrics.

Assistant tokens are the labels. System and user tokens are masked to -100.
The script does not score the frozen eval set; after a real training run,
serve the checkpoint and call scripts/run_prompt_eval.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from after_sales.traces import (  # noqa: E402
    DEFAULT_EVAL,
    DEFAULT_SFT_PATH,
    load_cases,
    validate_sft_examples,
)


def _load_examples(path: Path) -> list[dict]:
    examples = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            examples.append(json.loads(line))
    return examples


def prepare(path: Path, eval_path: Path) -> int:
    if not path.exists():
        sys.stderr.write(f"sft file not found: {path}\n")
        sys.stderr.write("run python3 scripts/build_sft.py first\n")
        return 1
    examples = _load_examples(path)
    errors = validate_sft_examples(examples, load_cases(eval_path))
    if errors:
        sys.stderr.write(f"sft file is not trainable: {len(errors)} errors\n")
        for error in errors[:20]:
            sys.stderr.write(f"  {error}\n")
        return 1
    sys.stdout.write(
        json.dumps(
            {"sft_examples": len(examples), "path": str(path), "status": "ready"},
            ensure_ascii=False,
            sort_keys=True,
        )
        + "\n"
    )
    sys.stdout.write("prepare-only: no training ran, no training metrics were produced\n")
    return 0


def train(args: argparse.Namespace) -> int:
    try:
        import torch
        from peft import LoraConfig, TaskType, get_peft_model
        from torch.utils.data import Dataset
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        sys.stderr.write(f"SFT dependencies are not installed ({exc}).\n")
        sys.stderr.write("Install torch, transformers, and peft on a CUDA machine.\n")
        sys.stderr.write("No training ran. No training metrics were produced.\n")
        return 3
    if not torch.cuda.is_available():
        sys.stderr.write("No CUDA GPU is available.\n")
        sys.stderr.write("Refusing to claim an SFT run. No training metrics were produced.\n")
        return 3

    examples = _load_examples(args.data)
    errors = validate_sft_examples(examples, load_cases(args.eval))
    if errors:
        sys.stderr.write(f"sft file is not trainable: {len(errors)} errors\n")
        return 1

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model)
    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            target_modules=[item.strip() for item in args.target_modules.split(",") if item.strip()],
        ),
    )

    class SFTDataset(Dataset):
        def __len__(self) -> int:
            return len(examples)

        def __getitem__(self, index: int) -> dict:
            input_ids, labels = _encode(tokenizer, examples[index]["messages"], args.max_length)
            return {"input_ids": input_ids, "labels": labels}

    def collate(features: list[dict]) -> dict:
        width = max(len(feature["input_ids"]) for feature in features)
        pad_id = tokenizer.pad_token_id
        input_ids, attention_mask, labels = [], [], []
        for feature in features:
            pad = width - len(feature["input_ids"])
            input_ids.append(feature["input_ids"] + [pad_id] * pad)
            attention_mask.append([1] * len(feature["input_ids"]) + [0] * pad)
            labels.append(feature["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(output),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            learning_rate=args.lr,
            logging_steps=10,
            save_strategy="epoch",
            report_to=[],
            fp16=True,
            remove_unused_columns=False,
        ),
        train_dataset=SFTDataset(),
        data_collator=collate,
    )
    result = trainer.train()
    trainer.save_model(str(output / "adapter"))
    tokenizer.save_pretrained(str(output / "adapter"))
    metrics = {key: _jsonable(value) for key, value in result.metrics.items()}
    metrics["model"] = args.model
    metrics["examples"] = len(examples)
    (output / "train_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    sys.stdout.write(json.dumps(metrics, ensure_ascii=False, sort_keys=True) + "\n")
    sys.stdout.write(
        "Training metrics above are optimizer stats only. "
        "Score the checkpoint with scripts/run_prompt_eval.py; "
        "this script did not run the frozen eval set.\n"
    )
    return 0


def _encode(tokenizer, messages: list[dict], max_length: int) -> tuple[list[int], list[int]]:
    input_ids: list[int] = []
    labels: list[int] = []
    bos = tokenizer.bos_token_id
    if bos is not None:
        input_ids.append(bos)
        labels.append(-100)
    for message in messages:
        header_ids = tokenizer.encode(
            f"<|{message['role']}|>\n",
            add_special_tokens=False,
        )
        body_ids = tokenizer.encode(
            (message.get("content") or "") + "<|end|>\n",
            add_special_tokens=False,
        )
        input_ids.extend(header_ids + body_ids)
        if message.get("role") == "assistant":
            labels.extend([-100] * len(header_ids) + body_ids)
        else:
            labels.extend([-100] * (len(header_ids) + len(body_ids)))
    return input_ids[:max_length], labels[:max_length]


def _jsonable(value):
    if isinstance(value, float):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return str(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LoRA SFT for the after-sales agent.")
    parser.add_argument("--data", type=Path, default=DEFAULT_SFT_PATH)
    parser.add_argument("--eval", type=Path, default=DEFAULT_EVAL)
    parser.add_argument("--model", default=None, help="Hugging Face model id. Required to train.")
    parser.add_argument("--output", default="outputs/sft")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument(
        "--target-modules",
        default="q_proj,k_proj,v_proj,o_proj",
        help="Comma-separated LoRA module names.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Validate the SFT jsonl and exit. Does not train.",
    )
    args = parser.parse_args(argv)
    if args.prepare_only:
        return prepare(args.data, args.eval)
    if not args.model:
        sys.stderr.write("Pass --model, or use --prepare-only. No training metrics were produced.\n")
        return 3
    return train(args)


if __name__ == "__main__":
    raise SystemExit(main())
