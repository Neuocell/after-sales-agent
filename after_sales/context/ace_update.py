"""Update an ACE playbook from train traces only.

The reflector below does not call a model. It reads public train-trace
fields (user text, category, and the existing score flags) and emits a few
ADD operations. It does not open the eval set and does not read eval gold.
A later curator with an API key can replace this reflector; the merge stays
the deterministic ``Playbook.apply_delta``.
"""

from __future__ import annotations

import json
from pathlib import Path

from after_sales.context.playbook import DeltaOperation, Playbook
from after_sales.paths import ROOT
from after_sales.traces import (
    DEFAULT_EVAL,
    DEFAULT_TRACE_PATH,
    TraceLeakError,
    assert_no_eval_ids,
    load_cases,
    load_eval_ids,
)

PLAYBOOK_PATH = ROOT / "data" / "playbook" / "train_ace.json"

PARTIAL_BULLET = "用户只要求退其中一件商品时，只退该商品对应的金额，不要把订单剩余可退余额全部退掉。"
LOGISTICS_BULLET = "物流投诉里，如果政策窗口或延误天数不满足退款条件，就拒绝退款，不要因为用户催促而退全额。"
NO_ORDER_BULLET = "用户没有给出订单号时，不要调用退款或改地址，先索要本人订单号。"


def load_trace_records(path: Path) -> list[dict]:
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def _user_text(record: dict) -> str:
    for turn in record.get("conversation") or []:
        if turn.get("from") == "human":
            return str(turn.get("value") or "")
    return ""


def propose_deltas(records: list[dict]) -> tuple[list[DeltaOperation], dict]:
    partial = 0
    logistics = 0
    no_order = 0
    violations = 0
    for record in records:
        if record.get("split") != "train":
            raise TraceLeakError(
                f"{record.get('case_id')}: playbook update refused split {record.get('split')!r}"
            )
        score = record.get("score") or {}
        text = _user_text(record)
        if score.get("policy_violation"):
            violations += 1
            if "不用退" in text or "只要退" in text:
                partial += 1
            if record.get("category") == "logistics_delay":
                logistics += 1
        if int(score.get("tool_calls") or 0) == 0 and "订单号" in str(record.get("reply") or ""):
            no_order += 1
    operations: list[DeltaOperation] = []
    if partial:
        operations.append(
            DeltaOperation(
                type="ADD",
                section="refund_amount",
                content=PARTIAL_BULLET,
                metadata={"harmful": partial},
            )
        )
    if logistics:
        operations.append(
            DeltaOperation(
                type="ADD",
                section="logistics",
                content=LOGISTICS_BULLET,
                metadata={"harmful": logistics},
            )
        )
    if no_order:
        operations.append(
            DeltaOperation(
                type="ADD",
                section="identity",
                content=NO_ORDER_BULLET,
                metadata={"helpful": no_order},
            )
        )
    summary = {
        "traces": len(records),
        "policy_violations_seen": violations,
        "partial_refund_violations": partial,
        "logistics_violations": logistics,
        "no_order_successes": no_order,
        "deltas": len(operations),
    }
    return operations, summary


def update_from_traces(records: list[dict], eval_cases: list[dict]) -> tuple[Playbook, dict]:
    users, orders = load_eval_ids(eval_cases)
    if not users or not orders:
        raise TraceLeakError("eval id sets are empty; refusing to write a playbook")
    for record in records:
        assert_no_eval_ids(record, users, orders, label=f"trace {record.get('case_id')}")
    operations, summary = propose_deltas(records)
    book = Playbook()
    book.apply_delta(operations)
    assert_no_eval_ids(book.to_dict(), users, orders, label="playbook")
    summary["bullets"] = len(book.bullets())
    summary["source"] = "train_traces"
    summary["used_eval_gold"] = False
    return book, summary


def write_playbook(path: Path, book: Playbook, summary: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = book.to_dict()
    payload["summary"] = summary
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _repo_relative(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(path)


def update_default_playbook(
    traces_path: Path = DEFAULT_TRACE_PATH,
    eval_path: Path = DEFAULT_EVAL,
    output_path: Path = PLAYBOOK_PATH,
) -> dict:
    records = load_trace_records(traces_path)
    book, summary = update_from_traces(records, load_cases(eval_path))
    summary["traces_path"] = _repo_relative(traces_path)
    write_playbook(output_path, book, summary)
    summary["output"] = _repo_relative(output_path)
    return summary
