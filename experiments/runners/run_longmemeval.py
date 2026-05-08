"""Run LongMemEval benchmark with a given memory store implementation.

Usage (from project root):
    uv run -m experiments.runners.run_longmemeval \
        --data s \
        --store full_context \
        --limit 50
    # saves to experiments/results/longmemeval/full_context_s_50.json
"""

import argparse
import json
from pathlib import Path

from agentmem.llm.protocol import LLMClient
from agentmem.memory.full_context import FullContextMemoryStore
from agentmem.memory.protocol import MemoryStore
from benchmarks.longmemeval.grader import LLMGrader
from benchmarks.longmemeval.loader import EvalItem, load
from benchmarks.longmemeval.prompt import build_messages
from experiments.llm.client import DEFAULT_JUDGE_MODEL, DEFAULT_MODEL, OpenAIClient

ROOT = Path(__file__).parent.parent.parent

DATA_DIR = ROOT / "data" / "longmemeval"
SPLITS = {
    "s": "longmemeval_s_cleaned.json",
    "m": "longmemeval_m_cleaned.json",
    "o": "longmemeval_oracle.json",
}


def _make_store(name: str) -> MemoryStore:
    if name == "full_context":
        return FullContextMemoryStore()
    raise ValueError(f"Unknown store: {name!r}")


def _run_item(
    item: EvalItem,
    store: MemoryStore,
    llm: LLMClient,
    grader: LLMGrader,
    model: str,
    max_chars: int | None,
) -> dict:
    for session in item.sessions:
        for turn in session.turns:
            store.ingest(turn.role, turn.content, session.session_id, session.date)

    context = store.retrieve(item.question, item.question_date, max_chars=max_chars)
    messages = build_messages(context, item.question)
    predicted = llm.chat(messages, model=model, max_tokens=512)
    correct = grader.grade(item.question, predicted, item.answer)

    return {
        "question_id": item.question_id,
        "question_type": item.question_type,
        "predicted": predicted,
        "expected": item.answer,
        "correct": correct,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data", required=True, choices=list(SPLITS), help="Dataset split: s, m, or o"
    )
    parser.add_argument(
        "--store",
        required=True,
        choices=["full_context"],
        help="Memory store implementation",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model for answering")
    parser.add_argument(
        "--grader-model",
        default=DEFAULT_JUDGE_MODEL,
        dest="grader_model",
        help="Model for grading",
    )
    parser.add_argument("--limit", type=int, default=None, help="Subsample N items")
    parser.add_argument(
        "--max-chars",
        type=int,
        default=None,
        dest="max_chars",
        help="Maximum number of characters to include in context",
    )
    parser.add_argument("--output", default=None, help="Name for results file (default: derived from args)")
    args = parser.parse_args()

    limit_str = str(args.limit) if args.limit is not None else "all"
    output_name = args.output or f"{args.store}_{args.data}_{limit_str}"

    llm = OpenAIClient()
    grader = LLMGrader(llm, args.grader_model)
    items = load(DATA_DIR / SPLITS[args.data], limit=args.limit)

    results = []
    n_correct = 0
    for i, item in enumerate(items):
        store = _make_store(args.store)
        result = _run_item(item, store, llm, grader, args.model, args.max_chars)
        results.append(result)
        if result["correct"]:
            n_correct += 1
        status = "PASS" if result["correct"] else "FAIL"
        print(
            f"[{i + 1}/{len(items)}] {status}  acc={n_correct / (i + 1):.1%}  {item.question_id}",
            flush=True,
        )

    summary = {
        "accuracy": n_correct / len(results),
        "correct": n_correct,
        "total": len(results),
    }

    out_dir = ROOT / "experiments" / "results" / "longmemeval"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{output_name}.json"
    out_path.write_text(
        json.dumps(
            {"args": vars(args), "summary": summary, "results": results}, indent=2
        )
    )

    print(f"\nAccuracy: {summary['accuracy']:.1%} ({n_correct}/{len(results)})")
    print(f"Results: {out_path}")


if __name__ == "__main__":
    main()
