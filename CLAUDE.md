# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

All Python commands use `uv run` — never invoke `.venv/bin/python` directly. Add dependencies via `uv add <pkg>`, not pip.

## Goal

Build a publishable memory library for long-running AI agents and beat LongMemEval benchmarks while minimizing LLM calls *inside the memory store itself*. Many existing systems use LLMs internally to compress, summarize, or retrieve memories — the goal is to match or beat their accuracy with zero or near-zero store-internal LLM calls. The answering LLM call is fixed and not the target. `FullContextMemoryStore` is the baseline: perfect recall, 0 store LLM calls, but dumps the entire history into context.

## Repository layout

```
agentmem/
├── src/agentmem/       # The library — what ships to PyPI
├── experiments/
│   ├── configs/        # YAML/TOML config per experiment run
│   ├── results/        # Gitignored outputs; named by config
│   └── llm/            # Concrete LLM client impls (free dev / paid eval)
├── benchmarks/
│   └── longmemeval/    # Eval runner — loads from data/, calls library
├── tests/              # Unit + integration tests for src/agentmem only
└── data/               # Gitignored datasets
```

**Key invariants:**
- `experiments/` and `benchmarks/` import the library; the library never imports them.
- The library defines an `LLMClient` protocol. Concrete clients (Groq, Claude, etc.) live in `experiments/llm/` and are injected by callers — the library has no provider dependency.
- Ablations are config-driven: one run per CLI invocation, results saved to `experiments/results/<benchmark>/`. Two ideas that fit the same interface live as separate implementations in the library. Two ideas that require incompatible interfaces go on separate git branches until one wins.
- Runners live in `experiments/runners/`, one per benchmark. Invoke with `uv run -m experiments.runners.<name>` from the project root.

## Dataset

`data/` is gitignored. Three LongMemEval splits live under `data/longmemeval/`:

| File | Flag | Description |
|------|------|-------------|
| `longmemeval_s_cleaned.json` | `--data s` | Single-session questions (500 items) |
| `longmemeval_m_cleaned.json` | `--data m` | Multi-session questions |
| `longmemeval_oracle.json` | `--data o` | Gold oracle sessions (answer sessions pre-identified) |

Each item has: `question_id`, `question_type`, `question`, `answer`, `question_date`, `haystack_sessions` (list of conversation turns), `answer_session_ids` (which sessions contain the answer).

Question types include: `single-session-user`, `temporal-reasoning`, and others.
