# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

All Python commands use `uv run` — never invoke `.venv/bin/python` directly. Add dependencies via `uv add <pkg>`, not pip.

## Goal

Build a publishable memory library for long-running AI agents and beat LongMemEval benchmarks with fewer LLM calls — retrieve the right memory without burning a full-context LLM call on every question.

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
- Ablations are config-driven: one YAML per run, results saved under the config name. Two ideas that fit the same interface live as separate implementations in the library. Two ideas that require incompatible interfaces go on separate git branches until one wins.

## Dataset

`data/` is gitignored. Three LongMemEval splits live there:

| File | Description |
|------|-------------|
| `longmemeval_s_cleaned.json` | Single-session questions (500 items) |
| `longmemeval_m_cleaned.json` | Multi-session questions |
| `longmemeval_oracle.json` | Gold oracle sessions (answer sessions pre-identified) |

Each item has: `question_id`, `question_type`, `question`, `answer`, `question_date`, `haystack_sessions` (list of conversation turns), `answer_session_ids` (which sessions contain the answer).

Question types include: `single-session-user`, `temporal-reasoning`, and others.
