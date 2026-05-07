import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Turn:
    role: str
    content: str


@dataclass(frozen=True)
class Session:
    session_id: str
    date: str
    turns: tuple[Turn, ...]


@dataclass(frozen=True)
class EvalItem:
    question_id: str
    question_type: str
    question: str
    answer: str
    question_date: str
    answer_session_ids: tuple[str, ...]
    sessions: tuple[Session, ...]


def load(path: str | Path, *, limit: int | None = None) -> list[EvalItem]:
    with open(path) as f:
        raw = json.load(f)
    if limit is not None:
        raw = raw[:limit]
    return [_parse(item) for item in raw]


def _parse(item: dict) -> EvalItem:
    sessions = tuple(
        Session(
            session_id=sid,
            date=date,
            turns=tuple(Turn(role=t["role"], content=t["content"]) for t in turns),
        )
        for sid, date, turns in zip(
            item["haystack_session_ids"],
            item["haystack_dates"],
            item["haystack_sessions"],
        )
    )
    return EvalItem(
        question_id=item["question_id"],
        question_type=item["question_type"],
        question=item["question"],
        answer=item["answer"],
        question_date=item["question_date"],
        answer_session_ids=tuple(item["answer_session_ids"]),
        sessions=sessions,
    )
