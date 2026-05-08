import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

_DATE_FMT = "%Y/%m/%d (%a) %H:%M"


def _parse_date(s: str) -> datetime:
    return datetime.strptime(s, _DATE_FMT)


@dataclass(frozen=True)
class Turn:
    role: str
    content: str


@dataclass(frozen=True)
class Session:
    session_id: str
    date: datetime
    turns: tuple[Turn, ...]


@dataclass(frozen=True)
class EvalItem:
    question_id: str
    question_type: str
    question: str
    answer: str
    question_date: datetime
    answer_session_ids: tuple[str, ...]
    sessions: tuple[Session, ...]


def load(path: str | Path, *, limit: int | None = None) -> list[EvalItem]:
    with open(path) as f:
        raw = json.load(f)
    if limit is not None:
        raw = _stratified_sample(raw, limit)
    return [_parse(item) for item in raw]


def _stratified_sample(items: list[dict], n: int) -> list[dict]:
    by_type: dict[str, list[dict]] = {}
    for item in items:
        by_type.setdefault(item["question_type"], []).append(item)

    total = len(items)
    quotas: dict[str, int] = {t: int(len(g) / total * n) for t, g in by_type.items()}

    # largest-remainder: distribute rounding shortfall to types with biggest fractional parts
    remainder = n - sum(quotas.values())
    for qtype in sorted(by_type, key=lambda t: len(by_type[t]) / total * n % 1, reverse=True)[
        :remainder
    ]:
        quotas[qtype] += 1

    result = []
    for qtype, group in by_type.items():
        result.extend(group[: quotas[qtype]])
    return result


def _parse(item: dict) -> EvalItem:
    sessions = tuple(
        Session(
            session_id=sid,
            date=_parse_date(date),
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
        question_date=_parse_date(item["question_date"]),
        answer_session_ids=tuple(item["answer_session_ids"]),
        sessions=sessions,
    )
