from datetime import datetime
from typing import NamedTuple

from agentmem.memory.protocol import MemoryStore


class _Turn(NamedTuple):
    role: str
    content: str
    session_id: str
    timestamp: datetime


class FullContextMemoryStore:
    def __init__(self) -> None:
        self._turns: list[_Turn] = []

    def ingest(self, role: str, content: str, session_id: str, timestamp: datetime) -> None:
        self._turns.append(_Turn(role, content, session_id, timestamp))

    def retrieve(self, query: str, timestamp: datetime, *, max_chars: int | None = None) -> str:
        turns = [t for t in self._turns if t.timestamp <= timestamp]
        if not turns:
            return ""
        lines: list[str] = []
        current_session = None
        for turn in turns:
            if turn.session_id != current_session:
                current_session = turn.session_id
                lines.append(f"\n[{turn.timestamp.strftime('%Y-%m-%d %H:%M')} | session: {turn.session_id}]")
            lines.append(f"{turn.role}: {turn.content}")
        result = "\n".join(lines).strip()
        if max_chars is not None and len(result) > max_chars:
            result = result[-max_chars:]
        return result


assert isinstance(FullContextMemoryStore(), MemoryStore)
