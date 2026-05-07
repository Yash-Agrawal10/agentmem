from datetime import datetime
from typing import Protocol, runtime_checkable


@runtime_checkable
class MemoryStore(Protocol):
    def ingest(self, role: str, content: str, session_id: str, timestamp: datetime) -> None: ...
    def retrieve(self, query: str, timestamp: datetime, *, max_chars: int | None = None) -> str: ...
