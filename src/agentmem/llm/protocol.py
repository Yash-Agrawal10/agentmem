from typing import Protocol, runtime_checkable


@runtime_checkable
class LLMClient(Protocol):
    """Minimal interface for LLM calls used by the library.

    Concrete implementations (Groq, Claude, etc.) live in experiments/llm/
    and are injected by callers — the library has no provider dependency.
    """

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> str:
        """Send a list of {role, content} messages and return the reply text."""
        ...
