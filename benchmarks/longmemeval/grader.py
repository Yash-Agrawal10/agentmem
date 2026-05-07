from agentmem.llm.protocol import LLMClient, Message

_SYSTEM = (
    "You are an evaluation judge. Given a question, the correct answer, and a predicted answer, "
    "judge whether the predicted answer is correct. "
    "Reply with YES if the predicted answer is correct or clearly equivalent, NO otherwise. "
    "Reply with YES or NO only."
)


class LLMGrader:
    def __init__(self, llm: LLMClient, model: str) -> None:
        self._llm = llm
        self._model = model

    def grade(self, question: str, predicted: str, expected: str) -> bool:
        user = (
            f"Question: {question}\n"
            f"Correct answer: {expected}\n"
            f"Predicted answer: {predicted}"
        )
        response = self._llm.chat(
            [Message(role="system", content=_SYSTEM), Message(role="user", content=user)],
            model=self._model,
            max_tokens=8,
        )
        normalized = response.strip().upper()
        if normalized.startswith("YES"):
            return True
        if normalized.startswith("NO"):
            return False
        raise ValueError(f"Unexpected grader response: {response!r}")
