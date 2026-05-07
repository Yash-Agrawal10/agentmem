from agentmem.llm.protocol import Message


def build_messages(context: str, question: str) -> list[Message]:
    system = (
        "You are a helpful assistant with access to a user's conversation history. "
        "Answer the question based on the provided history. "
        "Be concise and direct. If the answer is not in the history, say so.\n\n"
        f"Conversation history:\n{context}"
    )
    return [
        Message(role="system", content=system),
        Message(role="user", content=question),
    ]
