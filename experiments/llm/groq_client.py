import os

from dotenv import load_dotenv
from groq import Groq

from agentmem.llm.protocol import ChatTrace, LLMClient, Message, TokenUsage

load_dotenv()

DEFAULT_MODEL = "llama-3.3-70b-versatile"


class GroqClient:
    def __init__(self, api_key: str | None = None) -> None:
        self._client = Groq(api_key=api_key or os.environ["GROQ_API_KEY"])

    def chat(
        self,
        messages: list[Message],
        *,
        model: str,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> str:
        return self.chat_with_trace(
            messages, model=model, max_tokens=max_tokens, temperature=temperature
        ).content

    def chat_with_trace(
        self,
        messages: list[Message],
        *,
        model: str,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> ChatTrace:
        response = self._client.chat.completions.create(
            model=model,
            messages=[{"role": m.role, "content": m.content} for m in messages],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return ChatTrace(
            content=response.choices[0].message.content,
            usage=TokenUsage(
                input_tokens=response.usage.prompt_tokens,
                output_tokens=response.usage.completion_tokens,
            ),
        )


assert isinstance(GroqClient, LLMClient)
