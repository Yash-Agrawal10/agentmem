"""LLM client for experiments.

Uses the OpenAI-compatible REST API (POST /v1/chat/completions), which is
supported by vLLM, Ollama, Groq, Together AI, and others. This is NOT tied
to OpenAI or ChatGPT — point LLM_BASE_URL at any compatible server.

Required env vars:
    LLM_BASE_URL    e.g. https://api.groq.com/openai/v1 or http://localhost:8000/v1
    LLM_API_KEY     API key if the server requires one; omit or set to "none" for vLLM
    LLM_MODEL       default model for answering (e.g. llama-3.3-70b-versatile on Groq,
                    meta-llama/Llama-3.3-70B-Instruct on vLLM)
    LLM_JUDGE_MODEL default model for judging/grading; falls back to LLM_MODEL if unset
"""
import os

from dotenv import load_dotenv
from openai import OpenAI

from agentmem.llm.protocol import ChatTrace, LLMClient, Message, TokenUsage

load_dotenv()

DEFAULT_MODEL = os.environ.get("LLM_MODEL", "llama-3.3-70b-versatile")
DEFAULT_JUDGE_MODEL = os.environ.get("LLM_JUDGE_MODEL", DEFAULT_MODEL)


class OpenAIClient:
    def __init__(self) -> None:
        self._client = OpenAI(
            base_url=os.environ["LLM_BASE_URL"],
            api_key=os.environ.get("LLM_API_KEY", "none"),
        )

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


assert isinstance(OpenAIClient(), LLMClient)
