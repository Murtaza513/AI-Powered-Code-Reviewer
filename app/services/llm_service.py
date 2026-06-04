from __future__ import annotations

import asyncio

import httpx
import ollama

from app.core.logging import get_logger

logger = get_logger(__name__)


class LLMService:
    def __init__(self, host: str, model: str) -> None:
        self.client = ollama.Client(host=host)
        self.model = model

    async def generate_response(self, prompt: str) -> str:
        return await self._chat_with_retry(prompt)

    async def answer_with_context(self, question: str, context: str) -> str:
        system_prompt = (
            "You are an expert software engineering assistant. "
            "Answer only using the provided repository context. "
            "If context is insufficient, say what is missing clearly."
        )
        prompt = (
            f"{system_prompt}\n\n"
            f"Question:\n{question}\n\n"
            f"Repository context:\n{context}\n\n"
            "Provide a concise and accurate explanation."
        )
        return await self.generate_response(prompt)

    async def _chat_with_retry(self, prompt: str) -> str:
        for attempt in range(1, 4):
            try:
                response = await asyncio.to_thread(
                    self.client.chat,
                    model=self.model,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are a senior software engineer and code reviewer.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                )
                return response["message"]["content"]
            except ollama.ResponseError as exc:
                if "not found" in str(exc).lower():
                    raise RuntimeError(
                        f'Ollama LLM model "{self.model}" is not available locally. '
                        f'Pull it first: ollama pull {self.model}'
                    ) from exc
                if attempt == 3:
                    raise RuntimeError("Failed to generate response via Ollama") from exc
                await asyncio.sleep(0.5 * attempt)
            except (httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError, TimeoutError) as exc:
                message = "Cannot connect to Ollama. Make sure Ollama is running locally."
                if attempt == 3:
                    raise RuntimeError(message) from exc
                await asyncio.sleep(0.5 * attempt)
            except Exception as exc:  # noqa: BLE001
                logger.exception("Ollama chat request failed")
                if attempt == 3:
                    raise RuntimeError("Failed to generate response via Ollama") from exc
                await asyncio.sleep(0.5 * attempt)

        return "No answer was generated."
