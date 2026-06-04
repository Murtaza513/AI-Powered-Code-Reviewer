from __future__ import annotations

from typing import Sequence

import asyncio

import httpx
import ollama

from app.core.logging import get_logger

logger = get_logger(__name__)


class EmbeddingService:
    def __init__(
        self,
        host: str,
        model: str,
        batch_size: int = 64,
        max_retries: int = 3,
    ) -> None:
        self.client = ollama.Client(host=host)
        self.model = model
        self.batch_size = batch_size
        self.max_retries = max_retries

    async def create_embedding(self, text: str) -> list[float]:
        return await self._create_embedding_with_retry(text)

    async def create_embeddings(self, texts: Sequence[str]) -> list[list[float]]:
        results: list[list[float]] = []
        for idx in range(0, len(texts), self.batch_size):
            batch = texts[idx : idx + self.batch_size]
            embeddings = await asyncio.gather(*(self.create_embedding(text) for text in batch))
            results.extend(embeddings)
        return results

    async def _create_embedding_with_retry(self, text: str) -> list[float]:
        for attempt in range(1, self.max_retries + 1):
            try:
                response = await asyncio.to_thread(
                    self.client.embeddings,
                    model=self.model,
                    prompt=text,
                )
                return list(response["embedding"])
            except ollama.ResponseError as exc:
                if "not found" in str(exc).lower():
                    raise RuntimeError(
                        f'Ollama embedding model "{self.model}" is not available locally. '
                        f'Pull it first: ollama pull {self.model}'
                    ) from exc
                if attempt == self.max_retries:
                    raise RuntimeError("Failed to generate embeddings via Ollama") from exc
                await asyncio.sleep(0.5 * attempt)
            except (httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError, TimeoutError) as exc:
                message = "Cannot connect to Ollama. Make sure Ollama is running locally."
                if attempt == self.max_retries:
                    raise RuntimeError(message) from exc
                await asyncio.sleep(0.5 * attempt)
            except Exception as exc:  # noqa: BLE001
                if attempt == self.max_retries:
                    logger.exception("Embedding batch failed after retries")
                    raise RuntimeError("Failed to generate embeddings via Ollama") from exc
                await asyncio.sleep(0.5 * attempt)

        return []

    # Backward-compatible alias for existing callers.
    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        return await self.create_embeddings(texts)
