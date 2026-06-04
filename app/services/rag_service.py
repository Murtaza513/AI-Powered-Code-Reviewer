from __future__ import annotations

from pathlib import Path
from typing import Any

from app.core.logging import get_logger
from app.services.embedding_service import EmbeddingService
from app.services.github_service import GitHubService
from app.services.llm_service import LLMService
from app.services.vector_service import VectorService
from app.utils.chunker import CodeChunker
from app.utils.code_loader import CodeLoader

logger = get_logger(__name__)


class RAGService:
    def __init__(
        self,
        github_service: GitHubService,
        code_loader: CodeLoader,
        chunker: CodeChunker,
        embedding_service: EmbeddingService,
        vector_service: VectorService,
        llm_service: LLMService,
        top_k: int,
    ) -> None:
        self.github_service = github_service
        self.code_loader = code_loader
        self.chunker = chunker
        self.embedding_service = embedding_service
        self.vector_service = vector_service
        self.llm_service = llm_service
        self.top_k = top_k

    async def index_repository(self, source: str) -> dict[str, int | str]:
        logger.info("Indexing source: %s", source)
        root_path = await self._resolve_source(source)

        documents = self.code_loader.load_documents(root_path)
        chunks = self.chunker.chunk_documents(documents)

        if not chunks:
            raise ValueError("No code files found to index")

        embeddings = await self.embedding_service.create_embeddings([chunk.content for chunk in chunks])

        metadata_rows = [
            {
                "chunk_id": chunk.chunk_id,
                "filename": chunk.filename,
                "filepath": chunk.filepath,
                "content": chunk.content,
            }
            for chunk in chunks
        ]

        self.vector_service.add(embeddings, metadata_rows)
        self.vector_service.save()

        return {
            "indexed_source": str(root_path),
            "files_scanned": len(documents),
            "chunks_indexed": len(chunks),
        }

    async def _resolve_source(self, source: str) -> Path:
        if self.github_service.is_github_url(source):
            return await self.github_service.clone_or_update(source)

        local_path = Path(source).expanduser().resolve()
        if not local_path.exists() or not local_path.is_dir():
            raise ValueError("Local path does not exist or is not a directory")
        return local_path

    async def answer_question(self, question: str) -> dict[str, Any]:
        if self.vector_service.count() == 0:
            raise ValueError("No indexed code found. Index a repository first.")

        query_embedding = await self.embedding_service.create_embedding(question)
        matches = self.vector_service.search(query_embedding, self.top_k)
        if not matches:
            raise ValueError("No relevant code context found.")

        context = self._build_context(matches)
        prompt = (
            "You are a senior software engineer and code reviewer. "
            "Answer only using the provided repository context. "
            "If context is insufficient, say what is missing clearly.\n\n"
            f"Question:\n{question}\n\n"
            f"Repository context:\n{context}\n\n"
            "Provide a concise and accurate explanation."
        )
        answer = await self.llm_service.generate_response(prompt)

        sources = [
            {
                "file": str(item["filepath"]),
                "explanation": "Retrieved as semantically relevant to the question.",
            }
            for item in matches
        ]

        return {
            "answer": answer,
            "sources": sources,
        }

    def _build_context(self, matches: list[dict[str, Any]]) -> str:
        sections: list[str] = []
        for item in matches:
            filepath = str(item.get("filepath", "unknown"))
            content = str(item.get("content", ""))
            sections.append(f"File: {filepath}\n{content}")
        return "\n\n---\n\n".join(sections)
