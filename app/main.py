from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from app.api.routes.chat import router as chat_router
from app.api.routes.repository import router as repository_router
from app.core.config import get_settings
from app.core.logging import get_logger, setup_logging
from app.services.embedding_service import EmbeddingService
from app.services.github_service import GitHubService
from app.services.llm_service import LLMService
from app.services.rag_service import RAGService
from app.services.vector_service import VectorService
from app.utils.chunker import CodeChunker
from app.utils.code_loader import CodeLoader

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    setup_logging(settings.log_level)

    github_service = GitHubService(settings.repo_cache_dir)
    code_loader = CodeLoader(settings.max_file_size_bytes)
    chunker = CodeChunker(settings.chunk_size, settings.chunk_overlap)
    embedding_service = EmbeddingService(
        host=settings.ollama_host,
        model=settings.embedding_model,
    )
    llm_service = LLMService(
        host=settings.ollama_host,
        model=settings.llm_model,
    )
    vector_service = VectorService(
        index_path=settings.index_path,
        metadata_path=settings.metadata_path,
        embedding_dim=settings.embedding_dim,
    )
    vector_service.load()

    rag_service = RAGService(
        github_service=github_service,
        code_loader=code_loader,
        chunker=chunker,
        embedding_service=embedding_service,
        vector_service=vector_service,
        llm_service=llm_service,
        top_k=settings.top_k,
    )

    app.state.settings = settings
    app.state.vector_service = vector_service
    app.state.rag_service = rag_service

    logger.info("Application startup completed")
    yield
    logger.info("Application shutdown completed")


app = FastAPI(
    title="AI Code Review & Architecture Assistant",
    version="0.1.0",
    lifespan=lifespan,
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(_, exc: Exception):
    logger.exception("Unhandled error", exc_info=exc)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


app.include_router(repository_router)
app.include_router(chat_router)
