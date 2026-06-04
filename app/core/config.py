from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    ollama_host: str = Field(default="http://localhost:11434", alias="OLLAMA_HOST")
    llm_model: str = Field(default="qwen2.5-coder:7b", alias="LLM_MODEL")
    embedding_model: str = Field(default="nomic-embed-text", alias="EMBEDDING_MODEL")

    embedding_dim: int = Field(default=768, alias="EMBEDDING_DIM")

    index_path: Path = Field(default=Path("data/indexes/code_index.faiss"), alias="INDEX_PATH")
    metadata_path: Path = Field(
        default=Path("data/indexes/code_metadata.json"), alias="METADATA_PATH"
    )
    repo_cache_dir: Path = Field(default=Path("data/repos"), alias="REPO_CACHE_DIR")

    chunk_size: int = Field(default=1200, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=200, alias="CHUNK_OVERLAP")
    top_k: int = Field(default=6, alias="TOP_K")

    max_file_size_bytes: int = Field(default=1_000_000, alias="MAX_FILE_SIZE_BYTES")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    project_root = Path(__file__).resolve().parents[2]

    if not settings.index_path.is_absolute():
        settings.index_path = project_root / settings.index_path
    if not settings.metadata_path.is_absolute():
        settings.metadata_path = project_root / settings.metadata_path
    if not settings.repo_cache_dir.is_absolute():
        settings.repo_cache_dir = project_root / settings.repo_cache_dir

    settings.index_path.parent.mkdir(parents=True, exist_ok=True)
    settings.metadata_path.parent.mkdir(parents=True, exist_ok=True)
    settings.repo_cache_dir.mkdir(parents=True, exist_ok=True)

    if settings.chunk_overlap >= settings.chunk_size:
        raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")

    return settings
