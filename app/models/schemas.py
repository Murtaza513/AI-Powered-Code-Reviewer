from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class RepositoryIndexRequest(BaseModel):
    repo_url: str = Field(..., description="GitHub URL or local folder path")

    @field_validator("repo_url")
    @classmethod
    def validate_repo_url(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("repo_url cannot be empty")
        return cleaned


class RepositoryIndexResponse(BaseModel):
    message: str
    indexed_source: str
    files_scanned: int
    chunks_indexed: int
    index_path: str
    metadata_path: str


class ChatRequest(BaseModel):
    question: str = Field(..., description="Question about the indexed codebase")

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question cannot be empty")
        return cleaned


class ChatSource(BaseModel):
    file: str
    explanation: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[ChatSource]


class ErrorResponse(BaseModel):
    detail: str
