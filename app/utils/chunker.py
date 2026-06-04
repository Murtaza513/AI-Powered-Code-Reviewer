from __future__ import annotations

import hashlib
from dataclasses import dataclass

from app.utils.code_loader import CodeDocument


@dataclass(slots=True)
class CodeChunk:
    chunk_id: str
    filename: str
    filepath: str
    content: str


class CodeChunker:
    def __init__(self, chunk_size: int, chunk_overlap: int) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_documents(self, documents: list[CodeDocument]) -> list[CodeChunk]:
        chunks: list[CodeChunk] = []
        for doc in documents:
            chunks.extend(self._chunk_single_document(doc))
        return chunks

    def _chunk_single_document(self, doc: CodeDocument) -> list[CodeChunk]:
        content = doc.content
        if len(content) <= self.chunk_size:
            return [
                CodeChunk(
                    chunk_id=self._make_chunk_id(doc.filepath, 0, len(content)),
                    filename=doc.filename,
                    filepath=doc.filepath,
                    content=content,
                )
            ]

        results: list[CodeChunk] = []
        start = 0
        stride = self.chunk_size - self.chunk_overlap
        while start < len(content):
            end = min(start + self.chunk_size, len(content))
            piece = content[start:end]
            results.append(
                CodeChunk(
                    chunk_id=self._make_chunk_id(doc.filepath, start, end),
                    filename=doc.filename,
                    filepath=doc.filepath,
                    content=piece,
                )
            )
            if end >= len(content):
                break
            start += stride
        return results

    @staticmethod
    def _make_chunk_id(filepath: str, start: int, end: int) -> str:
        base = f"{filepath}:{start}:{end}".encode("utf-8")
        return hashlib.sha1(base).hexdigest()
