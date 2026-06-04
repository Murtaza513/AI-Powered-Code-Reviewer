from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from app.core.logging import get_logger

logger = get_logger(__name__)

IGNORED_DIRS = {"node_modules", "bin", "obj", ".git", "venv"}
ALLOWED_EXTENSIONS = {".py", ".cs", ".java", ".js", ".ts", ".tsx", ".jsx"}


@dataclass(slots=True)
class CodeDocument:
    filename: str
    filepath: str
    content: str


class CodeLoader:
    def __init__(self, max_file_size_bytes: int) -> None:
        self.max_file_size_bytes = max_file_size_bytes

    def iter_code_files(self, root: Path) -> Iterable[Path]:
        for path in root.rglob("*"):
            if not path.is_file():
                continue

            if any(part in IGNORED_DIRS for part in path.parts):
                continue

            if path.suffix.lower() not in ALLOWED_EXTENSIONS:
                continue

            if path.stat().st_size > self.max_file_size_bytes:
                logger.warning("Skipping oversized file: %s", path)
                continue

            yield path

    def load_documents(self, root: Path) -> list[CodeDocument]:
        documents: list[CodeDocument] = []
        for file_path in self.iter_code_files(root):
            content = self._read_file(file_path)
            if not content.strip():
                continue

            documents.append(
                CodeDocument(
                    filename=file_path.name,
                    filepath=str(file_path.resolve()),
                    content=content,
                )
            )
        return documents

    @staticmethod
    def _read_file(file_path: Path) -> str:
        for encoding in ("utf-8", "latin-1"):
            try:
                return file_path.read_text(encoding=encoding)
            except UnicodeDecodeError:
                continue
        return ""
