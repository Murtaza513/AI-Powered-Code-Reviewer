from __future__ import annotations

import asyncio
import re
import shutil
import subprocess
from pathlib import Path
from urllib.parse import urlparse

from app.core.logging import get_logger

logger = get_logger(__name__)


class GitHubService:
    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir

    @staticmethod
    def is_github_url(source: str) -> bool:
        parsed = urlparse(source)
        return parsed.scheme in {"http", "https"} and "github.com" in parsed.netloc

    def _repo_name_from_url(self, repo_url: str) -> str:
        parsed = urlparse(repo_url)
        path = parsed.path.strip("/")
        safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", path)
        return safe_name.replace(".git", "")

    async def clone_or_update(self, repo_url: str) -> Path:
        repo_name = self._repo_name_from_url(repo_url)
        target_dir = self.cache_dir / repo_name

        if target_dir.exists():
            git_dir = target_dir / ".git"
            if not git_dir.exists():
                logger.warning(
                    "Cached path exists but is not a git repository. Re-cloning: %s",
                    target_dir,
                )
                await asyncio.to_thread(shutil.rmtree, target_dir, True)
            else:
                logger.info("Updating cached repository: %s", target_dir)
                try:
                    await asyncio.to_thread(
                        subprocess.run,
                        ["git", "-C", str(target_dir), "pull", "--ff-only"],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    return target_dir
                except subprocess.CalledProcessError:
                    logger.warning(
                        "Cached repository pull failed. Re-cloning: %s",
                        target_dir,
                    )
                    await asyncio.to_thread(shutil.rmtree, target_dir, True)

        logger.info("Cloning repository: %s", repo_url)
        await asyncio.to_thread(
            subprocess.run,
            ["git", "clone", "--depth", "1", repo_url, str(target_dir)],
            check=True,
            capture_output=True,
            text=True,
        )
        return target_dir
