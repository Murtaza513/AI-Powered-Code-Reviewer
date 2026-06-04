from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, status

from app.models.schemas import RepositoryIndexRequest, RepositoryIndexResponse

router = APIRouter(prefix="/repositories", tags=["repositories"])


@router.post("/index", response_model=RepositoryIndexResponse)
async def index_repository(payload: RepositoryIndexRequest, request: Request) -> RepositoryIndexResponse:
    rag_service = request.app.state.rag_service
    vector_service = request.app.state.vector_service

    try:
        result = await rag_service.index_repository(payload.repo_url)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to index repository: {exc}",
        ) from exc

    return RepositoryIndexResponse(
        message="Repository indexed successfully",
        indexed_source=str(result["indexed_source"]),
        files_scanned=int(result["files_scanned"]),
        chunks_indexed=int(result["chunks_indexed"]),
        index_path=str(vector_service.index_path),
        metadata_path=str(vector_service.metadata_path),
    )
