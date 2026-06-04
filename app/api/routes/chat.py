from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, status

from app.models.schemas import ChatRequest, ChatResponse, ChatSource

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    rag_service = request.app.state.rag_service

    try:
        result = await rag_service.answer_question(payload.question)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to generate response",
        ) from exc

    return ChatResponse(
        answer=str(result["answer"]),
        sources=[
            ChatSource(file=str(item["file"]), explanation=str(item["explanation"]))
            for item in result["sources"]
        ],
    )
