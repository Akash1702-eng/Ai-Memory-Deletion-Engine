"""
Chat route — POST /api/chat.

Supports model chat execution.
"""

from fastapi import APIRouter, HTTPException

from backend.models.schemas import ChatRequest, ChatResponse, ChatMessageCreateRequest
from backend.services.chat_service import get_chat_service
from utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api", tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Send a message and get a response from the selected model variant."""
    try:
        service = get_chat_service()
        result = await service.chat(
            message=request.message,
            model_type=request.model_type,
            history=request.history,
            session_id=request.session_id,
        )
        return ChatResponse(**result)
    except (FileNotFoundError, OSError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error("Chat error: %s", e)
        return ChatResponse(
            answer="I encountered a temporary issue while processing your question. Please try asking again or rephrasing.",
            model_type=request.model_type,
            session_id=request.session_id,
            status_note="Temporary hiccup — please try rephrasing.",
        )


@router.post("/chat/stop")
async def stop_chat():
    """Cancel or flag stopping the current active chat prompt execution."""
    try:
        service = get_chat_service()
        service.stop_generation()
        return {"status": "ok", "message": "Prompt execution stopped."}
    except Exception as e:
        logger.error("Error stopping chat generation: %s", e)
        return {"status": "ok", "message": "Stop signal received."}


@router.get("/chat/sessions")
async def list_chat_sessions(limit: int = 50):
    """Return all saved previous chat sessions for the sidebar."""
    try:
        from backend.models.database import get_chat_sessions
        sessions = get_chat_sessions(limit=limit)
        return {"sessions": sessions}
    except Exception as e:
        logger.error("Error listing chat sessions: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/chat/sessions/{session_id}")
async def remove_chat_session(session_id: str):
    """Delete a chat session and all of its messages."""
    try:
        from backend.models.database import delete_chat_session
        delete_chat_session(session_id)
        return {"status": "ok", "message": f"Chat session '{session_id}' deleted."}
    except Exception as e:
        logger.error("Error deleting chat session: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/chat/message")
async def append_chat_message(request: ChatMessageCreateRequest):
    """Persist a UI-generated chat message (e.g., upload summary) into a session."""
    try:
        from backend.models.database import save_chat_message
        role = request.role if request.role in ("user", "assistant", "system") else "assistant"
        msg_id = save_chat_message(
            role=role,
            content=request.content,
            session_id=request.session_id,
            extra_data=request.extra_data,
        )
        return {"status": "ok", "id": msg_id, "session_id": request.session_id}
    except Exception as e:
        logger.error("Error saving chat message: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/chat/history")
async def get_chat_history(session_id: str = "default", limit: int = 200):
    """Retrieve persistent chat history for the session."""
    try:
        from backend.models.database import get_recent_chat_messages
        messages = get_recent_chat_messages(session_id=session_id, limit=limit)
        return {"messages": messages, "session_id": session_id}
    except Exception as e:
        logger.error("Error retrieving chat history: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/chat/message/{message_id}")
async def remove_chat_message_endpoint(message_id: int):
    """Delete a single persistent chat message by ID."""
    try:
        from backend.models.database import delete_chat_message
        deleted = delete_chat_message(message_id)
        return {"status": "ok", "deleted": deleted, "id": message_id}
    except Exception as e:
        logger.error("Error deleting chat message %s: %s", message_id, e)
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/chat/history")
async def clear_chat_history_endpoint(session_id: str = "default"):
    """Clear persistent chat history for the session."""
    try:
        from backend.models.database import clear_chat_messages
        clear_chat_messages(session_id=session_id)
        return {"status": "ok", "message": "Chat history cleared."}
    except Exception as e:
        logger.error("Error clearing chat history: %s", e)
        raise HTTPException(status_code=500, detail=str(e))

