"""Chat-related Pydantic models for request and response validation."""

from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime


class ChatRequest(BaseModel):
    """Model for chat API requests."""
    
    message: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="User's question or message"
    )
    session_id: Optional[str] = Field(
        None,
        description="Optional session identifier for conversation tracking"
    )
    
    model_config = {
        "json_schema_extra": {
            "example": {
                "message": "What is your return policy?",
                "session_id": "user_123_session_456"
            }
        }
    }


class ChatResponse(BaseModel):
    """Model for chat API responses."""
    
    response: str = Field(
        ...,
        description="Generated response from the RAG system"
    )
    sources: List[str] = Field(
        default_factory=list,
        description="List of source citations used in the response"
    )
    session_id: str = Field(
        ...,
        description="Session identifier for conversation tracking"
    )
    timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="Timestamp when the response was generated"
    )
    
    model_config = {
        "json_schema_extra": {
            "example": {
                "response": "Our return policy allows returns within 30 days of purchase.",
                "sources": ["[source: Return Policy, p.5]", "[source: FAQ, p.12]"],
                "session_id": "user_123_session_456",
                "timestamp": "2024-01-15T10:30:00Z"
            }
        }
    }