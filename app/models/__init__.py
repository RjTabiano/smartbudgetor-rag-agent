"""Pydantic models for request/response validation."""

from .chat import ChatRequest, ChatResponse
from .ingestion import (
    IngestRequest,
    IngestResponse,
    FileUpload,
    IngestionStatus
)
from .errors import (
    ErrorResponse,
    ValidationErrorResponse,
    ExternalServiceErrorResponse,
    FileProcessingErrorResponse,
    ErrorType
)

__all__ = [
    # Chat models
    "ChatRequest",
    "ChatResponse",
    
    # Ingestion models
    "IngestRequest",
    "IngestResponse",
    "FileUpload",
    "IngestionStatus",
    
    # Error models
    "ErrorResponse",
    "ValidationErrorResponse",
    "ExternalServiceErrorResponse",
    "FileProcessingErrorResponse",
    "ErrorType",
]