"""Error response models for structured error handling."""

from pydantic import BaseModel, Field
from typing import Optional, Dict, Any
from datetime import datetime
from enum import Enum


class ErrorType(str, Enum):
    """Enumeration for different types of errors."""
    VALIDATION_ERROR = "validation_error"
    AUTHENTICATION_ERROR = "authentication_error"
    EXTERNAL_SERVICE_ERROR = "external_service_error"
    INTERNAL_ERROR = "internal_error"
    NOT_FOUND_ERROR = "not_found_error"
    RATE_LIMIT_ERROR = "rate_limit_error"
    FILE_PROCESSING_ERROR = "file_processing_error"


class ErrorResponse(BaseModel):
    """Standard error response model for all API endpoints."""
    
    error: ErrorType = Field(
        ...,
        description="Type of error that occurred"
    )
    message: str = Field(
        ...,
        description="Human-readable error message"
    )
    details: Optional[Dict[str, Any]] = Field(
        None,
        description="Additional error details and context"
    )
    timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="Timestamp when the error occurred"
    )
    request_id: Optional[str] = Field(
        None,
        description="Unique identifier for the request that caused the error"
    )
    
    model_config = {
        "json_schema_extra": {
            "example": {
                "error": "validation_error",
                "message": "Invalid request format",
                "details": {
                    "field": "message",
                    "issue": "Field is required"
                },
                "timestamp": "2024-01-15T10:30:00Z",
                "request_id": "req_123456789"
            }
        }
    }


class ValidationErrorResponse(ErrorResponse):
    """Specific error response for validation failures."""
    
    error: ErrorType = Field(
        default=ErrorType.VALIDATION_ERROR,
        description="Error type is always validation_error"
    )
    field_errors: Optional[Dict[str, str]] = Field(
        None,
        description="Field-specific validation errors"
    )
    
    model_config = {
        "json_schema_extra": {
            "example": {
                "error": "validation_error",
                "message": "Request validation failed",
                "details": {
                    "invalid_fields": ["message", "session_id"]
                },
                "field_errors": {
                    "message": "Field is required and cannot be empty",
                    "session_id": "Invalid session ID format"
                },
                "timestamp": "2024-01-15T10:30:00Z",
                "request_id": "req_123456789"
            }
        }
    }


class ExternalServiceErrorResponse(ErrorResponse):
    """Specific error response for external service failures."""
    
    error: ErrorType = Field(
        default=ErrorType.EXTERNAL_SERVICE_ERROR,
        description="Error type is always external_service_error"
    )
    service_name: Optional[str] = Field(
        None,
        description="Name of the external service that failed"
    )
    retry_after: Optional[int] = Field(
        None,
        description="Seconds to wait before retrying the request"
    )
    
    model_config = {
        "json_schema_extra": {
            "example": {
                "error": "external_service_error",
                "message": "Gemini API is temporarily unavailable",
                "details": {
                    "status_code": 503,
                    "upstream_error": "Service temporarily overloaded"
                },
                "service_name": "gemini-api",
                "retry_after": 30,
                "timestamp": "2024-01-15T10:30:00Z",
                "request_id": "req_123456789"
            }
        }
    }


class FileProcessingErrorResponse(ErrorResponse):
    """Specific error response for file processing failures."""
    
    error: ErrorType = Field(
        default=ErrorType.FILE_PROCESSING_ERROR,
        description="Error type is always file_processing_error"
    )
    file_name: Optional[str] = Field(
        None,
        description="Name of the file that failed to process"
    )
    processing_stage: Optional[str] = Field(
        None,
        description="Stage of processing where the error occurred"
    )
    
    model_config = {
        "json_schema_extra": {
            "example": {
                "error": "file_processing_error",
                "message": "Failed to extract text from PDF",
                "details": {
                    "reason": "PDF is password protected or corrupted",
                    "file_size": 2048576
                },
                "file_name": "product_catalog.pdf",
                "processing_stage": "pdf_parsing",
                "timestamp": "2024-01-15T10:30:00Z",
                "request_id": "req_123456789"
            }
        }
    }