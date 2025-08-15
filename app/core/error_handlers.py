"""Comprehensive error handlers for the FastAPI application."""

import logging
import traceback
import uuid
from typing import Dict, Any, Optional
from datetime import datetime

from fastapi import Request, HTTPException, status
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.exceptions import (
    RAGChatbotException,
    ValidationException,
    ExternalServiceException,
    TimeoutException,
    RateLimitException,
    FileProcessingException,
    AuthenticationException,
    ResourceNotFoundException,
    ConfigurationException
)
from app.models.errors import ErrorResponse, ErrorType

logger = logging.getLogger(__name__)


class ErrorHandler:
    """Centralized error handling for the application."""
    
    @staticmethod
    def generate_request_id() -> str:
        """Generate a unique request ID for error tracking."""
        return str(uuid.uuid4())
    
    @staticmethod
    def log_error(
        error: Exception,
        request_id: str,
        request: Optional[Request] = None,
        additional_context: Optional[Dict[str, Any]] = None
    ) -> None:
        """Log error with context information.
        
        Args:
            error: The exception that occurred
            request_id: Unique request identifier
            request: FastAPI request object
            additional_context: Additional context for logging
        """
        context = {
            "request_id": request_id,
            "error_type": type(error).__name__,
            "error_message": str(error)
        }
        
        if request:
            context.update({
                "method": request.method,
                "url": str(request.url),
                "client_ip": request.client.host if request.client else "unknown"
            })
        
        if additional_context:
            context.update(additional_context)
        
        # Log with appropriate level based on error type
        if isinstance(error, (ValidationException, ResourceNotFoundException)):
            logger.warning(f"Client error: {context}")
        elif isinstance(error, (ExternalServiceException, TimeoutException)):
            logger.error(f"External service error: {context}")
        elif isinstance(error, RateLimitException):
            logger.warning(f"Rate limit exceeded: {context}")
        else:
            logger.error(f"Unexpected error: {context}")
            # Log full traceback for unexpected errors
            logger.error(f"Traceback: {traceback.format_exc()}")
    
    @staticmethod
    def create_error_response(
        error: Exception,
        request_id: str,
        status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR
    ) -> JSONResponse:
        """Create a standardized error response.
        
        Args:
            error: The exception that occurred
            request_id: Unique request identifier
            status_code: HTTP status code
            
        Returns:
            JSONResponse with error details
        """
        if isinstance(error, RAGChatbotException):
            error_dict = error.to_dict()
            error_dict["request_id"] = request_id
            
            # Map custom exceptions to HTTP status codes
            if isinstance(error, ValidationException):
                status_code = status.HTTP_400_BAD_REQUEST
            elif isinstance(error, AuthenticationException):
                status_code = status.HTTP_401_UNAUTHORIZED
            elif isinstance(error, ResourceNotFoundException):
                status_code = status.HTTP_404_NOT_FOUND
            elif isinstance(error, RateLimitException):
                status_code = status.HTTP_429_TOO_MANY_REQUESTS
            elif isinstance(error, FileProcessingException):
                status_code = status.HTTP_422_UNPROCESSABLE_ENTITY
            elif isinstance(error, (ExternalServiceException, TimeoutException)):
                status_code = status.HTTP_502_BAD_GATEWAY
            elif isinstance(error, ConfigurationException):
                status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
            
            return JSONResponse(
                status_code=status_code,
                content=error_dict
            )
        else:
            # Handle non-custom exceptions
            error_response = {
                "error": ErrorType.INTERNAL_ERROR,
                "message": "Internal server error",
                "timestamp": datetime.utcnow().isoformat(),
                "request_id": request_id
            }
            
            return JSONResponse(
                status_code=status_code,
                content=error_response
            )


async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Handle Pydantic validation errors."""
    request_id = ErrorHandler.generate_request_id()
    
    # Extract field errors
    field_errors = {}
    for error in exc.errors():
        field_path = " -> ".join(str(loc) for loc in error["loc"])
        field_errors[field_path] = error["msg"]
    
    ErrorHandler.log_error(exc, request_id, request, {"field_errors": field_errors})
    
    error_response = {
        "error": ErrorType.VALIDATION_ERROR,
        "message": "Request validation failed",
        "details": {
            "field_errors": field_errors,
            "error_count": len(exc.errors())
        },
        "timestamp": datetime.utcnow().isoformat(),
        "request_id": request_id
    }
    
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content=error_response
    )


async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    """Handle HTTP exceptions."""
    request_id = ErrorHandler.generate_request_id()
    
    ErrorHandler.log_error(exc, request_id, request)
    
    # If detail is already a dict (structured error), use it
    if isinstance(exc.detail, dict):
        error_response = exc.detail
        error_response["request_id"] = request_id
        if "timestamp" not in error_response:
            error_response["timestamp"] = datetime.utcnow().isoformat()
    else:
        # Create structured response for simple string details
        error_response = {
            "error": "http_error",
            "message": str(exc.detail),
            "timestamp": datetime.utcnow().isoformat(),
            "request_id": request_id
        }
    
    return JSONResponse(
        status_code=exc.status_code,
        content=error_response
    )


async def starlette_http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    """Handle Starlette HTTP exceptions."""
    request_id = ErrorHandler.generate_request_id()
    
    ErrorHandler.log_error(exc, request_id, request)
    
    error_response = {
        "error": "http_error",
        "message": exc.detail,
        "timestamp": datetime.utcnow().isoformat(),
        "request_id": request_id
    }
    
    return JSONResponse(
        status_code=exc.status_code,
        content=error_response
    )


async def custom_exception_handler(request: Request, exc: RAGChatbotException) -> JSONResponse:
    """Handle custom RAG chatbot exceptions."""
    request_id = ErrorHandler.generate_request_id()
    
    ErrorHandler.log_error(exc, request_id, request)
    
    return ErrorHandler.create_error_response(exc, request_id)


async def general_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Handle all other unexpected exceptions."""
    request_id = ErrorHandler.generate_request_id()
    
    ErrorHandler.log_error(exc, request_id, request)
    
    error_response = {
        "error": ErrorType.INTERNAL_ERROR,
        "message": "An unexpected error occurred",
        "details": {
            "error_type": type(exc).__name__
        },
        "timestamp": datetime.utcnow().isoformat(),
        "request_id": request_id
    }
    
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=error_response
    )


def setup_error_handlers(app) -> None:
    """Set up all error handlers for the FastAPI application.
    
    Args:
        app: FastAPI application instance
    """
    # Custom exception handlers
    app.add_exception_handler(RAGChatbotException, custom_exception_handler)
    
    # Built-in exception handlers
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(HTTPException, http_exception_handler)
    app.add_exception_handler(StarletteHTTPException, starlette_http_exception_handler)
    
    # Catch-all exception handler
    app.add_exception_handler(Exception, general_exception_handler)
    
    logger.info("Error handlers configured successfully")