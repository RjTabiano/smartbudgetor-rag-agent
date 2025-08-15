"""Custom exceptions for the RAG chatbot application."""

from typing import Optional, Dict, Any
from datetime import datetime


class RAGChatbotException(Exception):
    """Base exception for RAG chatbot application."""
    
    def __init__(
        self,
        message: str,
        error_code: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        cause: Optional[Exception] = None
    ):
        """Initialize the exception.
        
        Args:
            message: Human-readable error message
            error_code: Machine-readable error code
            details: Additional error details
            cause: Original exception that caused this error
        """
        super().__init__(message)
        self.message = message
        self.error_code = error_code or self.__class__.__name__
        self.details = details or {}
        self.cause = cause
        self.timestamp = datetime.utcnow()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert exception to dictionary format."""
        result = {
            "error": self.error_code,
            "message": self.message,
            "timestamp": self.timestamp.isoformat()
        }
        
        if self.details:
            result["details"] = self.details
        
        if self.cause:
            result["cause"] = str(self.cause)
        
        return result


class ValidationException(RAGChatbotException):
    """Exception for validation errors."""
    
    def __init__(
        self,
        message: str,
        field: Optional[str] = None,
        value: Optional[Any] = None,
        **kwargs
    ):
        details = kwargs.get('details', {})
        if field:
            details['field'] = field
        if value is not None:
            details['invalid_value'] = str(value)
        
        super().__init__(
            message=message,
            error_code="validation_error",
            details=details,
            **{k: v for k, v in kwargs.items() if k != 'details'}
        )


class ExternalServiceException(RAGChatbotException):
    """Exception for external service failures."""
    
    def __init__(
        self,
        message: str,
        service_name: str,
        status_code: Optional[int] = None,
        retry_after: Optional[int] = None,
        **kwargs
    ):
        details = kwargs.get('details', {})
        details['service_name'] = service_name
        
        if status_code:
            details['status_code'] = status_code
        if retry_after:
            details['retry_after'] = retry_after
        
        super().__init__(
            message=message,
            error_code="external_service_error",
            details=details,
            **{k: v for k, v in kwargs.items() if k != 'details'}
        )


class TimeoutException(RAGChatbotException):
    """Exception for timeout errors."""
    
    def __init__(
        self,
        message: str,
        operation: str,
        timeout_seconds: float,
        **kwargs
    ):
        details = kwargs.get('details', {})
        details.update({
            'operation': operation,
            'timeout_seconds': timeout_seconds
        })
        
        super().__init__(
            message=message,
            error_code="timeout_error",
            details=details,
            **{k: v for k, v in kwargs.items() if k != 'details'}
        )


class RateLimitException(RAGChatbotException):
    """Exception for rate limiting errors."""
    
    def __init__(
        self,
        message: str,
        retry_after: int,
        limit: int,
        window: int,
        **kwargs
    ):
        details = kwargs.get('details', {})
        details.update({
            'retry_after': retry_after,
            'rate_limit': limit,
            'window_seconds': window
        })
        
        super().__init__(
            message=message,
            error_code="rate_limit_error",
            details=details,
            **{k: v for k, v in kwargs.items() if k != 'details'}
        )


class FileProcessingException(RAGChatbotException):
    """Exception for file processing errors."""
    
    def __init__(
        self,
        message: str,
        file_name: Optional[str] = None,
        processing_stage: Optional[str] = None,
        file_size: Optional[int] = None,
        **kwargs
    ):
        details = kwargs.get('details', {})
        
        if file_name:
            details['file_name'] = file_name
        if processing_stage:
            details['processing_stage'] = processing_stage
        if file_size:
            details['file_size'] = file_size
        
        super().__init__(
            message=message,
            error_code="file_processing_error",
            details=details,
            **{k: v for k, v in kwargs.items() if k != 'details'}
        )


class EmbeddingException(ExternalServiceException):
    """Exception for embedding service errors."""
    
    def __init__(self, message: str, **kwargs):
        super().__init__(
            message=message,
            service_name="embedding_service",
            **kwargs
        )


class LLMException(ExternalServiceException):
    """Exception for LLM service errors."""
    
    def __init__(self, message: str, **kwargs):
        super().__init__(
            message=message,
            service_name="llm_service",
            **kwargs
        )


class VectorStoreException(ExternalServiceException):
    """Exception for vector store errors."""
    
    def __init__(self, message: str, **kwargs):
        super().__init__(
            message=message,
            service_name="vector_store",
            **kwargs
        )


class ConfigurationException(RAGChatbotException):
    """Exception for configuration errors."""
    
    def __init__(
        self,
        message: str,
        config_key: Optional[str] = None,
        **kwargs
    ):
        details = kwargs.get('details', {})
        if config_key:
            details['config_key'] = config_key
        
        super().__init__(
            message=message,
            error_code="configuration_error",
            details=details,
            **{k: v for k, v in kwargs.items() if k != 'details'}
        )


class AuthenticationException(RAGChatbotException):
    """Exception for authentication errors."""
    
    def __init__(self, message: str, service: Optional[str] = None, **kwargs):
        details = kwargs.get('details', {})
        if service:
            details['service'] = service
        
        super().__init__(
            message=message,
            error_code="authentication_error",
            details=details,
            **{k: v for k, v in kwargs.items() if k != 'details'}
        )


class ResourceNotFoundException(RAGChatbotException):
    """Exception for resource not found errors."""
    
    def __init__(
        self,
        message: str,
        resource_type: Optional[str] = None,
        resource_id: Optional[str] = None,
        **kwargs
    ):
        details = kwargs.get('details', {})
        if resource_type:
            details['resource_type'] = resource_type
        if resource_id:
            details['resource_id'] = resource_id
        
        super().__init__(
            message=message,
            error_code="not_found_error",
            details=details,
            **{k: v for k, v in kwargs.items() if k != 'details'}
        )