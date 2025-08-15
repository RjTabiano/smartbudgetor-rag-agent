"""Tests for comprehensive error handling and logging."""

import pytest
import asyncio
import logging
from unittest.mock import Mock, patch, AsyncMock
from fastapi.testclient import TestClient
from fastapi import HTTPException

from app.core.exceptions import (
    RAGChatbotException,
    ValidationException,
    ExternalServiceException,
    TimeoutException,
    RateLimitException,
    FileProcessingException,
    EmbeddingException,
    LLMException,
    VectorStoreException,
    AuthenticationException,
    ResourceNotFoundException
)
from app.core.error_handlers import ErrorHandler
from app.core.rate_limiter import InMemoryRateLimiter, RateLimitMiddleware
from app.core.timeout_retry import with_timeout, with_retry, RetryConfig, CircuitBreaker
from app.services.embedding_service import EmbeddingService
from app.services.llm_service import LLMService
from app.services.pinecone_service import PineconeService
from app.main import create_app


class TestCustomExceptions:
    """Test custom exception classes."""
    
    def test_rag_chatbot_exception_basic(self):
        """Test basic RAGChatbotException functionality."""
        exc = RAGChatbotException("Test error", error_code="test_error")
        
        assert str(exc) == "Test error"
        assert exc.error_code == "test_error"
        assert exc.message == "Test error"
        assert exc.details == {}
        assert exc.timestamp is not None
    
    def test_rag_chatbot_exception_with_details(self):
        """Test RAGChatbotException with details and cause."""
        original_error = ValueError("Original error")
        details = {"field": "test", "value": 123}
        
        exc = RAGChatbotException(
            "Test error",
            error_code="test_error",
            details=details,
            cause=original_error
        )
        
        assert exc.details == details
        assert exc.cause == original_error
        
        error_dict = exc.to_dict()
        assert error_dict["error"] == "test_error"
        assert error_dict["message"] == "Test error"
        assert error_dict["details"] == details
        assert error_dict["cause"] == "Original error"
        assert "timestamp" in error_dict
    
    def test_validation_exception(self):
        """Test ValidationException with field information."""
        exc = ValidationException(
            "Invalid field value",
            field="email",
            value="invalid-email"
        )
        
        assert exc.error_code == "validation_error"
        assert exc.details["field"] == "email"
        assert exc.details["invalid_value"] == "invalid-email"
    
    def test_external_service_exception(self):
        """Test ExternalServiceException with service details."""
        exc = ExternalServiceException(
            "Service unavailable",
            service_name="gemini-api",
            status_code=503,
            retry_after=30
        )
        
        assert exc.error_code == "external_service_error"
        assert exc.details["service_name"] == "gemini-api"
        assert exc.details["status_code"] == 503
        assert exc.details["retry_after"] == 30
    
    def test_timeout_exception(self):
        """Test TimeoutException with operation details."""
        exc = TimeoutException(
            "Operation timed out",
            operation="embedding_creation",
            timeout_seconds=30.0
        )
        
        assert exc.error_code == "timeout_error"
        assert exc.details["operation"] == "embedding_creation"
        assert exc.details["timeout_seconds"] == 30.0
    
    def test_rate_limit_exception(self):
        """Test RateLimitException with rate limit details."""
        exc = RateLimitException(
            "Rate limit exceeded",
            retry_after=60,
            limit=100,
            window=60
        )
        
        assert exc.error_code == "rate_limit_error"
        assert exc.details["retry_after"] == 60
        assert exc.details["rate_limit"] == 100
        assert exc.details["window_seconds"] == 60
    
    def test_file_processing_exception(self):
        """Test FileProcessingException with file details."""
        exc = FileProcessingException(
            "Failed to process PDF",
            file_name="document.pdf",
            processing_stage="text_extraction",
            file_size=1024000
        )
        
        assert exc.error_code == "file_processing_error"
        assert exc.details["file_name"] == "document.pdf"
        assert exc.details["processing_stage"] == "text_extraction"
        assert exc.details["file_size"] == 1024000


class TestErrorHandler:
    """Test error handler functionality."""
    
    def test_generate_request_id(self):
        """Test request ID generation."""
        request_id = ErrorHandler.generate_request_id()
        
        assert isinstance(request_id, str)
        assert len(request_id) > 0
        
        # Should generate unique IDs
        request_id2 = ErrorHandler.generate_request_id()
        assert request_id != request_id2
    
    def test_create_error_response_custom_exception(self):
        """Test error response creation for custom exceptions."""
        exc = ValidationException("Invalid input", field="email")
        request_id = "test-request-id"
        
        response = ErrorHandler.create_error_response(exc, request_id)
        
        assert response.status_code == 400
        content = response.body.decode()
        assert "validation_error" in content
        assert "Invalid input" in content
        assert request_id in content
    
    def test_create_error_response_generic_exception(self):
        """Test error response creation for generic exceptions."""
        exc = ValueError("Generic error")
        request_id = "test-request-id"
        
        response = ErrorHandler.create_error_response(exc, request_id)
        
        assert response.status_code == 500
        content = response.body.decode()
        assert "internal_error" in content
        assert request_id in content


class TestRateLimiter:
    """Test rate limiting functionality."""
    
    def test_in_memory_rate_limiter_basic(self):
        """Test basic rate limiter functionality."""
        limiter = InMemoryRateLimiter(requests_per_window=5, window_seconds=60)
        client_id = "test-client"
        
        # First 5 requests should be allowed
        for i in range(5):
            is_allowed, retry_after = limiter.is_allowed(client_id)
            assert is_allowed is True
            assert retry_after is None
        
        # 6th request should be denied
        is_allowed, retry_after = limiter.is_allowed(client_id)
        assert is_allowed is False
        assert retry_after is not None
        assert retry_after > 0
    
    def test_in_memory_rate_limiter_stats(self):
        """Test rate limiter statistics."""
        limiter = InMemoryRateLimiter(requests_per_window=10, window_seconds=60)
        client_id = "test-client"
        
        # Make some requests
        for i in range(3):
            limiter.is_allowed(client_id)
        
        stats = limiter.get_client_stats(client_id)
        assert stats["requests_in_window"] == 3
        assert stats["requests_remaining"] == 7
        assert stats["window_seconds"] == 60
    
    def test_in_memory_rate_limiter_cleanup(self):
        """Test rate limiter cleanup functionality."""
        limiter = InMemoryRateLimiter(requests_per_window=5, window_seconds=1)
        client_id = "test-client"
        
        # Make a request
        limiter.is_allowed(client_id)
        assert len(limiter.client_requests) == 1
        
        # Wait for window to expire
        import time
        time.sleep(1.1)
        
        # Cleanup should remove expired entries
        limiter.cleanup_old_entries()
        assert len(limiter.client_requests) == 0
    
    def test_rate_limiter_clear_client(self):
        """Test clearing rate limit for specific client."""
        limiter = InMemoryRateLimiter(requests_per_window=5, window_seconds=60)
        client_id = "test-client"
        
        # Make requests to hit limit
        for i in range(5):
            limiter.is_allowed(client_id)
        
        # Should be rate limited
        is_allowed, _ = limiter.is_allowed(client_id)
        assert is_allowed is False
        
        # Clear client
        limiter.clear_client(client_id)
        
        # Should be allowed again
        is_allowed, _ = limiter.is_allowed(client_id)
        assert is_allowed is True


class TestTimeoutRetry:
    """Test timeout and retry functionality."""
    
    @pytest.mark.asyncio
    async def test_with_timeout_success(self):
        """Test successful operation within timeout."""
        async def quick_operation():
            await asyncio.sleep(0.1)
            return "success"
        
        result = await with_timeout(quick_operation(), 1.0, "test_operation")
        assert result == "success"
    
    @pytest.mark.asyncio
    async def test_with_timeout_failure(self):
        """Test operation that times out."""
        async def slow_operation():
            await asyncio.sleep(2.0)
            return "success"
        
        with pytest.raises(TimeoutException) as exc_info:
            await with_timeout(slow_operation(), 0.5, "test_operation")
        
        assert "test_operation" in str(exc_info.value)
        assert exc_info.value.details["timeout_seconds"] == 0.5
    
    @pytest.mark.asyncio
    async def test_with_retry_success_first_attempt(self):
        """Test successful operation on first attempt."""
        call_count = 0
        
        async def successful_operation():
            nonlocal call_count
            call_count += 1
            return "success"
        
        result = await with_retry(
            successful_operation,
            retry_config=RetryConfig(max_retries=3),
            operation_name="test_operation"
        )
        
        assert result == "success"
        assert call_count == 1
    
    @pytest.mark.asyncio
    async def test_with_retry_success_after_failures(self):
        """Test successful operation after some failures."""
        call_count = 0
        
        async def flaky_operation():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise ConnectionError("Temporary failure")
            return "success"
        
        result = await with_retry(
            flaky_operation,
            retry_config=RetryConfig(max_retries=3, base_delay=0.01),
            retryable_exceptions=[ConnectionError],
            operation_name="test_operation"
        )
        
        assert result == "success"
        assert call_count == 3
    
    @pytest.mark.asyncio
    async def test_with_retry_max_retries_exceeded(self):
        """Test operation that fails all retry attempts."""
        call_count = 0
        
        async def failing_operation():
            nonlocal call_count
            call_count += 1
            raise ConnectionError("Persistent failure")
        
        with pytest.raises(ConnectionError):
            await with_retry(
                failing_operation,
                retry_config=RetryConfig(max_retries=2, base_delay=0.01),
                retryable_exceptions=[ConnectionError],
                operation_name="test_operation"
            )
        
        assert call_count == 3  # Initial attempt + 2 retries
    
    @pytest.mark.asyncio
    async def test_with_retry_non_retryable_exception(self):
        """Test operation with non-retryable exception."""
        call_count = 0
        
        async def operation_with_non_retryable_error():
            nonlocal call_count
            call_count += 1
            raise ValueError("Non-retryable error")
        
        with pytest.raises(ValueError):
            await with_retry(
                operation_with_non_retryable_error,
                retry_config=RetryConfig(max_retries=3),
                retryable_exceptions=[ConnectionError],
                operation_name="test_operation"
            )
        
        assert call_count == 1  # Should not retry


class TestCircuitBreaker:
    """Test circuit breaker functionality."""
    
    @pytest.mark.asyncio
    async def test_circuit_breaker_closed_state(self):
        """Test circuit breaker in closed state."""
        circuit_breaker = CircuitBreaker(failure_threshold=3, recovery_timeout=1.0)
        
        async def successful_operation():
            return "success"
        
        result = await circuit_breaker.call(successful_operation)
        assert result == "success"
        assert circuit_breaker.state == "closed"
        assert circuit_breaker.failure_count == 0
    
    @pytest.mark.asyncio
    async def test_circuit_breaker_open_state(self):
        """Test circuit breaker opening after failures."""
        circuit_breaker = CircuitBreaker(failure_threshold=2, recovery_timeout=1.0)
        
        async def failing_operation():
            raise Exception("Service failure")
        
        # First two failures should be allowed through
        for i in range(2):
            with pytest.raises(Exception):
                await circuit_breaker.call(failing_operation)
        
        assert circuit_breaker.state == "open"
        assert circuit_breaker.failure_count == 2
        
        # Next call should fail fast with circuit breaker exception
        with pytest.raises(ExternalServiceException) as exc_info:
            await circuit_breaker.call(failing_operation)
        
        assert "Circuit breaker is open" in str(exc_info.value)
    
    @pytest.mark.asyncio
    async def test_circuit_breaker_half_open_recovery(self):
        """Test circuit breaker recovery from open to closed state."""
        circuit_breaker = CircuitBreaker(failure_threshold=2, recovery_timeout=0.1)
        
        async def failing_operation():
            raise Exception("Service failure")
        
        async def successful_operation():
            return "success"
        
        # Trigger circuit breaker to open
        for i in range(2):
            with pytest.raises(Exception):
                await circuit_breaker.call(failing_operation)
        
        assert circuit_breaker.state == "open"
        
        # Wait for recovery timeout
        await asyncio.sleep(0.2)
        
        # Next successful call should close the circuit
        result = await circuit_breaker.call(successful_operation)
        assert result == "success"
        assert circuit_breaker.state == "closed"
        assert circuit_breaker.failure_count == 0


class TestServiceErrorHandling:
    """Test error handling in service classes."""
    
    @pytest.mark.asyncio
    async def test_embedding_service_validation_error(self):
        """Test embedding service validation error handling."""
        service = EmbeddingService()
        
        with pytest.raises(ValidationException) as exc_info:
            await service.create_embedding("")
        
        assert exc_info.value.error_code == "validation_error"
        assert "empty" in str(exc_info.value).lower()
    
    @pytest.mark.asyncio
    async def test_embedding_service_text_too_long(self):
        """Test embedding service text length validation."""
        service = EmbeddingService()
        long_text = "x" * 25000  # Exceeds limit
        
        with pytest.raises(ValidationException) as exc_info:
            await service.create_embedding(long_text)
        
        assert "too long" in str(exc_info.value).lower()
        assert exc_info.value.details["max_length"] == 20000
    
    @pytest.mark.asyncio
    async def test_llm_service_validation_error(self):
        """Test LLM service validation error handling."""
        service = LLMService()
        
        with pytest.raises(ValidationException) as exc_info:
            await service.generate_response("", [])
        
        assert exc_info.value.error_code == "validation_error"
        assert "empty" in str(exc_info.value).lower()
    
    @pytest.mark.asyncio
    async def test_pinecone_service_validation_error(self):
        """Test Pinecone service validation error handling."""
        service = PineconeService()
        
        with pytest.raises(ValidationException) as exc_info:
            await service.upsert_vectors([])
        
        assert exc_info.value.error_code == "validation_error"
        assert "empty" in str(exc_info.value).lower()
    
    @pytest.mark.asyncio
    async def test_pinecone_service_invalid_vector_format(self):
        """Test Pinecone service vector format validation."""
        service = PineconeService()
        invalid_vectors = [{"id": "test"}]  # Missing 'values' field
        
        with pytest.raises(ValidationException) as exc_info:
            await service.upsert_vectors(invalid_vectors)
        
        assert "must have 'id' and 'values' fields" in str(exc_info.value)


class TestAPIErrorHandling:
    """Test API-level error handling."""
    
    def test_api_validation_error_response(self):
        """Test API validation error response format."""
        app = create_app()
        client = TestClient(app)
        
        # Send invalid chat request (empty message)
        response = client.post("/api/chat", json={"message": ""})
        
        assert response.status_code == 400
        data = response.json()
        assert data["error"] == "validation_error"
        assert "request_id" in data
        assert "timestamp" in data
    
    def test_api_file_too_large_error(self):
        """Test API file size validation."""
        app = create_app()
        client = TestClient(app)
        
        # Create a large file content (simulate > 50MB)
        large_content = b"x" * (51 * 1024 * 1024)
        
        response = client.post(
            "/api/ingest",
            files={"file": ("large.pdf", large_content, "application/pdf")}
        )
        
        assert response.status_code == 413
        data = response.json()
        assert data["error"] == "validation_error"
        assert "too large" in data["message"].lower()
    
    def test_api_invalid_file_type_error(self):
        """Test API file type validation."""
        app = create_app()
        client = TestClient(app)
        
        response = client.post(
            "/api/ingest",
            files={"file": ("test.txt", b"test content", "text/plain")}
        )
        
        assert response.status_code == 400
        data = response.json()
        assert data["error"] == "validation_error"
        assert "pdf" in data["message"].lower()
    
    def test_api_rate_limiting(self):
        """Test API rate limiting functionality."""
        app = create_app()
        client = TestClient(app)
        
        # Make requests up to the rate limit
        # Note: This test might need adjustment based on actual rate limit settings
        responses = []
        for i in range(10):  # Assuming rate limit is less than 10
            response = client.post("/api/chat", json={"message": f"test message {i}"})
            responses.append(response)
        
        # Check that rate limit headers are present
        last_response = responses[-1]
        assert "X-RateLimit-Limit" in last_response.headers
        assert "X-RateLimit-Remaining" in last_response.headers
        assert "X-RateLimit-Reset" in last_response.headers


@pytest.mark.asyncio
async def test_logging_configuration():
    """Test that logging is properly configured."""
    from app.core.logging import setup_logging, get_logger
    
    setup_logging()
    logger = get_logger("test_module")
    
    assert isinstance(logger, logging.Logger)
    assert logger.name == "ecommerce_rag_chatbot.test_module"
    
    # Test that logger can log messages
    logger.info("Test log message")
    logger.error("Test error message")
    logger.debug("Test debug message")


if __name__ == "__main__":
    pytest.main([__file__])