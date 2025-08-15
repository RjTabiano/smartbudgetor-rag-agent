"""Tests for error handling edge cases and scenarios."""

import pytest
import asyncio
import json
from unittest.mock import Mock, patch, AsyncMock, MagicMock
from fastapi.testclient import TestClient
from google.api_core.exceptions import (
    GoogleAPIError,
    ServiceUnavailable,
    DeadlineExceeded,
    ResourceExhausted
)
from pinecone.exceptions import PineconeException

from app.core.exceptions import (
    ExternalServiceException,
    TimeoutException,
    AuthenticationException,
    EmbeddingException,
    LLMException,
    VectorStoreException
)
from app.services.embedding_service import EmbeddingService
from app.services.llm_service import LLMService
from app.services.pinecone_service import PineconeService
from app.services.rag_service import RAGService
from app.main import create_app


class TestExternalServiceFailures:
    """Test handling of external service failures."""
    
    @pytest.mark.asyncio
    async def test_embedding_service_api_key_error(self):
        """Test embedding service with invalid API key."""
        with patch('google.generativeai.embed_content') as mock_embed:
            mock_embed.side_effect = GoogleAPIError("Invalid API key")
            
            service = EmbeddingService()
            
            with pytest.raises(AuthenticationException) as exc_info:
                await service.create_embedding("test text")
            
            assert exc_info.value.details["service"] == "gemini_embedding"
    
    @pytest.mark.asyncio
    async def test_embedding_service_service_unavailable(self):
        """Test embedding service when external service is unavailable."""
        with patch('google.generativeai.embed_content') as mock_embed:
            mock_embed.side_effect = ServiceUnavailable("Service temporarily unavailable")
            
            service = EmbeddingService()
            
            with pytest.raises(EmbeddingException):
                await service.create_embedding("test text")
    
    @pytest.mark.asyncio
    async def test_embedding_service_deadline_exceeded(self):
        """Test embedding service timeout handling."""
        with patch('google.generativeai.embed_content') as mock_embed:
            mock_embed.side_effect = DeadlineExceeded("Request deadline exceeded")
            
            service = EmbeddingService()
            
            with pytest.raises(EmbeddingException):
                await service.create_embedding("test text")
    
    @pytest.mark.asyncio
    async def test_embedding_service_resource_exhausted(self):
        """Test embedding service rate limiting."""
        with patch('google.generativeai.embed_content') as mock_embed:
            mock_embed.side_effect = ResourceExhausted("Quota exceeded")
            
            service = EmbeddingService()
            
            with pytest.raises(EmbeddingException):
                await service.create_embedding("test text")
    
    @pytest.mark.asyncio
    async def test_llm_service_api_key_error(self):
        """Test LLM service with invalid API key."""
        with patch.object(LLMService, 'generative_model') as mock_model:
            mock_model.generate_content.side_effect = GoogleAPIError("Invalid API key")
            
            service = LLMService()
            
            with pytest.raises(AuthenticationException) as exc_info:
                await service.generate_response("test question", [])
            
            assert exc_info.value.details["service"] == "gemini_llm"
    
    @pytest.mark.asyncio
    async def test_llm_service_empty_response(self):
        """Test LLM service handling empty responses."""
        with patch.object(LLMService, 'generative_model') as mock_model:
            mock_response = Mock()
            mock_response.text = ""
            mock_model.generate_content.return_value = mock_response
            
            service = LLMService()
            
            with pytest.raises(LLMException) as exc_info:
                await service.generate_response("test question", [])
            
            assert "Empty response" in str(exc_info.value)
    
    @pytest.mark.asyncio
    async def test_pinecone_service_authentication_error(self):
        """Test Pinecone service with invalid API key."""
        with patch('pinecone.Pinecone') as mock_pinecone:
            mock_pinecone.side_effect = Exception("Invalid API key")
            
            service = PineconeService()
            
            with pytest.raises(AuthenticationException) as exc_info:
                await service.upsert_vectors([{"id": "test", "values": [1.0, 2.0]}])
            
            assert exc_info.value.details["service"] == "pinecone"
    
    @pytest.mark.asyncio
    async def test_pinecone_service_index_not_found(self):
        """Test Pinecone service with non-existent index."""
        with patch('pinecone.Pinecone') as mock_pinecone_class:
            mock_client = Mock()
            mock_pinecone_class.return_value = mock_client
            mock_client.Index.side_effect = Exception("Index not found")
            
            service = PineconeService()
            
            with pytest.raises(VectorStoreException):
                await service.upsert_vectors([{"id": "test", "values": [1.0, 2.0]}])
    
    @pytest.mark.asyncio
    async def test_pinecone_service_connection_error(self):
        """Test Pinecone service connection failures."""
        with patch('pinecone.Pinecone') as mock_pinecone_class:
            mock_client = Mock()
            mock_pinecone_class.return_value = mock_client
            mock_index = Mock()
            mock_client.Index.return_value = mock_index
            mock_index.upsert.side_effect = ConnectionError("Connection failed")
            
            service = PineconeService()
            
            with pytest.raises(VectorStoreException):
                await service.upsert_vectors([{"id": "test", "values": [1.0, 2.0]}])


class TestRAGServiceErrorPropagation:
    """Test error propagation through RAG service."""
    
    @pytest.mark.asyncio
    async def test_rag_service_embedding_failure(self):
        """Test RAG service when embedding creation fails."""
        with patch.object(EmbeddingService, 'create_query_embedding') as mock_embed:
            mock_embed.side_effect = EmbeddingException("Embedding failed")
            
            rag_service = RAGService()
            
            with pytest.raises(RuntimeError) as exc_info:
                await rag_service.retrieve_context("test query")
            
            assert "Context retrieval failed" in str(exc_info.value)
    
    @pytest.mark.asyncio
    async def test_rag_service_vector_search_failure(self):
        """Test RAG service when vector search fails."""
        with patch.object(EmbeddingService, 'create_query_embedding') as mock_embed:
            mock_embed.return_value = [1.0, 2.0, 3.0]
            
            with patch.object(PineconeService, 'query_vectors') as mock_query:
                mock_query.side_effect = VectorStoreException("Vector search failed")
                
                rag_service = RAGService()
                
                with pytest.raises(RuntimeError) as exc_info:
                    await rag_service.retrieve_context("test query")
                
                assert "Context retrieval failed" in str(exc_info.value)
    
    @pytest.mark.asyncio
    async def test_rag_service_llm_failure(self):
        """Test RAG service when LLM generation fails."""
        with patch.object(EmbeddingService, 'create_query_embedding') as mock_embed:
            mock_embed.return_value = [1.0, 2.0, 3.0]
            
            with patch.object(PineconeService, 'query_vectors') as mock_query:
                mock_query.return_value = [
                    {
                        "id": "test",
                        "score": 0.9,
                        "metadata": {
                            "text": "test content",
                            "source": "test.pdf",
                            "page": 1
                        }
                    }
                ]
                
                with patch.object(LLMService, 'generate_response') as mock_llm:
                    mock_llm.side_effect = LLMException("LLM generation failed")
                    
                    rag_service = RAGService()
                    
                    with pytest.raises(RuntimeError) as exc_info:
                        await rag_service.generate_answer("test query", [])
                    
                    assert "Answer generation failed" in str(exc_info.value)
    
    @pytest.mark.asyncio
    async def test_rag_service_no_context_found(self):
        """Test RAG service when no relevant context is found."""
        with patch.object(EmbeddingService, 'create_query_embedding') as mock_embed:
            mock_embed.return_value = [1.0, 2.0, 3.0]
            
            with patch.object(PineconeService, 'query_vectors') as mock_query:
                # Return results with low similarity scores
                mock_query.return_value = [
                    {
                        "id": "test",
                        "score": 0.3,  # Below threshold
                        "metadata": {
                            "text": "irrelevant content",
                            "source": "test.pdf",
                            "page": 1
                        }
                    }
                ]
                
                rag_service = RAGService()
                context = await rag_service.retrieve_context("test query")
                
                # Should return empty list when no relevant context
                assert len(context) == 0


class TestConcurrentErrorHandling:
    """Test error handling under concurrent load."""
    
    @pytest.mark.asyncio
    async def test_concurrent_embedding_failures(self):
        """Test handling multiple concurrent embedding failures."""
        async def failing_embedding_task():
            service = EmbeddingService()
            with patch('google.generativeai.embed_content') as mock_embed:
                mock_embed.side_effect = ServiceUnavailable("Service unavailable")
                try:
                    await service.create_embedding("test text")
                except EmbeddingException:
                    return "failed"
                return "success"
        
        # Run multiple concurrent tasks
        tasks = [failing_embedding_task() for _ in range(5)]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # All should fail gracefully
        for result in results:
            assert result == "failed"
    
    @pytest.mark.asyncio
    async def test_concurrent_rate_limiting(self):
        """Test rate limiting under concurrent load."""
        from app.core.rate_limiter import InMemoryRateLimiter
        
        limiter = InMemoryRateLimiter(requests_per_window=5, window_seconds=60)
        client_id = "test-client"
        
        async def make_request():
            is_allowed, retry_after = limiter.is_allowed(client_id)
            return is_allowed
        
        # Run concurrent requests
        tasks = [make_request() for _ in range(10)]
        results = await asyncio.gather(*tasks)
        
        # Should have some allowed and some denied
        allowed_count = sum(1 for r in results if r)
        denied_count = sum(1 for r in results if not r)
        
        assert allowed_count <= 5  # Rate limit
        assert denied_count >= 5   # Excess requests


class TestErrorRecovery:
    """Test error recovery scenarios."""
    
    @pytest.mark.asyncio
    async def test_service_recovery_after_failure(self):
        """Test service recovery after temporary failure."""
        call_count = 0
        
        def mock_embed_content(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count <= 2:
                raise ServiceUnavailable("Temporary failure")
            return {"embedding": [1.0, 2.0, 3.0]}
        
        with patch('google.generativeai.embed_content', side_effect=mock_embed_content):
            service = EmbeddingService()
            
            # First call should succeed after retries
            result = await service.create_embedding("test text")
            assert result == [1.0, 2.0, 3.0]
            assert call_count == 3  # 2 failures + 1 success
    
    @pytest.mark.asyncio
    async def test_circuit_breaker_recovery(self):
        """Test circuit breaker recovery after failures."""
        from app.core.timeout_retry import CircuitBreaker
        
        circuit_breaker = CircuitBreaker(failure_threshold=2, recovery_timeout=0.1)
        call_count = 0
        
        async def flaky_operation():
            nonlocal call_count
            call_count += 1
            if call_count <= 2:
                raise Exception("Service failure")
            return "success"
        
        # First two calls should fail and open circuit
        for i in range(2):
            with pytest.raises(Exception):
                await circuit_breaker.call(flaky_operation)
        
        assert circuit_breaker.state == "open"
        
        # Wait for recovery timeout
        await asyncio.sleep(0.2)
        
        # Next call should succeed and close circuit
        result = await circuit_breaker.call(flaky_operation)
        assert result == "success"
        assert circuit_breaker.state == "closed"


class TestAPIErrorScenarios:
    """Test API-level error scenarios."""
    
    def test_malformed_json_request(self):
        """Test handling of malformed JSON requests."""
        app = create_app()
        client = TestClient(app)
        
        response = client.post(
            "/api/chat",
            data="invalid json",
            headers={"Content-Type": "application/json"}
        )
        
        assert response.status_code == 422
        data = response.json()
        assert "error" in data
        assert "request_id" in data
    
    def test_missing_required_fields(self):
        """Test handling of requests with missing required fields."""
        app = create_app()
        client = TestClient(app)
        
        response = client.post("/api/chat", json={})  # Missing 'message' field
        
        assert response.status_code == 422
        data = response.json()
        assert data["error"] == "validation_error"
        assert "field_errors" in data["details"]
    
    def test_invalid_file_upload(self):
        """Test handling of invalid file uploads."""
        app = create_app()
        client = TestClient(app)
        
        # No file provided
        response = client.post("/api/ingest")
        
        assert response.status_code == 422
        data = response.json()
        assert "error" in data
    
    def test_empty_file_upload(self):
        """Test handling of empty file uploads."""
        app = create_app()
        client = TestClient(app)
        
        response = client.post(
            "/api/ingest",
            files={"file": ("empty.pdf", b"", "application/pdf")}
        )
        
        assert response.status_code == 400
        data = response.json()
        assert "empty" in data["message"].lower()
    
    @patch('app.services.rag_service.RAGService.generate_response')
    def test_internal_service_error_handling(self, mock_generate):
        """Test handling of internal service errors."""
        mock_generate.side_effect = RuntimeError("Internal service error")
        
        app = create_app()
        client = TestClient(app)
        
        response = client.post("/api/chat", json={"message": "test message"})
        
        assert response.status_code == 502
        data = response.json()
        assert data["error"] == "external_service_error"
        assert "request_id" in data
    
    def test_health_check_with_service_failures(self):
        """Test health check when services are failing."""
        with patch('app.services.rag_service.RAGService.health_check') as mock_health:
            mock_health.side_effect = Exception("Health check failed")
            
            app = create_app()
            client = TestClient(app)
            
            response = client.get("/api/health")
            
            # Health check should still return a response, even if degraded
            assert response.status_code == 200
            data = response.json()
            assert "overall_status" in data


class TestLoggingErrorScenarios:
    """Test logging in error scenarios."""
    
    def test_logging_with_sensitive_data_filtering(self):
        """Test that sensitive data is not logged in errors."""
        from app.core.error_handlers import ErrorHandler
        from app.core.exceptions import AuthenticationException
        
        # Create an error with potentially sensitive data
        error = AuthenticationException(
            "Authentication failed with API key: sk-1234567890abcdef",
            service="test_service"
        )
        
        request_id = "test-request-id"
        
        # The error handler should not log the full API key
        with patch('app.core.error_handlers.logger') as mock_logger:
            ErrorHandler.log_error(error, request_id)
            
            # Check that logger was called
            assert mock_logger.warning.called or mock_logger.error.called
            
            # The logged message should not contain the full API key
            logged_calls = mock_logger.warning.call_args_list + mock_logger.error.call_args_list
            for call in logged_calls:
                logged_message = str(call)
                assert "sk-1234567890abcdef" not in logged_message
    
    def test_error_context_logging(self):
        """Test that error context is properly logged."""
        from app.core.error_handlers import ErrorHandler
        from fastapi import Request
        
        # Mock request object
        mock_request = Mock(spec=Request)
        mock_request.method = "POST"
        mock_request.url = "http://test.com/api/chat"
        mock_request.client.host = "127.0.0.1"
        
        error = Exception("Test error")
        request_id = "test-request-id"
        additional_context = {"user_id": "test-user"}
        
        with patch('app.core.error_handlers.logger') as mock_logger:
            ErrorHandler.log_error(error, request_id, mock_request, additional_context)
            
            # Check that context information was logged
            assert mock_logger.error.called
            logged_message = str(mock_logger.error.call_args)
            assert request_id in logged_message
            assert "POST" in logged_message
            assert "test-user" in logged_message


if __name__ == "__main__":
    pytest.main([__file__])