"""Integration tests for FastAPI endpoints."""

import pytest
import pytest_asyncio
import asyncio
import tempfile
import os
from pathlib import Path
from unittest.mock import AsyncMock, patch, MagicMock
import httpx
from httpx import AsyncClient

# Set test environment variables before importing app modules
os.environ.update({
    "GOOGLE_API_KEY": "test-google-api-key",
    "PINECONE_API_KEY": "test-pinecone-api-key", 
    "PINECONE_INDEX_NAME": "test-index",
    "RAG_NAMESPACE": "test-namespace",
    "APP_NAME": "Test RAG Chatbot",
    "APP_VERSION": "1.0.0-test",
    "DEBUG": "true"
})

from app.main import create_app
from app.models.chat import ChatResponse
from app.models.ingestion import IngestResponse, IngestionStatus
from app.models.errors import ErrorType

# Configure pytest for async tests
pytestmark = pytest.mark.asyncio


@pytest.fixture(scope="session")
def app():
    """Create FastAPI app for testing."""
    return create_app()


@pytest_asyncio.fixture
async def client(app):
    """Create async HTTP client for testing."""
    # Clear any existing dependency overrides
    app.dependency_overrides.clear()
    transport = httpx.ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        ac.app = app  # Store reference to app for dependency overrides
        yield ac
    # Clean up after test
    app.dependency_overrides.clear()


@pytest.fixture
def sample_pdf_content():
    """Sample PDF content for testing."""
    # This is a minimal PDF content for testing
    return b"%PDF-1.4\n1 0 obj\n<<\n/Type /Catalog\n/Pages 2 0 R\n>>\nendobj\n2 0 obj\n<<\n/Type /Pages\n/Kids [3 0 R]\n/Count 1\n>>\nendobj\n3 0 obj\n<<\n/Type /Page\n/Parent 2 0 R\n/MediaBox [0 0 612 792]\n>>\nendobj\nxref\n0 4\n0000000000 65535 f \n0000000009 00000 n \n0000000074 00000 n \n0000000120 00000 n \ntrailer\n<<\n/Size 4\n/Root 1 0 R\n>>\nstartxref\n179\n%%EOF"


class TestRootEndpoints:
    """Test root and basic endpoints."""
    
    async def test_root_endpoint(self, client):
        """Test root endpoint returns API information."""
        response = await client.get("/")
        
        assert response.status_code == 200
        data = response.json()
        
        assert "app_name" in data
        assert "version" in data
        assert "status" in data
        assert data["status"] == "running"
        assert "endpoints" in data
        assert "/api/chat" in data["endpoints"]["chat"]
    
    async def test_basic_health_check(self, client):
        """Test basic health check endpoint."""
        response = await client.get("/health")
        
        assert response.status_code == 200
        data = response.json()
        
        assert data["status"] == "healthy"
        assert "app_name" in data
        assert "version" in data


class TestChatEndpoint:
    """Test chat API endpoint."""
    
    async def test_chat_success(self, client):
        """Test successful chat request."""
        # Mock RAG service
        mock_rag_service = AsyncMock()
        mock_response = ChatResponse(
            response="This is a test response",
            sources=["[source: test.pdf, p.1]"],
            session_id="test-session-123"
        )
        mock_rag_service.generate_response.return_value = mock_response
        
        # Override the dependency
        from app.api.routes import get_rag_service
        
        def get_mock_rag_service():
            return mock_rag_service
        
        client.app.dependency_overrides[get_rag_service] = get_mock_rag_service
        
        try:
            # Make request
            response = await client.post(
                "/api/chat",
                json={
                    "message": "What is your return policy?",
                    "session_id": "test-session-123"
                }
            )
            
            assert response.status_code == 200
            data = response.json()
            
            assert data["response"] == "This is a test response"
            assert data["sources"] == ["[source: test.pdf, p.1]"]
            assert data["session_id"] == "test-session-123"
            assert "timestamp" in data
            
            # Verify service was called correctly
            mock_rag_service.generate_response.assert_called_once()
        finally:
            # Clean up dependency override
            client.app.dependency_overrides.clear()
    
    async def test_chat_empty_message(self, client):
        """Test chat request with empty message."""
        response = await client.post(
            "/api/chat",
            json={"message": ""}
        )
        
        assert response.status_code == 422  # Pydantic validation error
        data = response.json()
        
        # Check for either format (detail or error)
        if "detail" in data:
            assert any("min_length" in str(error) for error in data["detail"])
        else:
            assert data["error"] == "validation_error"
            assert "validation failed" in data["message"].lower()
    
    async def test_chat_whitespace_message(self, client):
        """Test chat request with whitespace-only message."""
        response = await client.post(
            "/api/chat",
            json={"message": "   \n\t  "}
        )
        
        assert response.status_code == 400
        data = response.json()
        
        assert data["error"] == ErrorType.VALIDATION_ERROR
        assert "empty" in data["message"].lower()
    
    async def test_chat_missing_message(self, client):
        """Test chat request without message field."""
        response = await client.post(
            "/api/chat",
            json={"session_id": "test"}
        )
        
        assert response.status_code == 422  # Pydantic validation error
    
    @patch('app.api.routes.get_rag_service')
    async def test_chat_rag_service_error(self, mock_get_rag_service, client):
        """Test chat request when RAG service fails."""
        # Mock RAG service to raise RuntimeError
        mock_rag_service = AsyncMock()
        mock_rag_service.generate_response.side_effect = RuntimeError("Gemini API unavailable")
        mock_get_rag_service.return_value = mock_rag_service
        
        response = await client.post(
            "/api/chat",
            json={"message": "Test question"}
        )
        
        assert response.status_code == 502
        data = response.json()
        
        assert data["error"] == ErrorType.EXTERNAL_SERVICE_ERROR
        assert "AI service temporarily unavailable" in data["message"]
        assert "request_id" in data
    
    async def test_chat_validation_error(self, client):
        """Test chat request when RAG service raises ValueError."""
        # Mock RAG service to raise ValueError
        mock_rag_service = AsyncMock()
        mock_rag_service.generate_response.side_effect = ValueError("Invalid query format")
        
        # Override the dependency
        from app.api.routes import get_rag_service
        
        def get_mock_rag_service():
            return mock_rag_service
        
        client.app.dependency_overrides[get_rag_service] = get_mock_rag_service
        
        try:
            response = await client.post(
                "/api/chat",
                json={"message": "Test question"}
            )
            
            assert response.status_code == 400
            data = response.json()
            
            assert data["error"] == ErrorType.VALIDATION_ERROR
            assert "Invalid request" in data["message"]
        finally:
            client.app.dependency_overrides.clear()
    
    async def test_chat_unexpected_error(self, client):
        """Test chat request when unexpected error occurs."""
        # Mock RAG service to raise unexpected error
        mock_rag_service = AsyncMock()
        mock_rag_service.generate_response.side_effect = Exception("Unexpected error")
        
        # Override the dependency
        from app.api.routes import get_rag_service
        
        def get_mock_rag_service():
            return mock_rag_service
        
        client.app.dependency_overrides[get_rag_service] = get_mock_rag_service
        
        try:
            response = await client.post(
                "/api/chat",
                json={"message": "Test question"}
            )
            
            assert response.status_code == 500
            data = response.json()
            
            assert data["error"] == ErrorType.INTERNAL_ERROR
            assert "Internal server error" in data["message"]
        finally:
            client.app.dependency_overrides.clear()


class TestIngestEndpoint:
    """Test ingestion API endpoint."""
    
    async def test_ingest_success(self, client, sample_pdf_content):
        """Test successful PDF ingestion."""
        # Mock ingestion service
        mock_ingestion_service = AsyncMock()
        mock_response = IngestResponse(
            status=IngestionStatus.SUCCESS,
            message="Successfully processed 5 chunks",
            chunks_processed=5,
            namespace="test-namespace",
            file_name="test.pdf",
            processing_time_seconds=2.5
        )
        mock_ingestion_service.ingest_pdf.return_value = mock_response
        
        # Override the dependency
        from app.api.routes import get_ingestion_service
        
        def get_mock_ingestion_service():
            return mock_ingestion_service
        
        client.app.dependency_overrides[get_ingestion_service] = get_mock_ingestion_service
        
        try:
            # Make request
            response = await client.post(
                "/api/ingest",
                files={"file": ("test.pdf", sample_pdf_content, "application/pdf")},
                data={"namespace": "test-namespace", "overwrite": "false"}
            )
            
            assert response.status_code == 200
            data = response.json()
            
            assert data["status"] == "success"
            assert data["chunks_processed"] == 5
            assert data["namespace"] == "test-namespace"
            assert data["file_name"] == "test.pdf"
            assert data["processing_time_seconds"] == 2.5
            
            # Verify service was called correctly
            mock_ingestion_service.ingest_pdf.assert_called_once()
        finally:
            client.app.dependency_overrides.clear()
    
    async def test_ingest_no_file(self, client):
        """Test ingestion request without file."""
        response = await client.post("/api/ingest")
        
        assert response.status_code == 422  # FastAPI validation error
    
    async def test_ingest_non_pdf_file(self, client):
        """Test ingestion request with non-PDF file."""
        response = await client.post(
            "/api/ingest",
            files={"file": ("test.txt", b"test content", "text/plain")}
        )
        
        assert response.status_code == 400
        data = response.json()
        
        assert data["error"] == ErrorType.VALIDATION_ERROR
        assert "PDF" in data["message"]
    
    async def test_ingest_empty_file(self, client):
        """Test ingestion request with empty file."""
        response = await client.post(
            "/api/ingest",
            files={"file": ("test.pdf", b"", "application/pdf")}
        )
        
        assert response.status_code == 400
        data = response.json()
        
        assert data["error"] == ErrorType.VALIDATION_ERROR
        assert "Empty file" in data["message"]
    
    async def test_ingest_large_file(self, client):
        """Test ingestion request with file too large."""
        # Create a file larger than 50MB
        large_content = b"x" * (51 * 1024 * 1024)  # 51MB
        
        response = await client.post(
            "/api/ingest",
            files={"file": ("large.pdf", large_content, "application/pdf")}
        )
        
        assert response.status_code == 413
        data = response.json()
        
        assert data["error"] == ErrorType.VALIDATION_ERROR
        assert "too large" in data["message"]
    
    async def test_ingest_processing_error(self, client, sample_pdf_content):
        """Test ingestion request when processing fails."""
        # Mock ingestion service to raise error
        mock_ingestion_service = AsyncMock()
        mock_ingestion_service.ingest_pdf.side_effect = Exception("Processing failed")
        
        # Override the dependency
        from app.api.routes import get_ingestion_service
        
        def get_mock_ingestion_service():
            return mock_ingestion_service
        
        client.app.dependency_overrides[get_ingestion_service] = get_mock_ingestion_service
        
        try:
            response = await client.post(
                "/api/ingest",
                files={"file": ("test.pdf", sample_pdf_content, "application/pdf")}
            )
            
            assert response.status_code == 500
            data = response.json()
            
            assert data["error"] == ErrorType.INTERNAL_ERROR
            assert "File processing failed" in data["message"]
        finally:
            client.app.dependency_overrides.clear()
    
    async def test_ingest_with_overwrite(self, client, sample_pdf_content):
        """Test ingestion request with overwrite flag."""
        # Mock ingestion service
        mock_ingestion_service = AsyncMock()
        mock_response = IngestResponse(
            status=IngestionStatus.SUCCESS,
            message="Successfully processed 3 chunks",
            chunks_processed=3,
            namespace="prod-v1",
            file_name="test.pdf"
        )
        mock_ingestion_service.ingest_pdf.return_value = mock_response
        
        # Override the dependency
        from app.api.routes import get_ingestion_service
        
        def get_mock_ingestion_service():
            return mock_ingestion_service
        
        client.app.dependency_overrides[get_ingestion_service] = get_mock_ingestion_service
        
        try:
            response = await client.post(
                "/api/ingest",
                files={"file": ("test.pdf", sample_pdf_content, "application/pdf")},
                data={"overwrite": "true"}
            )
            
            assert response.status_code == 200
            
            # Verify overwrite parameter was passed
            call_args = mock_ingestion_service.ingest_pdf.call_args
            assert call_args.kwargs["overwrite"] is True
        finally:
            client.app.dependency_overrides.clear()


class TestHealthEndpoint:
    """Test health check API endpoint."""
    
    async def test_health_check_success(self, client):
        """Test successful health check."""
        # Mock RAG service health check
        mock_rag_service = AsyncMock()
        mock_health_status = {
            'rag_service': 'healthy',
            'embedding_service': 'healthy',
            'llm_service': 'healthy',
            'pinecone_service': 'healthy',
            'timestamp': '2024-01-15T10:30:00Z'
        }
        mock_rag_service.health_check.return_value = mock_health_status
        
        # Override the dependency
        from app.api.routes import get_rag_service
        
        def get_mock_rag_service():
            return mock_rag_service
        
        client.app.dependency_overrides[get_rag_service] = get_mock_rag_service
        
        try:
            response = await client.get("/api/health")
            
            assert response.status_code == 200
            data = response.json()
            
            assert data["overall_status"] == "healthy"
            assert data["rag_service"] == "healthy"
            assert data["embedding_service"] == "healthy"
            assert data["llm_service"] == "healthy"
            assert data["pinecone_service"] == "healthy"
            assert "app_name" in data
            assert "version" in data
        finally:
            client.app.dependency_overrides.clear()
    
    async def test_health_check_degraded(self, client):
        """Test health check with degraded services."""
        # Mock RAG service health check with degraded status
        mock_rag_service = AsyncMock()
        mock_health_status = {
            'rag_service': 'degraded: embedding_service',
            'embedding_service': 'unhealthy: API key invalid',
            'llm_service': 'healthy',
            'pinecone_service': 'healthy',
            'timestamp': '2024-01-15T10:30:00Z'
        }
        mock_rag_service.health_check.return_value = mock_health_status
        
        # Override the dependency
        from app.api.routes import get_rag_service
        
        def get_mock_rag_service():
            return mock_rag_service
        
        client.app.dependency_overrides[get_rag_service] = get_mock_rag_service
        
        try:
            response = await client.get("/api/health")
            
            assert response.status_code == 200
            data = response.json()
            
            assert data["overall_status"] == "degraded"
            assert "unhealthy" in data["embedding_service"]
        finally:
            client.app.dependency_overrides.clear()
    
    async def test_health_check_error(self, client):
        """Test health check when service fails."""
        # Mock RAG service to raise error
        mock_rag_service = AsyncMock()
        mock_rag_service.health_check.side_effect = Exception("Health check failed")
        
        # Override the dependency
        from app.api.routes import get_rag_service
        
        def get_mock_rag_service():
            return mock_rag_service
        
        client.app.dependency_overrides[get_rag_service] = get_mock_rag_service
        
        try:
            response = await client.get("/api/health")
            
            assert response.status_code == 200
            data = response.json()
            
            assert data["overall_status"] == "unhealthy"
            assert "error" in data
        finally:
            client.app.dependency_overrides.clear()


class TestStatsEndpoint:
    """Test system stats API endpoint."""
    
    async def test_stats_success(self, client):
        """Test successful stats retrieval."""
        # Mock RAG service
        mock_rag_service = AsyncMock()
        mock_rag_info = {
            'namespace': 'prod-v1',
            'vector_count': 150,
            'retrieval_k': 5,
            'similarity_threshold': 0.7
        }
        mock_rag_service.get_namespace_info.return_value = mock_rag_info
        
        # Mock ingestion service
        mock_ingestion_service = AsyncMock()
        mock_ingestion_stats = {
            'namespace': 'prod-v1',
            'vector_count': 150,
            'status': 'healthy'
        }
        mock_ingestion_service.get_ingestion_stats.return_value = mock_ingestion_stats
        mock_ingestion_service.list_available_namespaces.return_value = ['prod-v1', 'test-v1']
        
        # Override the dependencies
        from app.api.routes import get_rag_service, get_ingestion_service
        
        def get_mock_rag_service():
            return mock_rag_service
        
        def get_mock_ingestion_service():
            return mock_ingestion_service
        
        client.app.dependency_overrides[get_rag_service] = get_mock_rag_service
        client.app.dependency_overrides[get_ingestion_service] = get_mock_ingestion_service
        
        try:
            response = await client.get("/api/stats")
            
            assert response.status_code == 200
            data = response.json()
            
            assert data["vector_count"] == 150
            assert data["retrieval_k"] == 5
            assert data["similarity_threshold"] == 0.7
            assert data["available_namespaces"] == ['prod-v1', 'test-v1']
            assert data["ingestion_status"] == 'healthy'
        finally:
            client.app.dependency_overrides.clear()
    
    async def test_stats_with_namespace(self, client):
        """Test stats retrieval with specific namespace."""
        # Mock services
        mock_rag_service = AsyncMock()
        mock_rag_service.get_namespace_info.return_value = {'vector_count': 50}
        
        mock_ingestion_service = AsyncMock()
        mock_ingestion_service.get_ingestion_stats.return_value = {'status': 'healthy'}
        mock_ingestion_service.list_available_namespaces.return_value = ['test-v1']
        
        # Override the dependencies
        from app.api.routes import get_rag_service, get_ingestion_service
        
        def get_mock_rag_service():
            return mock_rag_service
        
        def get_mock_ingestion_service():
            return mock_ingestion_service
        
        client.app.dependency_overrides[get_rag_service] = get_mock_rag_service
        client.app.dependency_overrides[get_ingestion_service] = get_mock_ingestion_service
        
        try:
            response = await client.get("/api/stats?namespace=test-v1")
            
            assert response.status_code == 200
            data = response.json()
            
            assert data["current_namespace"] == "test-v1"
            
            # Verify services were called with correct namespace
            mock_rag_service.get_namespace_info.assert_called_with("test-v1")
            mock_ingestion_service.get_ingestion_stats.assert_called_with("test-v1")
        finally:
            client.app.dependency_overrides.clear()
    
    async def test_stats_error(self, client):
        """Test stats retrieval when service fails."""
        # Mock services to raise error
        mock_rag_service = AsyncMock()
        mock_rag_service.get_namespace_info.side_effect = Exception("Stats failed")
        
        # Override the dependency
        from app.api.routes import get_rag_service
        
        def get_mock_rag_service():
            return mock_rag_service
        
        client.app.dependency_overrides[get_rag_service] = get_mock_rag_service
        
        try:
            response = await client.get("/api/stats")
            
            assert response.status_code == 500
            data = response.json()
            
            assert data["error"] == ErrorType.INTERNAL_ERROR
            assert "Failed to retrieve system statistics" in data["message"]
        finally:
            client.app.dependency_overrides.clear()


class TestErrorHandling:
    """Test global error handling."""
    
    async def test_404_endpoint(self, client):
        """Test request to non-existent endpoint."""
        response = await client.get("/api/nonexistent")
        
        assert response.status_code == 404
    
    async def test_method_not_allowed(self, client):
        """Test wrong HTTP method."""
        response = await client.get("/api/chat")  # Should be POST
        
        assert response.status_code == 405
    
    async def test_invalid_json(self, client):
        """Test request with invalid JSON."""
        response = await client.post(
            "/api/chat",
            content="invalid json",
            headers={"Content-Type": "application/json"}
        )
        
        assert response.status_code == 422


@pytest.mark.asyncio
async def test_concurrent_requests(client):
    """Test handling of concurrent requests."""
    # Mock the services to avoid actual API calls
    mock_rag_service = AsyncMock()
    mock_response = ChatResponse(
        response="Concurrent response",
        sources=[],
        session_id="concurrent-test"
    )
    mock_rag_service.generate_response.return_value = mock_response
    
    # Override the dependency
    from app.api.routes import get_rag_service
    
    def get_mock_rag_service():
        return mock_rag_service
    
    client.app.dependency_overrides[get_rag_service] = get_mock_rag_service
    
    try:
        # Make multiple concurrent requests
        tasks = []
        for i in range(5):
            task = client.post(
                "/api/chat",
                json={"message": f"Concurrent question {i}"}
            )
            tasks.append(task)
        
        responses = await asyncio.gather(*tasks)
        
        # All requests should succeed
        for response in responses:
            assert response.status_code == 200
            data = response.json()
            assert data["response"] == "Concurrent response"
    finally:
        client.app.dependency_overrides.clear()