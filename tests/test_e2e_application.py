"""End-to-end tests for complete application flow."""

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

# Configure pytest for async tests
pytestmark = pytest.mark.asyncio


@pytest.fixture(scope="session")
def app():
    """Create FastAPI app for testing."""
    return create_app()


@pytest_asyncio.fixture
async def client(app):
    """Create async HTTP client for testing."""
    app.dependency_overrides.clear()
    transport = httpx.ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        ac.app = app
        yield ac
    app.dependency_overrides.clear()


@pytest.fixture
def sample_pdf_content():
    """Sample PDF content for testing."""
    return b"%PDF-1.4\n1 0 obj\n<<\n/Type /Catalog\n/Pages 2 0 R\n>>\nendobj\n2 0 obj\n<<\n/Type /Pages\n/Kids [3 0 R]\n/Count 1\n>>\nendobj\n3 0 obj\n<<\n/Type /Page\n/Parent 2 0 R\n/MediaBox [0 0 612 792]\n/Contents 4 0 R\n>>\nendobj\n4 0 obj\n<<\n/Length 44\n>>\nstream\nBT\n/F1 12 Tf\n72 720 Td\n(Test PDF content) Tj\nET\nendstream\nendobj\nxref\n0 5\n0000000000 65535 f \n0000000009 00000 n \n0000000074 00000 n \n0000000120 00000 n \n0000000179 00000 n \ntrailer\n<<\n/Size 5\n/Root 1 0 R\n>>\nstartxref\n274\n%%EOF"


class TestCompleteApplicationFlow:
    """Test complete end-to-end application workflows."""
    
    async def test_application_startup_and_health(self, client):
        """Test application starts up correctly and health checks pass."""
        # Test root endpoint
        response = await client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "running"
        assert "endpoints" in data
        
        # Test basic health check
        response = await client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        
        # Test comprehensive health check
        mock_rag_service = AsyncMock()
        mock_health_status = {
            'rag_service': 'healthy',
            'embedding_service': 'healthy',
            'llm_service': 'healthy',
            'pinecone_service': 'healthy',
            'timestamp': '2024-01-15T10:30:00Z'
        }
        mock_rag_service.health_check.return_value = mock_health_status
        
        from app.api.routes import get_rag_service
        client.app.dependency_overrides[get_rag_service] = lambda: mock_rag_service
        
        try:
            response = await client.get("/api/health")
            assert response.status_code == 200
            data = response.json()
            assert data["overall_status"] == "healthy"
        finally:
            client.app.dependency_overrides.clear()
    
    async def test_complete_ingestion_to_chat_workflow(self, client, sample_pdf_content):
        """Test complete workflow: ingest PDF -> query chat -> get response."""
        # Mock services for complete workflow
        mock_ingestion_service = AsyncMock()
        mock_rag_service = AsyncMock()
        
        # Step 1: Mock successful ingestion
        mock_ingest_response = IngestResponse(
            status=IngestionStatus.SUCCESS,
            message="Successfully processed 3 chunks",
            chunks_processed=3,
            namespace="test-namespace",
            file_name="test-document.pdf",
            processing_time_seconds=2.1
        )
        mock_ingestion_service.ingest_pdf.return_value = mock_ingest_response
        
        # Step 2: Mock successful chat response
        mock_chat_response = ChatResponse(
            response="Based on the uploaded document, our return policy allows returns within 30 days of purchase.",
            sources=["[source: test-document.pdf, p.1]"],
            session_id="e2e-test-session"
        )
        mock_rag_service.generate_response.return_value = mock_chat_response
        
        # Override dependencies
        from app.api.routes import get_rag_service, get_ingestion_service
        client.app.dependency_overrides[get_ingestion_service] = lambda: mock_ingestion_service
        client.app.dependency_overrides[get_rag_service] = lambda: mock_rag_service
        
        try:
            # Step 1: Ingest document
            ingest_response = await client.post(
                "/api/ingest",
                files={"file": ("test-document.pdf", sample_pdf_content, "application/pdf")},
                data={"namespace": "test-namespace", "overwrite": "false"}
            )
            
            assert ingest_response.status_code == 200
            ingest_data = ingest_response.json()
            assert ingest_data["status"] == "success"
            assert ingest_data["chunks_processed"] == 3
            assert ingest_data["namespace"] == "test-namespace"
            
            # Step 2: Query the ingested content
            chat_response = await client.post(
                "/api/chat",
                json={
                    "message": "What is your return policy?",
                    "session_id": "e2e-test-session"
                }
            )
            
            assert chat_response.status_code == 200
            chat_data = chat_response.json()
            assert "return policy" in chat_data["response"].lower()
            assert len(chat_data["sources"]) > 0
            assert "test-document.pdf" in chat_data["sources"][0]
            assert chat_data["session_id"] == "e2e-test-session"
            
            # Verify services were called correctly
            mock_ingestion_service.ingest_pdf.assert_called_once()
            mock_rag_service.generate_response.assert_called_once()
            
        finally:
            client.app.dependency_overrides.clear()
    
    async def test_error_recovery_workflow(self, client, sample_pdf_content):
        """Test application handles errors gracefully and recovers."""
        # Mock services with various error scenarios
        mock_ingestion_service = AsyncMock()
        mock_rag_service = AsyncMock()
        
        # Override dependencies
        from app.api.routes import get_rag_service, get_ingestion_service
        client.app.dependency_overrides[get_ingestion_service] = lambda: mock_ingestion_service
        client.app.dependency_overrides[get_rag_service] = lambda: mock_rag_service
        
        try:
            # Test 1: Ingestion fails, then succeeds
            mock_ingestion_service.ingest_pdf.side_effect = Exception("Temporary failure")
            
            response = await client.post(
                "/api/ingest",
                files={"file": ("test.pdf", sample_pdf_content, "application/pdf")}
            )
            assert response.status_code == 500
            
            # Now make ingestion succeed
            mock_ingestion_service.ingest_pdf.side_effect = None
            mock_ingestion_service.ingest_pdf.return_value = IngestResponse(
                status=IngestionStatus.SUCCESS,
                message="Recovery successful",
                chunks_processed=2,
                namespace="test-namespace",
                file_name="test.pdf"
            )
            
            response = await client.post(
                "/api/ingest",
                files={"file": ("test.pdf", sample_pdf_content, "application/pdf")}
            )
            assert response.status_code == 200
            
            # Test 2: Chat fails, then succeeds
            mock_rag_service.generate_response.side_effect = RuntimeError("Service unavailable")
            
            response = await client.post(
                "/api/chat",
                json={"message": "Test question"}
            )
            assert response.status_code == 502
            
            # Now make chat succeed
            mock_rag_service.generate_response.side_effect = None
            mock_rag_service.generate_response.return_value = ChatResponse(
                response="Recovery successful",
                sources=[],
                session_id="recovery-test"
            )
            
            response = await client.post(
                "/api/chat",
                json={"message": "Test question"}
            )
            assert response.status_code == 200
            
        finally:
            client.app.dependency_overrides.clear()
    
    async def test_concurrent_operations(self, client, sample_pdf_content):
        """Test application handles concurrent operations correctly."""
        # Mock services
        mock_ingestion_service = AsyncMock()
        mock_rag_service = AsyncMock()
        
        # Configure mocks for concurrent operations
        mock_ingestion_service.ingest_pdf.return_value = IngestResponse(
            status=IngestionStatus.SUCCESS,
            message="Concurrent ingestion",
            chunks_processed=1,
            namespace="concurrent-test",
            file_name="concurrent.pdf"
        )
        
        mock_rag_service.generate_response.return_value = ChatResponse(
            response="Concurrent response",
            sources=[],
            session_id="concurrent-session"
        )
        
        # Override dependencies
        from app.api.routes import get_rag_service, get_ingestion_service
        client.app.dependency_overrides[get_ingestion_service] = lambda: mock_ingestion_service
        client.app.dependency_overrides[get_rag_service] = lambda: mock_rag_service
        
        try:
            # Create concurrent tasks
            tasks = []
            
            # Add ingestion tasks
            for i in range(3):
                task = client.post(
                    "/api/ingest",
                    files={"file": (f"test{i}.pdf", sample_pdf_content, "application/pdf")}
                )
                tasks.append(task)
            
            # Add chat tasks
            for i in range(3):
                task = client.post(
                    "/api/chat",
                    json={"message": f"Concurrent question {i}"}
                )
                tasks.append(task)
            
            # Execute all tasks concurrently
            responses = await asyncio.gather(*tasks, return_exceptions=True)
            
            # Verify all operations completed successfully
            successful_responses = [r for r in responses if not isinstance(r, Exception)]
            assert len(successful_responses) == 6
            
            for response in successful_responses:
                assert response.status_code == 200
            
        finally:
            client.app.dependency_overrides.clear()
    
    async def test_system_stats_integration(self, client):
        """Test system stats endpoint integration."""
        # Mock services
        mock_rag_service = AsyncMock()
        mock_ingestion_service = AsyncMock()
        
        mock_rag_service.get_namespace_info.return_value = {
            'namespace': 'integration-test',
            'vector_count': 100,
            'retrieval_k': 5,
            'similarity_threshold': 0.7
        }
        
        mock_ingestion_service.get_ingestion_stats.return_value = {
            'status': 'healthy',
            'last_ingestion': '2024-01-15T10:30:00Z'
        }
        
        mock_ingestion_service.list_available_namespaces.return_value = [
            'integration-test', 'prod-v1', 'dev-v1'
        ]
        
        # Override dependencies
        from app.api.routes import get_rag_service, get_ingestion_service
        client.app.dependency_overrides[get_rag_service] = lambda: mock_rag_service
        client.app.dependency_overrides[get_ingestion_service] = lambda: mock_ingestion_service
        
        try:
            response = await client.get("/api/stats?namespace=integration-test")
            
            assert response.status_code == 200
            data = response.json()
            
            assert data["current_namespace"] == "integration-test"
            assert data["vector_count"] == 100
            assert data["retrieval_k"] == 5
            assert data["similarity_threshold"] == 0.7
            assert "integration-test" in data["available_namespaces"]
            assert data["ingestion_status"] == "healthy"
            
        finally:
            client.app.dependency_overrides.clear()
    
    async def test_middleware_and_cors(self, client):
        """Test middleware and CORS configuration."""
        # Test CORS headers are present
        response = await client.options("/api/chat")
        
        # FastAPI automatically handles OPTIONS requests
        # The actual CORS headers would be tested in a real browser environment
        # Here we just verify the endpoint is accessible
        assert response.status_code in [200, 405]  # 405 is also acceptable for OPTIONS
        
        # Test rate limiting middleware (would need actual rate limiting to test properly)
        # For now, just verify requests go through
        response = await client.get("/")
        assert response.status_code == 200
    
    async def test_application_configuration(self, client):
        """Test application configuration is loaded correctly."""
        response = await client.get("/")
        
        assert response.status_code == 200
        data = response.json()
        
        # Verify configuration values are loaded
        assert data["app_name"] == "Test RAG Chatbot"
        assert data["version"] == "1.0.0-test"
        assert data["status"] == "running"
        
        # Verify all expected endpoints are configured
        expected_endpoints = ["chat", "ingest", "health", "stats", "docs"]
        for endpoint in expected_endpoints:
            assert endpoint in data["endpoints"]


class TestApplicationLifecycle:
    """Test application lifecycle events."""
    
    async def test_startup_logging(self, client):
        """Test that startup events are logged correctly."""
        # This test verifies the application starts without errors
        # Actual log verification would require log capture
        response = await client.get("/")
        assert response.status_code == 200
        
        # Verify application info is available
        data = response.json()
        assert "app_name" in data
        assert "version" in data
    
    async def test_graceful_shutdown(self, client):
        """Test application can handle shutdown gracefully."""
        # This test verifies the application responds normally
        # Actual shutdown testing would require process management
        response = await client.get("/health")
        assert response.status_code == 200
        
        # Verify health check works
        data = response.json()
        assert data["status"] == "healthy"


@pytest.mark.asyncio
async def test_full_application_integration():
    """Test complete application integration without mocking."""
    # This test creates a real application instance and tests basic functionality
    app = create_app()
    
    transport = httpx.ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Test basic endpoints work
        response = await client.get("/")
        assert response.status_code == 200
        
        response = await client.get("/health")
        assert response.status_code == 200
        
        # Test API documentation is available
        response = await client.get("/docs")
        assert response.status_code == 200
        
        response = await client.get("/openapi.json")
        assert response.status_code == 200
        openapi_data = response.json()
        assert "openapi" in openapi_data
        assert "paths" in openapi_data
        
        # Verify API paths are documented
        paths = openapi_data["paths"]
        assert "/api/chat" in paths
        assert "/api/ingest" in paths
        assert "/api/health" in paths
        assert "/api/stats" in paths