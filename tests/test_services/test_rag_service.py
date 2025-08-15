"""Unit tests for RAG service."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from datetime import datetime
from typing import List, Dict, Any

from app.services.rag_service import RAGService
from app.services.embedding_service import EmbeddingService
from app.services.llm_service import LLMService
from app.services.pinecone_service import PineconeService
from app.models.chat import ChatRequest, ChatResponse


class TestRAGService:
    """Test cases for RAG service functionality."""
    
    @pytest.fixture
    def mock_embedding_service(self):
        """Create mock embedding service."""
        service = AsyncMock(spec=EmbeddingService)
        service.create_query_embedding.return_value = [0.1, 0.2, 0.3] * 256  # 768-dim vector
        return service
    
    @pytest.fixture
    def mock_llm_service(self):
        """Create mock LLM service."""
        service = AsyncMock(spec=LLMService)
        service.generate_response.return_value = "This is a test response with [source: Test Doc, p.1]"
        service.generate_simple_response.return_value = "Test response"
        return service
    
    @pytest.fixture
    def mock_pinecone_service(self):
        """Create mock Pinecone service."""
        service = AsyncMock(spec=PineconeService)
        service.query_vectors.return_value = [
            {
                'id': 'test_chunk_1',
                'score': 0.85,
                'metadata': {
                    'text': 'This is test content about returns.',
                    'source': 'Return Policy',
                    'page': 1,
                    'chunk_index': 0
                }
            },
            {
                'id': 'test_chunk_2',
                'score': 0.75,
                'metadata': {
                    'text': 'Additional information about warranties.',
                    'source': 'Warranty Guide',
                    'page': 3,
                    'chunk_index': 1
                }
            }
        ]
        service.get_index_stats.return_value = {
            'vector_count': 100,
            'dimension': 768
        }
        return service
    
    @pytest.fixture
    def rag_service(self, mock_embedding_service, mock_llm_service, mock_pinecone_service):
        """Create RAG service with mocked dependencies."""
        return RAGService(
            embedding_service=mock_embedding_service,
            llm_service=mock_llm_service,
            pinecone_service=mock_pinecone_service
        )
    
    @pytest.mark.asyncio
    async def test_generate_response_success(self, rag_service, mock_embedding_service, mock_llm_service, mock_pinecone_service):
        """Test successful response generation."""
        # Arrange
        request = ChatRequest(message="What is your return policy?", session_id="test_session")
        
        # Act
        response = await rag_service.generate_response(request)
        
        # Assert
        assert isinstance(response, ChatResponse)
        assert response.response == "This is a test response with [source: Test Doc, p.1]"
        assert response.session_id == "test_session"
        assert len(response.sources) == 2
        assert "[source: Return Policy, p.1]" in response.sources
        assert "[source: Warranty Guide, p.3]" in response.sources
        assert isinstance(response.timestamp, datetime)
        
        # Verify service calls
        mock_embedding_service.create_query_embedding.assert_called_once_with("What is your return policy?")
        mock_pinecone_service.query_vectors.assert_called_once()
        mock_llm_service.generate_response.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_generate_response_with_auto_session_id(self, rag_service):
        """Test response generation with auto-generated session ID."""
        # Arrange
        request = ChatRequest(message="Test question")
        
        # Act
        response = await rag_service.generate_response(request)
        
        # Assert
        assert response.session_id is not None
        assert len(response.session_id) > 0
        assert response.session_id != "test_session"
    
    @pytest.mark.asyncio
    async def test_retrieve_context_success(self, rag_service, mock_embedding_service, mock_pinecone_service):
        """Test successful context retrieval."""
        # Act
        context_chunks = await rag_service.retrieve_context("test query", k=5)
        
        # Assert
        assert len(context_chunks) == 2
        
        chunk1 = context_chunks[0]
        assert chunk1['text'] == 'This is test content about returns.'
        assert chunk1['source'] == 'Return Policy'
        assert chunk1['page'] == 1
        assert chunk1['score'] == 0.85
        assert chunk1['id'] == 'test_chunk_1'
        
        chunk2 = context_chunks[1]
        assert chunk2['text'] == 'Additional information about warranties.'
        assert chunk2['source'] == 'Warranty Guide'
        assert chunk2['page'] == 3
        assert chunk2['score'] == 0.75
        
        # Verify service calls
        mock_embedding_service.create_query_embedding.assert_called_once_with("test query")
        mock_pinecone_service.query_vectors.assert_called_once_with(
            query_vector=[0.1, 0.2, 0.3] * 256,
            k=5,
            namespace="prod-v1",
            include_metadata=True,
            include_values=False
        )
    
    @pytest.mark.asyncio
    async def test_retrieve_context_with_similarity_threshold(self, rag_service, mock_pinecone_service):
        """Test context retrieval with similarity threshold filtering."""
        # Arrange - mock results with different scores
        mock_pinecone_service.query_vectors.return_value = [
            {
                'id': 'high_score',
                'score': 0.85,
                'metadata': {'text': 'High relevance', 'source': 'Doc1', 'page': 1}
            },
            {
                'id': 'low_score',
                'score': 0.5,  # Below default threshold of 0.7
                'metadata': {'text': 'Low relevance', 'source': 'Doc2', 'page': 2}
            }
        ]
        
        # Act
        context_chunks = await rag_service.retrieve_context("test query")
        
        # Assert - only high-scoring chunk should be returned
        assert len(context_chunks) == 1
        assert context_chunks[0]['id'] == 'high_score'
        assert context_chunks[0]['score'] == 0.85
    
    @pytest.mark.asyncio
    async def test_retrieve_context_empty_query(self, rag_service):
        """Test context retrieval with empty query."""
        with pytest.raises(ValueError, match="Query cannot be empty"):
            await rag_service.retrieve_context("")
    
    @pytest.mark.asyncio
    async def test_generate_answer_success(self, rag_service, mock_llm_service):
        """Test successful answer generation."""
        # Arrange
        context_chunks = [
            {
                'text': 'Test content',
                'source': 'Test Doc',
                'page': 1,
                'score': 0.8
            }
        ]
        
        # Act
        answer = await rag_service.generate_answer("test query", context_chunks)
        
        # Assert
        assert answer == "This is a test response with [source: Test Doc, p.1]"
        mock_llm_service.generate_response.assert_called_once_with(
            question="test query",
            context_chunks=context_chunks
        )
    
    @pytest.mark.asyncio
    async def test_generate_answer_no_context(self, rag_service):
        """Test answer generation with no context (fallback)."""
        # Act
        answer = await rag_service.generate_answer("test query", [])
        
        # Assert
        assert "I don't have that information available" in answer
    
    @pytest.mark.asyncio
    async def test_generate_answer_empty_query(self, rag_service):
        """Test answer generation with empty query."""
        with pytest.raises(ValueError, match="Query cannot be empty"):
            await rag_service.generate_answer("", [])
    
    def test_extract_sources(self, rag_service):
        """Test source citation extraction."""
        # Arrange
        context_chunks = [
            {'source': 'Doc1', 'page': 1},
            {'source': 'Doc2', 'page': 3},
            {'source': 'Doc1', 'page': 1},  # Duplicate
            {'source': 'Doc3', 'page': 'Unknown'}
        ]
        
        # Act
        sources = rag_service._extract_sources(context_chunks)
        
        # Assert
        assert len(sources) == 3  # Duplicates removed
        assert "[source: Doc1, p.1]" in sources
        assert "[source: Doc2, p.3]" in sources
        assert "[source: Doc3, p.Unknown]" in sources
    
    def test_extract_sources_empty(self, rag_service):
        """Test source extraction with empty context."""
        sources = rag_service._extract_sources([])
        assert sources == []
    
    @pytest.mark.asyncio
    async def test_health_check_all_healthy(self, rag_service, mock_embedding_service, mock_llm_service, mock_pinecone_service):
        """Test health check when all services are healthy."""
        # Act
        health = await rag_service.health_check()
        
        # Assert
        assert health['rag_service'] == 'healthy'
        assert health['embedding_service'] == 'healthy'
        assert health['llm_service'] == 'healthy'
        assert health['pinecone_service'] == 'healthy'
        assert 'timestamp' in health
        
        # Verify service calls
        mock_embedding_service.create_query_embedding.assert_called_once_with("test")
        mock_llm_service.generate_simple_response.assert_called_once_with("Say 'test'")
        mock_pinecone_service.get_index_stats.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_health_check_with_failures(self, rag_service, mock_embedding_service, mock_llm_service, mock_pinecone_service):
        """Test health check when some services fail."""
        # Arrange
        mock_embedding_service.create_query_embedding.side_effect = Exception("Embedding failed")
        mock_llm_service.generate_simple_response.return_value = "Test response"
        mock_pinecone_service.get_index_stats.return_value = {'vector_count': 100}
        
        # Act
        health = await rag_service.health_check()
        
        # Assert
        assert 'unhealthy: Embedding failed' in health['embedding_service']
        assert health['llm_service'] == 'healthy'
        assert health['pinecone_service'] == 'healthy'
        assert 'degraded' in health['rag_service']
    
    @pytest.mark.asyncio
    async def test_get_namespace_info(self, rag_service, mock_pinecone_service):
        """Test namespace information retrieval."""
        # Act
        info = await rag_service.get_namespace_info()
        
        # Assert
        assert info['namespace'] == 'prod-v1'
        assert info['vector_count'] == 100
        assert info['dimension'] == 768
        assert info['retrieval_k'] == 5
        assert info['similarity_threshold'] == 0.7
        
        mock_pinecone_service.get_index_stats.assert_called_once_with(namespace='prod-v1')
    
    @pytest.mark.asyncio
    async def test_get_namespace_info_custom_namespace(self, rag_service, mock_pinecone_service):
        """Test namespace information retrieval with custom namespace."""
        # Act
        info = await rag_service.get_namespace_info(namespace="test-v1")
        
        # Assert
        assert info['namespace'] == 'test-v1'
        mock_pinecone_service.get_index_stats.assert_called_once_with(namespace='test-v1')
    
    def test_update_config_valid_values(self, rag_service):
        """Test configuration updates with valid values."""
        # Act
        rag_service.update_config(
            retrieval_k=10,
            similarity_threshold=0.8,
            rag_namespace="test-v2"
        )
        
        # Assert
        assert rag_service.retrieval_k == 10
        assert rag_service.similarity_threshold == 0.8
        assert rag_service.rag_namespace == "test-v2"
    
    def test_update_config_invalid_retrieval_k(self, rag_service):
        """Test configuration update with invalid retrieval_k."""
        with pytest.raises(ValueError, match="retrieval_k must be between 1 and 20"):
            rag_service.update_config(retrieval_k=25)
        
        with pytest.raises(ValueError, match="retrieval_k must be between 1 and 20"):
            rag_service.update_config(retrieval_k=0)
    
    def test_update_config_invalid_similarity_threshold(self, rag_service):
        """Test configuration update with invalid similarity_threshold."""
        with pytest.raises(ValueError, match="similarity_threshold must be between 0.0 and 1.0"):
            rag_service.update_config(similarity_threshold=1.5)
        
        with pytest.raises(ValueError, match="similarity_threshold must be between 0.0 and 1.0"):
            rag_service.update_config(similarity_threshold=-0.1)
    
    @pytest.mark.asyncio
    async def test_generate_response_embedding_service_failure(self, rag_service, mock_embedding_service):
        """Test response generation when embedding service fails."""
        # Arrange
        mock_embedding_service.create_query_embedding.side_effect = Exception("Embedding failed")
        request = ChatRequest(message="test question")
        
        # Act & Assert
        with pytest.raises(RuntimeError, match="RAG pipeline failed"):
            await rag_service.generate_response(request)
    
    @pytest.mark.asyncio
    async def test_generate_response_pinecone_service_failure(self, rag_service, mock_pinecone_service):
        """Test response generation when Pinecone service fails."""
        # Arrange
        mock_pinecone_service.query_vectors.side_effect = Exception("Pinecone failed")
        request = ChatRequest(message="test question")
        
        # Act & Assert
        with pytest.raises(RuntimeError, match="RAG pipeline failed"):
            await rag_service.generate_response(request)
    
    @pytest.mark.asyncio
    async def test_generate_response_llm_service_failure(self, rag_service, mock_llm_service):
        """Test response generation when LLM service fails."""
        # Arrange
        mock_llm_service.generate_response.side_effect = Exception("LLM failed")
        request = ChatRequest(message="test question")
        
        # Act & Assert
        with pytest.raises(RuntimeError, match="RAG pipeline failed"):
            await rag_service.generate_response(request)
    
    @pytest.mark.asyncio
    async def test_retrieve_context_custom_parameters(self, rag_service, mock_embedding_service, mock_pinecone_service):
        """Test context retrieval with custom parameters."""
        # Act
        await rag_service.retrieve_context(
            query="test query",
            k=3,
            namespace="custom-ns",
            similarity_threshold=0.9
        )
        
        # Assert
        mock_pinecone_service.query_vectors.assert_called_once_with(
            query_vector=[0.1, 0.2, 0.3] * 256,
            k=3,
            namespace="custom-ns",
            include_metadata=True,
            include_values=False
        )
    
    @pytest.mark.asyncio
    async def test_fallback_response_generation(self, rag_service):
        """Test fallback response when no context is available."""
        # Act
        response = await rag_service._generate_fallback_response("test query")
        
        # Assert
        assert "I don't have that information available" in response
        assert "contact customer service" in response
    
    @pytest.mark.asyncio
    async def test_integration_with_real_services(self):
        """Test RAG service initialization with real service instances."""
        # This test verifies that the service can be initialized with real dependencies
        # without mocking, but doesn't make actual API calls
        
        # Act
        rag_service = RAGService()
        
        # Assert
        assert rag_service.embedding_service is not None
        assert rag_service.llm_service is not None
        assert rag_service.pinecone_service is not None
        assert rag_service.retrieval_k == 5  # Default from settings
        assert rag_service.similarity_threshold == 0.7
        assert rag_service.rag_namespace == "prod-v1"  # Default from settings


class TestRAGServiceEdgeCases:
    """Test edge cases and error conditions for RAG service."""
    
    @pytest.fixture
    def mock_embedding_service(self):
        """Create mock embedding service."""
        service = AsyncMock(spec=EmbeddingService)
        service.create_query_embedding.return_value = [0.1, 0.2, 0.3] * 256  # 768-dim vector
        return service
    
    @pytest.fixture
    def mock_llm_service(self):
        """Create mock LLM service."""
        service = AsyncMock(spec=LLMService)
        service.generate_response.return_value = "This is a test response with [source: Test Doc, p.1]"
        service.generate_simple_response.return_value = "Test response"
        return service
    
    @pytest.fixture
    def mock_pinecone_service(self):
        """Create mock Pinecone service."""
        service = AsyncMock(spec=PineconeService)
        service.query_vectors.return_value = [
            {
                'id': 'test_chunk_1',
                'score': 0.85,
                'metadata': {
                    'text': 'This is test content about returns.',
                    'source': 'Return Policy',
                    'page': 1,
                    'chunk_index': 0
                }
            }
        ]
        service.get_index_stats.return_value = {
            'vector_count': 100,
            'dimension': 768
        }
        return service
    
    @pytest.fixture
    def rag_service(self, mock_embedding_service, mock_llm_service, mock_pinecone_service):
        """Create RAG service with mocked dependencies."""
        return RAGService(
            embedding_service=mock_embedding_service,
            llm_service=mock_llm_service,
            pinecone_service=mock_pinecone_service
        )
    
    @pytest.fixture
    def rag_service_with_failing_services(self):
        """Create RAG service with services that always fail."""
        embedding_service = AsyncMock(spec=EmbeddingService)
        embedding_service.create_query_embedding.side_effect = Exception("Always fails")
        
        llm_service = AsyncMock(spec=LLMService)
        llm_service.generate_response.side_effect = Exception("Always fails")
        
        pinecone_service = AsyncMock(spec=PineconeService)
        pinecone_service.query_vectors.side_effect = Exception("Always fails")
        
        return RAGService(
            embedding_service=embedding_service,
            llm_service=llm_service,
            pinecone_service=pinecone_service
        )
    
    @pytest.mark.asyncio
    async def test_all_services_failing(self, rag_service_with_failing_services):
        """Test behavior when all services fail."""
        request = ChatRequest(message="test question")
        
        with pytest.raises(RuntimeError, match="RAG pipeline failed"):
            await rag_service_with_failing_services.generate_response(request)
    
    @pytest.mark.asyncio
    async def test_empty_pinecone_results(self, rag_service, mock_pinecone_service):
        """Test handling of empty Pinecone search results."""
        # Arrange
        mock_pinecone_service.query_vectors.return_value = []
        
        # Act
        context_chunks = await rag_service.retrieve_context("test query")
        
        # Assert
        assert context_chunks == []
    
    @pytest.mark.asyncio
    async def test_malformed_pinecone_results(self, rag_service, mock_pinecone_service):
        """Test handling of malformed Pinecone search results."""
        # Arrange
        mock_pinecone_service.query_vectors.return_value = [
            {
                'id': 'test_chunk',
                'score': 0.8,
                # Missing metadata
            }
        ]
        
        # Act
        context_chunks = await rag_service.retrieve_context("test query")
        
        # Assert
        assert len(context_chunks) == 1
        assert context_chunks[0]['text'] == ''  # Default for missing text
        assert context_chunks[0]['source'] == 'Unknown'  # Default for missing source
        assert context_chunks[0]['page'] == 'Unknown'  # Default for missing page
    
    def test_source_extraction_with_missing_metadata(self, rag_service):
        """Test source extraction when metadata is missing."""
        # Arrange
        context_chunks = [
            {},  # Empty chunk
            {'source': 'Doc1'},  # Missing page
            {'page': 5},  # Missing source
        ]
        
        # Act
        sources = rag_service._extract_sources(context_chunks)
        
        # Assert
        assert len(sources) == 3
        assert "[source: Unknown, p.Unknown]" in sources
        assert "[source: Doc1, p.Unknown]" in sources
        assert "[source: Unknown, p.5]" in sources