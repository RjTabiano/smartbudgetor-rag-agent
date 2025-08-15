"""Unit tests for PineconeService."""

import pytest
from unittest.mock import Mock, patch, AsyncMock


class TestPineconeService:
    """Test cases for PineconeService class."""
    
    @pytest.fixture
    def mock_settings(self):
        """Mock settings for testing."""
        mock_settings = Mock()
        mock_settings.pinecone_api_key = "test-api-key"
        mock_settings.pinecone_index_name = "test-index"
        mock_settings.rag_namespace = "prod-v1"
        return mock_settings
    
    @pytest.fixture
    def mock_pinecone_client(self):
        """Mock Pinecone client for testing."""
        with patch('app.services.pinecone_service.Pinecone') as mock_pinecone_class:
            mock_client = Mock()
            mock_index = Mock()
            mock_client.Index.return_value = mock_index
            mock_pinecone_class.return_value = mock_client
            yield mock_pinecone_class, mock_client, mock_index
    
    @pytest.fixture
    def pinecone_service(self, mock_settings):
        """Create PineconeService instance for testing."""
        with patch('app.services.pinecone_service.settings', mock_settings):
            from app.services.pinecone_service import PineconeService
            return PineconeService()
    
    def test_init(self, pinecone_service):
        """Test PineconeService initialization."""
        assert pinecone_service._client is None
        assert pinecone_service._index is None
        assert pinecone_service._current_index_name is None
    
    def test_initialize_pinecone_success(self, pinecone_service, mock_pinecone_client, mock_settings):
        """Test successful Pinecone initialization."""
        mock_pinecone_class, mock_client, _ = mock_pinecone_client
        
        with patch('app.services.pinecone_service.settings', mock_settings):
            pinecone_service._initialize_pinecone()
        
        assert pinecone_service._client is not None
        mock_pinecone_class.assert_called_once_with(api_key="test-api-key")
    
    def test_initialize_pinecone_failure(self, pinecone_service):
        """Test Pinecone initialization failure."""
        with patch('app.services.pinecone_service.Pinecone', side_effect=Exception("API key invalid")):
            with pytest.raises(RuntimeError, match="Pinecone client initialization failed"):
                pinecone_service._initialize_pinecone()
    
    def test_get_index_success(self, pinecone_service, mock_pinecone_client):
        """Test successful Pinecone index connection."""
        mock_pinecone_class, mock_client, mock_index = mock_pinecone_client
        
        index = pinecone_service._get_index("test-index")
        
        assert index == mock_index
        assert pinecone_service._index == mock_index
        assert pinecone_service._current_index_name == "test-index"
        mock_client.Index.assert_called_once_with("test-index")
    
    def test_get_index_uses_default(self, pinecone_service, mock_pinecone_client, mock_settings):
        """Test that _get_index uses default index name from settings."""
        mock_pinecone_class, mock_client, mock_index = mock_pinecone_client
        mock_settings.pinecone_index_name = 'default-index'
        
        with patch('app.services.pinecone_service.settings', mock_settings):
            index = pinecone_service._get_index()
            
            mock_client.Index.assert_called_once_with("default-index")
    
    def test_get_index_failure(self, pinecone_service, mock_pinecone_client):
        """Test Pinecone index connection failure."""
        mock_pinecone_class, mock_client, _ = mock_pinecone_client
        mock_client.Index.side_effect = Exception("Index not found")
        
        with pytest.raises(RuntimeError, match="Pinecone index connection failed"):
            pinecone_service._get_index("nonexistent-index")
    
    @pytest.mark.asyncio
    async def test_upsert_vectors_success(self, pinecone_service, mock_pinecone_client):
        """Test successful vector upsert operation."""
        _, _, mock_index = mock_pinecone_client
        mock_index.upsert.return_value = {'upserted_count': 2}
        
        vectors = [
            {'id': 'vec1', 'values': [0.1, 0.2, 0.3], 'metadata': {'text': 'test1'}},
            {'id': 'vec2', 'values': [0.4, 0.5, 0.6], 'metadata': {'text': 'test2'}}
        ]
        
        result = await pinecone_service.upsert_vectors(vectors, namespace="test-ns")
        
        assert result is True
        mock_index.upsert.assert_called_once_with(
            vectors=vectors,
            namespace="test-ns"
        )
    
    def test_close(self, pinecone_service, mock_pinecone_client):
        """Test service cleanup and connection closing."""
        # Initialize connections first
        pinecone_service._initialize_pinecone()
        pinecone_service._get_index()
        
        # Verify connections are established
        assert pinecone_service._client is not None
        assert pinecone_service._index is not None
        assert pinecone_service._current_index_name is not None
        
        # Close connections
        pinecone_service.close()
        
        # Verify cleanup
        assert pinecone_service._client is None
        assert pinecone_service._index is None
        assert pinecone_service._current_index_name is None