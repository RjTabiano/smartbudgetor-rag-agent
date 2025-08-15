"""Tests for the embedding service."""

import pytest
from unittest.mock import Mock, patch, AsyncMock
from google.api_core.exceptions import GoogleAPIError, ServiceUnavailable, ResourceExhausted

from app.services.embedding_service import EmbeddingService


class TestEmbeddingService:
    """Test cases for EmbeddingService."""
    
    @pytest.fixture
    def embedding_service(self):
        """Create an embedding service instance for testing."""
        with patch('app.services.embedding_service.genai.configure'):
            return EmbeddingService(api_key="test-key", model="test-model")
    
    @pytest.fixture
    def mock_embed_response(self):
        """Mock embedding response."""
        return {'embedding': [0.1, 0.2, 0.3, 0.4, 0.5]}
    
    @pytest.mark.asyncio
    async def test_create_embedding_success(self, embedding_service, mock_embed_response):
        """Test successful embedding creation."""
        with patch('app.services.embedding_service.genai.embed_content', return_value=mock_embed_response):
            result = await embedding_service.create_embedding("test text")
            
            assert result == [0.1, 0.2, 0.3, 0.4, 0.5]
    
    @pytest.mark.asyncio
    async def test_create_embedding_empty_text(self, embedding_service):
        """Test embedding creation with empty text."""
        with pytest.raises(ValueError, match="Text cannot be empty"):
            await embedding_service.create_embedding("")
        
        with pytest.raises(ValueError, match="Text cannot be empty"):
            await embedding_service.create_embedding("   ")
    
    @pytest.mark.asyncio
    async def test_create_embedding_text_too_long(self, embedding_service):
        """Test embedding creation with text that's too long."""
        long_text = "a" * 25000  # Exceeds the 20000 character limit
        
        with pytest.raises(ValueError, match="Text too long for embedding model"):
            await embedding_service.create_embedding(long_text)
    
    @pytest.mark.asyncio
    async def test_create_embedding_api_error(self, embedding_service):
        """Test embedding creation with API error."""
        with patch('app.services.embedding_service.genai.embed_content', 
                  side_effect=GoogleAPIError("API Error")):
            with pytest.raises(GoogleAPIError):
                await embedding_service.create_embedding("test text")
    
    @pytest.mark.asyncio
    async def test_create_embedding_unexpected_error(self, embedding_service):
        """Test embedding creation with unexpected error."""
        with patch('app.services.embedding_service.genai.embed_content', 
                  side_effect=Exception("Unexpected error")):
            with pytest.raises(GoogleAPIError, match="Failed to create embedding"):
                await embedding_service.create_embedding("test text")
    
    @pytest.mark.asyncio
    async def test_create_embeddings_batch_success(self, embedding_service, mock_embed_response):
        """Test successful batch embedding creation."""
        texts = ["text1", "text2", "text3"]
        
        with patch('app.services.embedding_service.genai.embed_content', return_value=mock_embed_response):
            results = await embedding_service.create_embeddings_batch(texts, batch_size=2)
            
            assert len(results) == 3
            assert all(result == [0.1, 0.2, 0.3, 0.4, 0.5] for result in results)
    
    @pytest.mark.asyncio
    async def test_create_embeddings_batch_empty_list(self, embedding_service):
        """Test batch embedding creation with empty list."""
        with pytest.raises(ValueError, match="Texts list cannot be empty"):
            await embedding_service.create_embeddings_batch([])
    
    @pytest.mark.asyncio
    async def test_create_embeddings_batch_partial_failure(self, embedding_service, mock_embed_response):
        """Test batch embedding creation with partial failure."""
        texts = ["text1", "text2", "text3"]
        
        def side_effect(model, content, task_type):
            if content == "text2":
                raise GoogleAPIError("API Error")
            return mock_embed_response
        
        with patch('app.services.embedding_service.genai.embed_content', side_effect=side_effect):
            with pytest.raises(GoogleAPIError):
                await embedding_service.create_embeddings_batch(texts)
    
    @pytest.mark.asyncio
    async def test_create_query_embedding_success(self, embedding_service, mock_embed_response):
        """Test successful query embedding creation."""
        with patch('app.services.embedding_service.genai.embed_content', return_value=mock_embed_response):
            result = await embedding_service.create_query_embedding("test query")
            
            assert result == [0.1, 0.2, 0.3, 0.4, 0.5]
    
    @pytest.mark.asyncio
    async def test_create_query_embedding_empty_query(self, embedding_service):
        """Test query embedding creation with empty query."""
        with pytest.raises(ValueError, match="Query cannot be empty"):
            await embedding_service.create_query_embedding("")
        
        with pytest.raises(ValueError, match="Query cannot be empty"):
            await embedding_service.create_query_embedding("   ")
    
    @pytest.mark.asyncio
    async def test_create_query_embedding_api_error(self, embedding_service):
        """Test query embedding creation with API error."""
        with patch('app.services.embedding_service.genai.embed_content', 
                  side_effect=GoogleAPIError("API Error")):
            with pytest.raises(GoogleAPIError):
                await embedding_service.create_query_embedding("test query")
    
    @pytest.mark.asyncio
    async def test_create_query_embedding_unexpected_error(self, embedding_service):
        """Test query embedding creation with unexpected error."""
        with patch('app.services.embedding_service.genai.embed_content', 
                  side_effect=Exception("Unexpected error")):
            with pytest.raises(GoogleAPIError, match="Failed to create query embedding"):
                await embedding_service.create_query_embedding("test query")
    
    def test_initialization_with_defaults(self):
        """Test service initialization with default settings."""
        with patch('app.services.embedding_service.genai.configure'), \
             patch('app.services.embedding_service.settings') as mock_settings:
            mock_settings.google_api_key = "default-key"
            mock_settings.embedding_model = "default-model"
            
            service = EmbeddingService()
            
            assert service.api_key == "default-key"
            assert service.model == "default-model"
    
    def test_initialization_with_custom_values(self):
        """Test service initialization with custom values."""
        with patch('app.services.embedding_service.genai.configure'):
            service = EmbeddingService(api_key="custom-key", model="custom-model")
            
            assert service.api_key == "custom-key"
            assert service.model == "custom-model"
    
    @pytest.mark.asyncio
    async def test_retry_mechanism_on_service_unavailable(self, embedding_service, mock_embed_response):
        """Test retry mechanism when service is unavailable."""
        call_count = 0
        
        def side_effect(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise ServiceUnavailable("Service unavailable")
            return mock_embed_response
        
        with patch('app.services.embedding_service.genai.embed_content', side_effect=side_effect):
            result = await embedding_service.create_embedding("test text")
            
            assert result == [0.1, 0.2, 0.3, 0.4, 0.5]
            assert call_count == 3
    
    @pytest.mark.asyncio
    async def test_retry_mechanism_on_resource_exhausted(self, embedding_service, mock_embed_response):
        """Test retry mechanism when resources are exhausted."""
        call_count = 0
        
        def side_effect(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 2:
                raise ResourceExhausted("Rate limit exceeded")
            return mock_embed_response
        
        with patch('app.services.embedding_service.genai.embed_content', side_effect=side_effect):
            result = await embedding_service.create_embedding("test text")
            
            assert result == [0.1, 0.2, 0.3, 0.4, 0.5]
            assert call_count == 2