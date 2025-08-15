"""Tests for the LLM service."""

import pytest
from unittest.mock import Mock, patch, MagicMock
from google.api_core.exceptions import GoogleAPIError, ServiceUnavailable, ResourceExhausted

from app.services.llm_service import LLMService


class TestLLMService:
    """Test cases for LLMService."""
    
    @pytest.fixture
    def llm_service(self):
        """Create an LLM service instance for testing."""
        with patch('app.services.llm_service.genai.configure'), \
             patch('app.services.llm_service.genai.GenerativeModel'):
            return LLMService(api_key="test-key", model="test-model")
    
    @pytest.fixture
    def mock_context_chunks(self):
        """Mock context chunks for testing."""
        return [
            {
                'text': 'Product A costs $100 and has a 2-year warranty.',
                'source': 'product_catalog.pdf',
                'page': 1
            },
            {
                'text': 'Returns are accepted within 30 days of purchase.',
                'source': 'return_policy.pdf',
                'page': 2
            }
        ]
    
    @pytest.fixture
    def mock_generate_response(self):
        """Mock generate content response."""
        mock_response = Mock()
        mock_response.text = "Based on the provided information, Product A costs $100 and comes with a 2-year warranty. [source: product_catalog.pdf, p.1]"
        return mock_response
    
    def test_format_context_with_chunks(self, llm_service, mock_context_chunks):
        """Test context formatting with valid chunks."""
        result = llm_service._format_context(mock_context_chunks)
        
        assert "[Context 1]" in result
        assert "[Context 2]" in result
        assert "product_catalog.pdf" in result
        assert "return_policy.pdf" in result
        assert "Product A costs $100" in result
        assert "Returns are accepted" in result
    
    def test_format_context_empty_chunks(self, llm_service):
        """Test context formatting with empty chunks."""
        result = llm_service._format_context([])
        
        assert result == "No relevant context available."
    
    def test_format_context_missing_metadata(self, llm_service):
        """Test context formatting with missing metadata."""
        chunks = [
            {'text': 'Some content'},  # Missing source and page
            {'text': 'More content', 'source': 'test.pdf'}  # Missing page
        ]
        
        result = llm_service._format_context(chunks)
        
        assert "Unknown" in result
        assert "test.pdf" in result
    
    @pytest.mark.asyncio
    async def test_generate_response_success(self, llm_service, mock_context_chunks, mock_generate_response):
        """Test successful response generation."""
        llm_service.generative_model.generate_content = Mock(return_value=mock_generate_response)
        
        result = await llm_service.generate_response(
            "What is the price of Product A?",
            mock_context_chunks
        )
        
        assert "Product A costs $100" in result
        assert "[source: product_catalog.pdf, p.1]" in result
    
    @pytest.mark.asyncio
    async def test_generate_response_empty_question(self, llm_service, mock_context_chunks):
        """Test response generation with empty question."""
        with pytest.raises(ValueError, match="Question cannot be empty"):
            await llm_service.generate_response("", mock_context_chunks)
        
        with pytest.raises(ValueError, match="Question cannot be empty"):
            await llm_service.generate_response("   ", mock_context_chunks)
    
    @pytest.mark.asyncio
    async def test_generate_response_empty_response(self, llm_service, mock_context_chunks):
        """Test response generation when LLM returns empty response."""
        mock_response = Mock()
        mock_response.text = None
        llm_service.generative_model.generate_content = Mock(return_value=mock_response)
        
        result = await llm_service.generate_response(
            "What is the price of Product A?",
            mock_context_chunks
        )
        
        assert "I apologize, but I couldn't generate a response" in result
    
    @pytest.mark.asyncio
    async def test_generate_response_api_error(self, llm_service, mock_context_chunks):
        """Test response generation with API error."""
        llm_service.generative_model.generate_content = Mock(
            side_effect=GoogleAPIError("API Error")
        )
        
        with pytest.raises(GoogleAPIError):
            await llm_service.generate_response(
                "What is the price of Product A?",
                mock_context_chunks
            )
    
    @pytest.mark.asyncio
    async def test_generate_response_unexpected_error(self, llm_service, mock_context_chunks):
        """Test response generation with unexpected error."""
        llm_service.generative_model.generate_content = Mock(
            side_effect=Exception("Unexpected error")
        )
        
        with pytest.raises(GoogleAPIError, match="Failed to generate response"):
            await llm_service.generate_response(
                "What is the price of Product A?",
                mock_context_chunks
            )
    
    @pytest.mark.asyncio
    async def test_generate_response_custom_prompt(self, llm_service, mock_context_chunks, mock_generate_response):
        """Test response generation with custom prompt."""
        custom_prompt = "Custom prompt: {context}\nQ: {question}\nA:"
        llm_service.generative_model.generate_content = Mock(return_value=mock_generate_response)
        
        result = await llm_service.generate_response(
            "Test question",
            mock_context_chunks,
            custom_prompt=custom_prompt
        )
        
        assert result == mock_generate_response.text.strip()
        
        # Verify the custom prompt was used
        call_args = llm_service.generative_model.generate_content.call_args[0][0]
        assert "Custom prompt:" in call_args
    
    @pytest.mark.asyncio
    async def test_generate_simple_response_success(self, llm_service, mock_generate_response):
        """Test successful simple response generation."""
        llm_service.generative_model.generate_content = Mock(return_value=mock_generate_response)
        
        result = await llm_service.generate_simple_response("Simple prompt")
        
        assert result == mock_generate_response.text.strip()
    
    @pytest.mark.asyncio
    async def test_generate_simple_response_empty_prompt(self, llm_service):
        """Test simple response generation with empty prompt."""
        with pytest.raises(ValueError, match="Prompt cannot be empty"):
            await llm_service.generate_simple_response("")
        
        with pytest.raises(ValueError, match="Prompt cannot be empty"):
            await llm_service.generate_simple_response("   ")
    
    @pytest.mark.asyncio
    async def test_generate_simple_response_empty_response(self, llm_service):
        """Test simple response generation when LLM returns empty response."""
        mock_response = Mock()
        mock_response.text = None
        llm_service.generative_model.generate_content = Mock(return_value=mock_response)
        
        result = await llm_service.generate_simple_response("Simple prompt")
        
        assert "I apologize, but I couldn't generate a response" in result
    
    @pytest.mark.asyncio
    async def test_generate_simple_response_api_error(self, llm_service):
        """Test simple response generation with API error."""
        llm_service.generative_model.generate_content = Mock(
            side_effect=GoogleAPIError("API Error")
        )
        
        with pytest.raises(GoogleAPIError):
            await llm_service.generate_simple_response("Simple prompt")
    
    def test_get_system_prompt_template(self, llm_service):
        """Test getting the system prompt template."""
        template = llm_service.get_system_prompt_template()
        
        assert "ShopBot" in template
        assert "{context}" in template
        assert "{question}" in template
        assert "cite your sources" in template.lower()
    
    def test_update_generation_config(self, llm_service):
        """Test updating generation configuration."""
        with patch('app.services.llm_service.genai.GenerativeModel') as mock_model_class:
            llm_service.update_generation_config(
                max_tokens=500,
                temperature=0.5,
                top_p=0.9,
                top_k=50
            )
            
            # Verify the model was recreated with new config
            mock_model_class.assert_called()
            call_args = mock_model_class.call_args
            
            assert call_args[1]['model_name'] == llm_service.model
            config = call_args[1]['generation_config']
            assert config.max_output_tokens == 500
            assert config.temperature == 0.5
            assert config.top_p == 0.9
            assert config.top_k == 50
    
    def test_update_generation_config_partial(self, llm_service):
        """Test updating generation configuration with partial parameters."""
        with patch('app.services.llm_service.genai.GenerativeModel') as mock_model_class:
            llm_service.update_generation_config(temperature=0.8)
            
            # Verify the model was recreated
            mock_model_class.assert_called()
            call_args = mock_model_class.call_args
            config = call_args[1]['generation_config']
            assert config.temperature == 0.8
    
    def test_update_generation_config_no_params(self, llm_service):
        """Test updating generation configuration with no parameters."""
        with patch('app.services.llm_service.genai.GenerativeModel') as mock_model_class:
            original_model = llm_service.generative_model
            
            llm_service.update_generation_config()
            
            # Verify the model was not recreated
            mock_model_class.assert_not_called()
            assert llm_service.generative_model == original_model
    
    def test_initialization_with_defaults(self):
        """Test service initialization with default settings."""
        with patch('app.services.llm_service.genai.configure'), \
             patch('app.services.llm_service.genai.GenerativeModel'), \
             patch('app.services.llm_service.settings') as mock_settings:
            mock_settings.google_api_key = "default-key"
            mock_settings.llm_model = "default-model"
            mock_settings.max_tokens = 1000
            mock_settings.temperature = 0.1
            
            service = LLMService()
            
            assert service.api_key == "default-key"
            assert service.model == "default-model"
            assert service.max_tokens == 1000
            assert service.temperature == 0.1
    
    def test_initialization_with_custom_values(self):
        """Test service initialization with custom values."""
        with patch('app.services.llm_service.genai.configure'), \
             patch('app.services.llm_service.genai.GenerativeModel'), \
             patch('app.services.llm_service.settings') as mock_settings:
            mock_settings.max_tokens = 1000
            mock_settings.temperature = 0.1
            
            service = LLMService(api_key="custom-key", model="custom-model")
            
            assert service.api_key == "custom-key"
            assert service.model == "custom-model"
    
    @pytest.mark.asyncio
    async def test_retry_mechanism_on_service_unavailable(self, llm_service, mock_context_chunks, mock_generate_response):
        """Test retry mechanism when service is unavailable."""
        call_count = 0
        
        def side_effect(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise ServiceUnavailable("Service unavailable")
            return mock_generate_response
        
        llm_service.generative_model.generate_content = Mock(side_effect=side_effect)
        
        result = await llm_service.generate_response(
            "Test question",
            mock_context_chunks
        )
        
        assert result == mock_generate_response.text.strip()
        assert call_count == 3
    
    @pytest.mark.asyncio
    async def test_retry_mechanism_on_resource_exhausted(self, llm_service, mock_context_chunks, mock_generate_response):
        """Test retry mechanism when resources are exhausted."""
        call_count = 0
        
        def side_effect(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 2:
                raise ResourceExhausted("Rate limit exceeded")
            return mock_generate_response
        
        llm_service.generative_model.generate_content = Mock(side_effect=side_effect)
        
        result = await llm_service.generate_response(
            "Test question",
            mock_context_chunks
        )
        
        assert result == mock_generate_response.text.strip()
        assert call_count == 2