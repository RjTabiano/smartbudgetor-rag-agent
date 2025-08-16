"""LLM service for response generation using Google Gemini."""

import asyncio
import logging
from typing import List, Optional, Dict, Any
import google.generativeai as genai
from google.api_core import retry
from google.api_core.exceptions import (
    GoogleAPIError,
    RetryError,
    ServiceUnavailable,
    DeadlineExceeded,
    ResourceExhausted
)

from app.core.config import settings
from app.core.exceptions import (
    LLMException,
    ValidationException,
    TimeoutException,
    AuthenticationException
)
from app.core.timeout_retry import with_llm_timeout, with_retry, RetryConfig

logger = logging.getLogger(__name__)


class LLMService:
    """Service for generating responses using Google Gemini LLM models."""
    
    # System prompt template with source citation formatting
    SYSTEM_PROMPT_TEMPLATE = """You are ShopBot, an AI assistant for an SmartBudgetor website.

Instructions:
- Use ONLY the provided Context to answer customer questions
- If the answer is not in the context, say "I don't have that information available"
- Be concise, friendly, and helpful
- Always cite your sources in the format [source: title, p.page]
- Never invent or hallucinate product details not present in the source material
- Focus on helping customers with product information, policies, and FAQs
- Maintain a professional yet approachable tone

Context:
{context}

Question: {question}

Answer:"""
    
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        """Initialize the LLM service.
        
        Args:
            api_key: Google API key. If None, uses settings.google_api_key
            model: LLM model name. If None, uses settings.llm_model
        """
        self.api_key = api_key or settings.google_api_key
        self.model = model or settings.llm_model
        self.max_tokens = settings.max_tokens
        self.temperature = settings.temperature
        
        # Configure the Google AI client
        genai.configure(api_key=self.api_key)
        
        # Initialize the model
        self.generative_model = genai.GenerativeModel(
            model_name=self.model,
            generation_config=genai.types.GenerationConfig(
                max_output_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=0.8,
                top_k=40
            )
        )
        
        logger.info(f"Initialized LLMService with model: {self.model}")
    
    def _format_context(self, context_chunks: List[Dict[str, Any]]) -> str:
        """Format context chunks for the prompt.
        
        Args:
            context_chunks: List of context chunks with metadata
            
        Returns:
            Formatted context string
        """
        if not context_chunks:
            return "No relevant context available."
        
        formatted_chunks = []
        for i, chunk in enumerate(context_chunks, 1):
            text = chunk.get('text', '')
            source = chunk.get('source', 'Unknown')
            page = chunk.get('page', 'Unknown')
            
            formatted_chunk = f"[Context {i}]\nSource: {source}, Page: {page}\nContent: {text}\n"
            formatted_chunks.append(formatted_chunk)
        
        return "\n".join(formatted_chunks)
    
    @with_llm_timeout
    async def generate_response(
        self,
        question: str,
        context_chunks: List[Dict[str, Any]],
        custom_prompt: Optional[str] = None
    ) -> str:
        """Generate a response to a question using provided context.
        
        Args:
            question: User's question
            context_chunks: List of relevant context chunks with metadata
            custom_prompt: Optional custom prompt template
            
        Returns:
            Generated response string
            
        Raises:
            ValidationException: If question is empty
            LLMException: If the API call fails
            TimeoutException: If the operation times out
        """
        if not question or not question.strip():
            raise ValidationException("Question cannot be empty", field="question")
        
        try:
            # Format the context
            formatted_context = self._format_context(context_chunks)
            
            # Use custom prompt or default template
            prompt_template = custom_prompt or self.SYSTEM_PROMPT_TEMPLATE
            
            # Create the full prompt
            full_prompt = prompt_template.format(
                context=formatted_context,
                question=question.strip()
            )
            
            logger.debug(f"Generating response for question: {question[:100]}...")
            logger.debug(f"Using {len(context_chunks)} context chunks")
            
            # Generate response using async execution with retry
            async def _generate_response():
                loop = asyncio.get_event_loop()
                response = await loop.run_in_executor(
                    None,
                    lambda: self.generative_model.generate_content(full_prompt)
                )
                
                if not response.text:
                    raise LLMException("Empty response from LLM")
                
                return response.text.strip()
            
            # Execute with retry logic
            generated_text = await with_retry(
                _generate_response,
                retry_config=RetryConfig(
                    max_retries=settings.max_retries,
                    base_delay=settings.retry_delay,
                    backoff_factor=settings.retry_backoff_factor
                ),
                retryable_exceptions=[
                    ServiceUnavailable,
                    DeadlineExceeded,
                    ResourceExhausted,
                    ConnectionError,
                    TimeoutError
                ],
                operation_name="generate_response"
            )
            
            logger.debug(f"Successfully generated response of length: {len(generated_text)}")
            return generated_text
            
        except (ValidationException, TimeoutException):
            raise
        except Exception as e:
            if "authentication" in str(e).lower() or "api key" in str(e).lower():
                raise AuthenticationException(
                    "Invalid API key for LLM service",
                    service="gemini_llm"
                )
            
            logger.error(f"Response generation failed: {str(e)}")
            raise LLMException(
                f"Failed to generate response: {str(e)}",
                details={
                    "question_length": len(question),
                    "context_chunks": len(context_chunks),
                    "model": self.model
                }
            )
    
    @with_llm_timeout
    async def generate_simple_response(self, prompt: str) -> str:
        """Generate a simple response without context formatting.
        
        Args:
            prompt: Direct prompt to send to the model
            
        Returns:
            Generated response string
            
        Raises:
            ValidationException: If prompt is empty
            LLMException: If the API call fails
            TimeoutException: If the operation times out
        """
        if not prompt or not prompt.strip():
            raise ValidationException("Prompt cannot be empty", field="prompt")
        
        try:
            logger.debug(f"Generating simple response for prompt: {prompt[:100]}...")
            
            # Generate response using async execution with retry
            async def _generate_simple_response():
                loop = asyncio.get_event_loop()
                response = await loop.run_in_executor(
                    None,
                    lambda: self.generative_model.generate_content(prompt.strip())
                )
                
                if not response.text:
                    raise LLMException("Empty response from LLM")
                
                return response.text.strip()
            
            # Execute with retry logic
            generated_text = await with_retry(
                _generate_simple_response,
                retry_config=RetryConfig(
                    max_retries=settings.max_retries,
                    base_delay=settings.retry_delay,
                    backoff_factor=settings.retry_backoff_factor
                ),
                retryable_exceptions=[
                    ServiceUnavailable,
                    DeadlineExceeded,
                    ResourceExhausted,
                    ConnectionError,
                    TimeoutError
                ],
                operation_name="generate_simple_response"
            )
            
            logger.debug(f"Successfully generated simple response of length: {len(generated_text)}")
            return generated_text
            
        except (ValidationException, TimeoutException):
            raise
        except Exception as e:
            if "authentication" in str(e).lower() or "api key" in str(e).lower():
                raise AuthenticationException(
                    "Invalid API key for LLM service",
                    service="gemini_llm"
                )
            
            logger.error(f"Simple response generation failed: {str(e)}")
            raise LLMException(
                f"Failed to generate simple response: {str(e)}",
                details={"prompt_length": len(prompt), "model": self.model}
            )
    
    def get_system_prompt_template(self) -> str:
        """Get the current system prompt template.
        
        Returns:
            System prompt template string
        """
        return self.SYSTEM_PROMPT_TEMPLATE
    
    def update_generation_config(
        self,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None
    ) -> None:
        """Update the generation configuration.
        
        Args:
            max_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature (0.0 to 1.0)
            top_p: Top-p sampling parameter
            top_k: Top-k sampling parameter
        """
        config_params = {}
        
        if max_tokens is not None:
            config_params['max_output_tokens'] = max_tokens
            self.max_tokens = max_tokens
        
        if temperature is not None:
            config_params['temperature'] = temperature
            self.temperature = temperature
        
        if top_p is not None:
            config_params['top_p'] = top_p
        
        if top_k is not None:
            config_params['top_k'] = top_k
        
        if config_params:
            self.generative_model = genai.GenerativeModel(
                model_name=self.model,
                generation_config=genai.types.GenerationConfig(**config_params)
            )
            logger.info(f"Updated generation config: {config_params}")