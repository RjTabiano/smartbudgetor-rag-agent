"""Embedding service for creating vector representations using Google Gemini."""

import asyncio
import logging
from typing import List, Optional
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
    EmbeddingException,
    ValidationException,
    TimeoutException,
    AuthenticationException
)
from app.core.timeout_retry import with_embedding_timeout, with_retry, RetryConfig

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Service for creating embeddings using Google Gemini embedding models."""
    
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        """Initialize the embedding service.
        
        Args:
            api_key: Google API key. If None, uses settings.google_api_key
            model: Embedding model name. If None, uses settings.embedding_model
        """
        self.api_key = api_key or settings.google_api_key
        self.model = model or settings.embedding_model
        
        # Configure the Google AI client
        genai.configure(api_key=self.api_key)
        
        logger.info(f"Initialized EmbeddingService with model: {self.model}")
    
    @with_embedding_timeout
    async def create_embedding(self, text: str) -> List[float]:
        """Create an embedding for a single text.
        
        Args:
            text: Text to embed
            
        Returns:
            List of floats representing the embedding vector
            
        Raises:
            ValidationException: If text is empty or too long
            EmbeddingException: If the API call fails
            TimeoutException: If the operation times out
        """
        if not text or not text.strip():
            raise ValidationException("Text cannot be empty", field="text")
        
        # Gemini embedding models have a token limit
        if len(text) > 20000:  # Conservative estimate for token limit
            raise ValidationException(
                "Text too long for embedding model",
                field="text",
                value=f"{len(text)} characters",
                details={"max_length": 20000}
            )
        
        try:
            logger.debug(f"Creating embedding for text of length: {len(text)}")
            
            # Use the synchronous API in an async context with retry
            async def _create_embedding():
                loop = asyncio.get_event_loop()
                response = await loop.run_in_executor(
                    None,
                    lambda: genai.embed_content(
                        model=f"models/{self.model}",
                        content=text,
                        task_type="retrieval_document"
                    )
                )
                return response['embedding']
            
            # Execute with retry logic
            embedding = await with_retry(
                _create_embedding,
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
                operation_name="create_embedding"
            )
            
            if not embedding:
                raise EmbeddingException("Empty embedding returned from API")
            
            logger.debug(f"Successfully created embedding with dimension: {len(embedding)}")
            return embedding
            
        except (ValidationException, TimeoutException):
            raise
        except Exception as e:
            if "authentication" in str(e).lower() or "api key" in str(e).lower():
                raise AuthenticationException(
                    "Invalid API key for embedding service",
                    service="gemini_embedding"
                )
            
            logger.error(f"Embedding creation failed: {str(e)}")
            raise EmbeddingException(
                f"Failed to create embedding: {str(e)}",
                details={"text_length": len(text), "model": self.model}
            )
    
    async def create_embeddings_batch(self, texts: List[str], batch_size: int = 10) -> List[List[float]]:
        """Create embeddings for multiple texts in batches.
        
        Args:
            texts: List of texts to embed
            batch_size: Number of texts to process in each batch
            
        Returns:
            List of embedding vectors
            
        Raises:
            ValueError: If texts list is empty
            GoogleAPIError: If any API call fails
        """
        if not texts:
            raise ValueError("Texts list cannot be empty")
        
        logger.info(f"Creating embeddings for {len(texts)} texts in batches of {batch_size}")
        
        embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            logger.debug(f"Processing batch {i//batch_size + 1}/{(len(texts) + batch_size - 1)//batch_size}")
            
            # Process batch concurrently
            batch_tasks = [self.create_embedding(text) for text in batch]
            
            try:
                batch_embeddings = await asyncio.gather(*batch_tasks)
                embeddings.extend(batch_embeddings)
                
                # Add small delay between batches to respect rate limits
                if i + batch_size < len(texts):
                    await asyncio.sleep(0.1)
                    
            except Exception as e:
                logger.error(f"Failed to process batch starting at index {i}: {str(e)}")
                raise
        
        logger.info(f"Successfully created {len(embeddings)} embeddings")
        return embeddings
    
    @with_embedding_timeout
    async def create_query_embedding(self, query: str) -> List[float]:
        """Create an embedding for a query text.
        
        Args:
            query: Query text to embed
            
        Returns:
            List of floats representing the query embedding vector
            
        Raises:
            ValidationException: If query is empty
            EmbeddingException: If the API call fails
            TimeoutException: If the operation times out
        """
        if not query or not query.strip():
            raise ValidationException("Query cannot be empty", field="query")
        
        try:
            logger.debug(f"Creating query embedding for: {query[:100]}...")
            
            # Use the synchronous API in an async context with retry
            async def _create_query_embedding():
                loop = asyncio.get_event_loop()
                response = await loop.run_in_executor(
                    None,
                    lambda: genai.embed_content(
                        model=f"models/{self.model}",
                        content=query,
                        task_type="retrieval_query"
                    )
                )
                return response['embedding']
            
            # Execute with retry logic
            embedding = await with_retry(
                _create_query_embedding,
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
                operation_name="create_query_embedding"
            )
            
            if not embedding:
                raise EmbeddingException("Empty query embedding returned from API")
            
            logger.debug(f"Successfully created query embedding with dimension: {len(embedding)}")
            return embedding
            
        except (ValidationException, TimeoutException):
            raise
        except Exception as e:
            if "authentication" in str(e).lower() or "api key" in str(e).lower():
                raise AuthenticationException(
                    "Invalid API key for embedding service",
                    service="gemini_embedding"
                )
            
            logger.error(f"Query embedding creation failed: {str(e)}")
            raise EmbeddingException(
                f"Failed to create query embedding: {str(e)}",
                details={"query_length": len(query), "model": self.model}
            )