"""RAG service for end-to-end query processing and response generation."""

import logging
import uuid
from typing import List, Dict, Any, Optional
from datetime import datetime

from app.services.embedding_service import EmbeddingService
from app.services.llm_service import LLMService
from app.services.pinecone_service import PineconeService
from app.models.chat import ChatRequest, ChatResponse
from app.core.config import settings

logger = logging.getLogger(__name__)


class RAGService:
    """Service for end-to-end RAG query processing and response generation."""
    
    def __init__(
        self,
        embedding_service: Optional[EmbeddingService] = None,
        llm_service: Optional[LLMService] = None,
        pinecone_service: Optional[PineconeService] = None
    ):
        """Initialize the RAG service with required dependencies.
        
        Args:
            embedding_service: Service for creating embeddings
            llm_service: Service for generating responses
            pinecone_service: Service for vector storage operations
        """
        self.embedding_service = embedding_service or EmbeddingService()
        self.llm_service = llm_service or LLMService()
        self.pinecone_service = pinecone_service or PineconeService()
        
        # Configuration from settings
        self.retrieval_k = settings.retrieval_k
        self.rag_namespace = settings.rag_namespace
        self.similarity_threshold = 0.7  # Minimum similarity score for relevant context
        
        logger.info("RAG service initialized successfully")
    
    async def generate_response(self, request: ChatRequest) -> ChatResponse:
        """Generate a response to a user query using RAG pipeline.
        
        Args:
            request: Chat request containing user message and optional session_id
            
        Returns:
            ChatResponse with generated answer and source citations
            
        Raises:
            ValueError: If request is invalid
            RuntimeError: If RAG pipeline fails
        """
        try:
            logger.info(f"Processing RAG query: {request.message[:100]}...")
            
            # Generate session ID if not provided
            session_id = request.session_id or str(uuid.uuid4())
            
            # Step 1: Retrieve relevant context
            context_chunks = await self.retrieve_context(
                query=request.message,
                k=self.retrieval_k
            )
            
            # Step 2: Generate response with context
            response_text = await self.generate_answer(
                query=request.message,
                context_chunks=context_chunks
            )
            
            # Step 3: Extract source citations
            sources = self._extract_sources(context_chunks)
            
            # Create response
            response = ChatResponse(
                response=response_text,
                sources=sources,
                session_id=session_id,
                timestamp=datetime.utcnow()
            )
            
            logger.info(f"Successfully generated RAG response with {len(sources)} sources")
            return response
            
        except Exception as e:
            logger.error(f"Failed to generate RAG response: {str(e)}")
            raise RuntimeError(f"RAG pipeline failed: {str(e)}")
    
    async def retrieve_context(
        self,
        query: str,
        k: Optional[int] = None,
        namespace: Optional[str] = None,
        similarity_threshold: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """Retrieve relevant context chunks using vector similarity search.
        
        Args:
            query: User query to search for
            k: Number of top results to retrieve
            namespace: Optional namespace to search in
            similarity_threshold: Minimum similarity score for relevance
            
        Returns:
            List of relevant context chunks with metadata
            
        Raises:
            ValueError: If query is empty
            RuntimeError: If context retrieval fails
        """
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")
        
        try:
            k = k or self.retrieval_k
            namespace = namespace or self.rag_namespace
            threshold = similarity_threshold or self.similarity_threshold
            
            logger.debug(f"Retrieving context for query: {query[:100]}...")
            
            # Step 1: Create query embedding
            query_embedding = await self.embedding_service.create_query_embedding(query)
            
            # Step 2: Search for similar vectors
            search_results = await self.pinecone_service.query_vectors(
                query_vector=query_embedding,
                k=k,
                namespace=namespace,
                include_metadata=True,
                include_values=False
            )
            
            # Step 3: Filter by similarity threshold and format results
            relevant_chunks = []
            for result in search_results:
                score = result.get('score', 0.0)
                
                if score >= threshold:
                    metadata = result.get('metadata', {})
                    
                    # Format context chunk
                    context_chunk = {
                        'text': metadata.get('text', ''),
                        'source': metadata.get('source', 'Unknown'),
                        'page': metadata.get('page', 'Unknown'),
                        'chunk_index': metadata.get('chunk_index', 0),
                        'score': score,
                        'id': result.get('id', '')
                    }
                    
                    relevant_chunks.append(context_chunk)
                else:
                    logger.debug(f"Filtered out chunk with low similarity score: {score}")
            
            logger.info(f"Retrieved {len(relevant_chunks)} relevant context chunks (threshold: {threshold})")
            
            return relevant_chunks
            
        except Exception as e:
            logger.error(f"Failed to retrieve context: {str(e)}")
            raise RuntimeError(f"Context retrieval failed: {str(e)}")
    
    async def generate_answer(
        self,
        query: str,
        context_chunks: List[Dict[str, Any]]
    ) -> str:
        """Generate an answer using LLM with provided context.
        
        Args:
            query: User query
            context_chunks: List of relevant context chunks
            
        Returns:
            Generated answer string
            
        Raises:
            ValueError: If query is empty
            RuntimeError: If answer generation fails
        """
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")
        
        try:
            logger.debug(f"Generating answer with {len(context_chunks)} context chunks")
            
            # Handle case when no relevant context is found
            if not context_chunks:
                return await self._generate_fallback_response(query)
            
            # Generate response using LLM service
            response = await self.llm_service.generate_response(
                question=query,
                context_chunks=context_chunks
            )
            
            logger.debug(f"Generated answer of length: {len(response)}")
            return response
            
        except Exception as e:
            logger.error(f"Failed to generate answer: {str(e)}")
            raise RuntimeError(f"Answer generation failed: {str(e)}")
    
    async def _generate_fallback_response(self, query: str) -> str:
        """Generate a fallback response when no relevant context is found.
        
        Args:
            query: User query
            
        Returns:
            Fallback response string
        """
        logger.info("No relevant context found, generating fallback response")
        
        fallback_responses = [
            "I don't have that information available in my knowledge base. Please contact customer service for assistance.",
            "I couldn't find relevant information to answer your question. You may want to check our website or contact support.",
            "I don't have access to that specific information. Please reach out to our customer service team for help."
        ]
        
        # Use a simple fallback for now - in production, you might want to use the LLM
        # to generate a more contextual "I don't know" response
        return fallback_responses[0]
    
    def _extract_sources(self, context_chunks: List[Dict[str, Any]]) -> List[str]:
        """Extract source citations from context chunks.
        
        Args:
            context_chunks: List of context chunks with metadata
            
        Returns:
            List of formatted source citations
        """
        sources = []
        seen_sources = set()
        
        for chunk in context_chunks:
            source = chunk.get('source', 'Unknown')
            page = chunk.get('page', 'Unknown')
            
            # Format source citation
            citation = f"[source: {source}, p.{page}]"
            
            # Avoid duplicate citations
            if citation not in seen_sources:
                sources.append(citation)
                seen_sources.add(citation)
        
        return sources
    
    async def health_check(self) -> Dict[str, Any]:
        """Perform health check on all RAG service components.
        
        Returns:
            Dictionary with health status of each component
        """
        health_status = {
            'rag_service': 'healthy',
            'embedding_service': 'unknown',
            'llm_service': 'unknown',
            'pinecone_service': 'unknown',
            'timestamp': datetime.utcnow().isoformat()
        }
        
        try:
            # Test embedding service
            test_embedding = await self.embedding_service.create_query_embedding("test")
            if test_embedding and len(test_embedding) > 0:
                health_status['embedding_service'] = 'healthy'
            else:
                health_status['embedding_service'] = 'unhealthy'
        except Exception as e:
            health_status['embedding_service'] = f'unhealthy: {str(e)}'
        
        try:
            # Test LLM service
            test_response = await self.llm_service.generate_simple_response("Say 'test'")
            if test_response and len(test_response) > 0:
                health_status['llm_service'] = 'healthy'
            else:
                health_status['llm_service'] = 'unhealthy'
        except Exception as e:
            health_status['llm_service'] = f'unhealthy: {str(e)}'
        
        try:
            # Test Pinecone service
            stats = await self.pinecone_service.get_index_stats()
            if stats:
                health_status['pinecone_service'] = 'healthy'
            else:
                health_status['pinecone_service'] = 'unhealthy'
        except Exception as e:
            health_status['pinecone_service'] = f'unhealthy: {str(e)}'
        
        # Overall health
        unhealthy_services = [
            service for service, status in health_status.items()
            if isinstance(status, str) and ('unhealthy' in status or 'unknown' in status)
            and service != 'timestamp'
        ]
        
        if unhealthy_services:
            health_status['rag_service'] = f'degraded: {", ".join(unhealthy_services)}'
        
        return health_status
    
    async def get_namespace_info(self, namespace: Optional[str] = None) -> Dict[str, Any]:
        """Get information about the current or specified namespace.
        
        Args:
            namespace: Optional namespace to get info for
            
        Returns:
            Dictionary with namespace information
        """
        try:
            target_namespace = namespace or self.rag_namespace
            stats = await self.pinecone_service.get_index_stats(namespace=target_namespace)
            
            return {
                'namespace': target_namespace,
                'vector_count': stats.get('vector_count', 0),
                'dimension': stats.get('dimension', 0),
                'retrieval_k': self.retrieval_k,
                'similarity_threshold': self.similarity_threshold
            }
            
        except Exception as e:
            logger.error(f"Failed to get namespace info: {str(e)}")
            raise RuntimeError(f"Namespace info retrieval failed: {str(e)}")
    
    def update_config(
        self,
        retrieval_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
        rag_namespace: Optional[str] = None
    ) -> None:
        """Update RAG service configuration.
        
        Args:
            retrieval_k: Number of context chunks to retrieve
            similarity_threshold: Minimum similarity score for relevance
            rag_namespace: Namespace for vector storage
        """
        if retrieval_k is not None:
            if retrieval_k < 1 or retrieval_k > 20:
                raise ValueError("retrieval_k must be between 1 and 20")
            self.retrieval_k = retrieval_k
            logger.info(f"Updated retrieval_k to: {retrieval_k}")
        
        if similarity_threshold is not None:
            if similarity_threshold < 0.0 or similarity_threshold > 1.0:
                raise ValueError("similarity_threshold must be between 0.0 and 1.0")
            self.similarity_threshold = similarity_threshold
            logger.info(f"Updated similarity_threshold to: {similarity_threshold}")
        
        if rag_namespace is not None:
            self.rag_namespace = rag_namespace
            logger.info(f"Updated rag_namespace to: {rag_namespace}")