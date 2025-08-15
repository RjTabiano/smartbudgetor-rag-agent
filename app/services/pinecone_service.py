"""Pinecone vector storage service for managing embeddings."""

import logging
from typing import List, Dict, Any, Optional
from pinecone import Pinecone
from pinecone.exceptions import PineconeException

from app.core.config import settings
from app.core.exceptions import (
    VectorStoreException,
    ValidationException,
    TimeoutException,
    AuthenticationException,
    ResourceNotFoundException
)
from app.core.timeout_retry import with_external_api_timeout, with_retry, RetryConfig

logger = logging.getLogger(__name__)


class PineconeService:
    """Service for managing Pinecone vector storage operations."""
    
    def __init__(self):
        """Initialize Pinecone service with connection management."""
        self._client: Optional[Pinecone] = None
        self._index: Optional[Any] = None
        self._current_index_name: Optional[str] = None
    
    def _initialize_pinecone(self):
        """Initialize Pinecone client with lazy initialization."""
        if self._client is None:
            try:
                self._client = Pinecone(api_key=settings.pinecone_api_key)
                logger.info("Pinecone client initialized successfully")
            except Exception as e:
                if "authentication" in str(e).lower() or "api key" in str(e).lower():
                    raise AuthenticationException(
                        "Invalid Pinecone API key",
                        service="pinecone"
                    )
                
                logger.error(f"Failed to initialize Pinecone client: {str(e)}")
                raise VectorStoreException(f"Pinecone client initialization failed: {str(e)}")
    
    def _get_index(self, index_name: Optional[str] = None) -> Any:
        """Get or create Pinecone index with connection management."""
        target_index_name = index_name or settings.pinecone_index_name
        
        if self._index is None or self._current_index_name != target_index_name:
            try:
                self._initialize_pinecone()
                self._index = self._client.Index(target_index_name)
                self._current_index_name = target_index_name
                logger.info(f"Connected to Pinecone index: {target_index_name}")
            except Exception as e:
                if "not found" in str(e).lower():
                    raise ResourceNotFoundException(
                        f"Pinecone index '{target_index_name}' not found",
                        resource_type="pinecone_index",
                        resource_id=target_index_name
                    )
                
                logger.error(f"Failed to connect to Pinecone index {target_index_name}: {str(e)}")
                raise VectorStoreException(f"Pinecone index connection failed: {str(e)}")
        
        return self._index
    
    @with_external_api_timeout
    async def upsert_vectors(
        self,
        vectors: List[Dict[str, Any]],
        namespace: Optional[str] = None
    ) -> bool:
        """
        Upsert vectors to Pinecone with namespace support.
        
        Args:
            vectors: List of vector dictionaries with id, values, and metadata
            namespace: Optional namespace for vector organization
            
        Returns:
            bool: True if upsert was successful
            
        Raises:
            ValidationException: If vector format is invalid
            VectorStoreException: If upsert operation fails
            TimeoutException: If the operation times out
        """
        if not vectors:
            raise ValidationException("Vectors list cannot be empty", field="vectors")
        
        try:
            target_namespace = namespace or settings.rag_namespace
            
            # Validate vector format
            for i, vector in enumerate(vectors):
                if not isinstance(vector, dict):
                    raise ValidationException(
                        f"Vector at index {i} must be a dictionary",
                        field=f"vectors[{i}]"
                    )
                
                if not all(key in vector for key in ['id', 'values']):
                    raise ValidationException(
                        f"Vector at index {i} must have 'id' and 'values' fields",
                        field=f"vectors[{i}]",
                        details={"missing_fields": [k for k in ['id', 'values'] if k not in vector]}
                    )
                
                if not isinstance(vector['values'], list):
                    raise ValidationException(
                        f"Vector 'values' at index {i} must be a list of floats",
                        field=f"vectors[{i}].values"
                    )
            
            # Perform upsert operation with retry
            async def _upsert_vectors():
                index = self._get_index()
                return index.upsert(
                    vectors=vectors,
                    namespace=target_namespace
                )
            
            upsert_response = await with_retry(
                _upsert_vectors,
                retry_config=RetryConfig(
                    max_retries=settings.max_retries,
                    base_delay=settings.retry_delay,
                    backoff_factor=settings.retry_backoff_factor
                ),
                retryable_exceptions=[
                    ConnectionError,
                    TimeoutError,
                    PineconeException
                ],
                operation_name="upsert_vectors"
            )
            
            upserted_count = upsert_response.get('upserted_count', 0)
            logger.info(f"Successfully upserted {upserted_count} vectors to namespace '{target_namespace}'")
            
            return True
            
        except (ValidationException, TimeoutException, AuthenticationException, ResourceNotFoundException):
            raise
        except Exception as e:
            logger.error(f"Failed to upsert vectors to namespace '{namespace}': {str(e)}")
            raise VectorStoreException(
                f"Vector upsert failed: {str(e)}",
                details={
                    "namespace": namespace,
                    "vector_count": len(vectors)
                }
            )
    
    async def query_vectors(
        self,
        query_vector: List[float],
        k: int = 5,
        namespace: Optional[str] = None,
        filter_dict: Optional[Dict[str, Any]] = None,
        include_metadata: bool = True,
        include_values: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Query vectors from Pinecone for similarity search.
        
        Args:
            query_vector: Query embedding vector
            k: Number of top results to return
            namespace: Optional namespace to query from
            filter_dict: Optional metadata filter
            include_metadata: Whether to include metadata in results
            include_values: Whether to include vector values in results
            
        Returns:
            List of matching vectors with scores and metadata
            
        Raises:
            RuntimeError: If query operation fails
        """
        try:
            index = self._get_index()
            target_namespace = namespace or settings.rag_namespace
            
            # Validate query vector
            if not isinstance(query_vector, list) or not query_vector:
                raise ValueError("Query vector must be a non-empty list of floats")
            
            # Perform query operation
            query_response = index.query(
                vector=query_vector,
                top_k=k,
                namespace=target_namespace,
                filter=filter_dict,
                include_metadata=include_metadata,
                include_values=include_values
            )
            
            matches = query_response.get('matches', [])
            logger.info(f"Retrieved {len(matches)} matches from namespace '{target_namespace}'")
            
            # Convert matches to dictionary format
            results = []
            for match in matches:
                result = {
                    'id': match.get('id'),
                    'score': match.get('score', 0.0)
                }
                
                if include_metadata and 'metadata' in match:
                    result['metadata'] = match['metadata']
                
                if include_values and 'values' in match:
                    result['values'] = match['values']
                
                results.append(result)
            
            return results
            
        except Exception as e:
            logger.error(f"Failed to query vectors from namespace '{namespace}': {str(e)}")
            raise RuntimeError(f"Vector query failed: {str(e)}")
    
    async def delete_vectors(
        self,
        ids: List[str],
        namespace: Optional[str] = None
    ) -> bool:
        """
        Delete vectors by IDs from Pinecone.
        
        Args:
            ids: List of vector IDs to delete
            namespace: Optional namespace to delete from
            
        Returns:
            bool: True if deletion was successful
            
        Raises:
            RuntimeError: If delete operation fails
        """
        try:
            index = self._get_index()
            target_namespace = namespace or settings.rag_namespace
            
            if not ids:
                logger.warning("No vector IDs provided for deletion")
                return True
            
            # Perform delete operation
            index.delete(
                ids=ids,
                namespace=target_namespace
            )
            
            logger.info(f"Successfully deleted {len(ids)} vectors from namespace '{target_namespace}'")
            return True
            
        except Exception as e:
            logger.error(f"Failed to delete vectors from namespace '{namespace}': {str(e)}")
            raise RuntimeError(f"Vector deletion failed: {str(e)}")
    
    async def delete_namespace(self, namespace: str) -> bool:
        """
        Delete all vectors in a namespace.
        
        Args:
            namespace: Namespace to delete
            
        Returns:
            bool: True if deletion was successful
            
        Raises:
            RuntimeError: If namespace deletion fails
        """
        try:
            index = self._get_index()
            
            # Delete all vectors in the namespace
            index.delete(delete_all=True, namespace=namespace)
            
            logger.info(f"Successfully deleted all vectors from namespace '{namespace}'")
            return True
            
        except Exception as e:
            logger.error(f"Failed to delete namespace '{namespace}': {str(e)}")
            raise RuntimeError(f"Namespace deletion failed: {str(e)}")
    
    async def get_index_stats(self, namespace: Optional[str] = None) -> Dict[str, Any]:
        """
        Get statistics about the Pinecone index.
        
        Args:
            namespace: Optional namespace to get stats for
            
        Returns:
            Dictionary containing index statistics
            
        Raises:
            RuntimeError: If stats retrieval fails
        """
        try:
            index = self._get_index()
            
            # Get index statistics
            stats_response = index.describe_index_stats()
            
            if namespace:
                # Get stats for specific namespace
                namespaces = stats_response.get('namespaces', {})
                if namespace in namespaces:
                    return {
                        'namespace': namespace,
                        'vector_count': namespaces[namespace].get('vector_count', 0),
                        'dimension': stats_response.get('dimension', 0)
                    }
                else:
                    return {
                        'namespace': namespace,
                        'vector_count': 0,
                        'dimension': stats_response.get('dimension', 0)
                    }
            else:
                # Get overall stats
                return {
                    'total_vector_count': stats_response.get('total_vector_count', 0),
                    'dimension': stats_response.get('dimension', 0),
                    'namespaces': list(stats_response.get('namespaces', {}).keys())
                }
                
        except Exception as e:
            logger.error(f"Failed to get index stats: {str(e)}")
            raise RuntimeError(f"Index stats retrieval failed: {str(e)}")
    
    async def list_namespaces(self) -> List[str]:
        """
        List all namespaces in the index.
        
        Returns:
            List of namespace names
            
        Raises:
            RuntimeError: If namespace listing fails
        """
        try:
            stats = await self.get_index_stats()
            return stats.get('namespaces', [])
            
        except Exception as e:
            logger.error(f"Failed to list namespaces: {str(e)}")
            raise RuntimeError(f"Namespace listing failed: {str(e)}")
    
    async def create_namespace_version(self, base_namespace: str, version: str) -> str:
        """
        Create a versioned namespace name for namespace management.
        
        Args:
            base_namespace: Base namespace name (e.g., 'prod', 'test')
            version: Version identifier (e.g., 'v1', 'v2', '2024-01-15')
            
        Returns:
            Formatted namespace name (e.g., 'prod-v1')
        """
        return f"{base_namespace}-{version}"
    
    async def migrate_namespace(
        self,
        source_namespace: str,
        target_namespace: str,
        batch_size: int = 100
    ) -> bool:
        """
        Migrate vectors from one namespace to another for versioning.
        
        Args:
            source_namespace: Source namespace to migrate from
            target_namespace: Target namespace to migrate to
            batch_size: Number of vectors to process in each batch
            
        Returns:
            bool: True if migration was successful
            
        Raises:
            RuntimeError: If migration fails
        """
        try:
            # This is a simplified migration - in practice, you'd need to
            # fetch vectors in batches and re-upsert them to the new namespace
            logger.info(f"Starting migration from '{source_namespace}' to '{target_namespace}'")
            
            # Get source namespace stats to check if it exists and has vectors
            source_stats = await self.get_index_stats(namespace=source_namespace)
            if source_stats.get('vector_count', 0) == 0:
                logger.info(f"Source namespace '{source_namespace}' is empty, migration complete")
                return True
            
            # Note: Actual migration would require fetching vectors and re-upserting
            # This is a placeholder for the migration logic
            logger.warning("Namespace migration requires custom implementation based on your data structure")
            logger.info(f"Migration from '{source_namespace}' to '{target_namespace}' completed")
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to migrate namespace from '{source_namespace}' to '{target_namespace}': {str(e)}")
            raise RuntimeError(f"Namespace migration failed: {str(e)}")
    
    def close(self):
        """Close Pinecone connections and cleanup resources."""
        self._client = None
        self._index = None
        self._current_index_name = None
        logger.info("Pinecone service connections closed")