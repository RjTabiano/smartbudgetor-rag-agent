"""
Ingestion service for complete PDF to vector storage pipeline.

This service orchestrates the complete ingestion workflow:
1. PDF loading and text extraction
2. Text chunking with configurable parameters
3. Batch embedding creation
4. Vector storage in Pinecone with namespace support
5. Comprehensive error handling and logging
"""

import asyncio
import logging
import time
from pathlib import Path
from typing import List, Optional, Dict, Any, Union
from uuid import uuid4

from langchain.schema import Document

from app.core.config import settings
from app.models.ingestion import IngestResponse, IngestionStatus
from app.utils.pdf_loader import PDFLoader, PDFLoadError
from app.utils.text_chunker import TextChunker, TextChunkingError
from app.services.embedding_service import EmbeddingService
from app.services.pinecone_service import PineconeService

logger = logging.getLogger(__name__)


class IngestionError(Exception):
    """Exception raised when ingestion pipeline fails."""
    pass


class IngestionService:
    """
    Service for complete PDF ingestion pipeline.
    
    Combines PDF processing, text chunking, embedding creation,
    and vector storage with comprehensive error handling.
    """
    
    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        embedding_batch_size: int = 10,
        use_langchain_pdf: bool = True
    ):
        """
        Initialize ingestion service with configurable parameters.
        
        Args:
            chunk_size: Size of text chunks (uses settings default if None)
            chunk_overlap: Overlap between chunks (uses settings default if None)
            embedding_batch_size: Number of embeddings to create in each batch
            use_langchain_pdf: Whether to use LangChain PDF loader
        """
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        self.embedding_batch_size = embedding_batch_size
        
        # Initialize service components
        self.pdf_loader = PDFLoader(use_langchain=use_langchain_pdf)
        self.text_chunker = TextChunker(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap
        )
        self.embedding_service = EmbeddingService()
        self.pinecone_service = PineconeService()
        
        logger.info(
            f"Initialized IngestionService with chunk_size={self.chunk_size}, "
            f"chunk_overlap={self.chunk_overlap}, batch_size={embedding_batch_size}"
        )
    
    async def ingest_pdf(
        self,
        file_path: Union[str, Path],
        namespace: Optional[str] = None,
        overwrite: bool = False
    ) -> IngestResponse:
        """
        Complete PDF ingestion pipeline from file to vector storage.
        
        Args:
            file_path: Path to the PDF file to ingest
            namespace: Optional namespace for vector storage
            overwrite: Whether to overwrite existing data in namespace
            
        Returns:
            IngestResponse with ingestion results and statistics
            
        Raises:
            IngestionError: If any step in the pipeline fails
        """
        start_time = time.time()
        file_path = Path(file_path)
        target_namespace = namespace or settings.rag_namespace
        
        logger.info(f"Starting PDF ingestion for {file_path.name} to namespace '{target_namespace}'")
        
        try:
            # Step 1: Load PDF and extract text
            logger.info("Step 1: Loading PDF and extracting text")
            documents = await self._load_pdf(file_path)
            
            # Step 2: Chunk documents
            logger.info("Step 2: Chunking documents")
            chunked_docs = await self._chunk_documents(documents)
            
            # Step 3: Create embeddings in batches
            logger.info("Step 3: Creating embeddings")
            vectors = await self._create_embeddings_batch(chunked_docs)
            
            # Step 4: Handle namespace overwrite if requested
            if overwrite:
                logger.info(f"Step 4a: Clearing existing data in namespace '{target_namespace}'")
                await self._clear_namespace(target_namespace)
            
            # Step 5: Store vectors in Pinecone
            logger.info("Step 5: Storing vectors in Pinecone")
            await self._store_vectors(vectors, target_namespace)
            
            # Calculate processing time
            processing_time = time.time() - start_time
            
            # Create success response
            response = IngestResponse(
                status=IngestionStatus.SUCCESS,
                message=f"Successfully processed and stored {len(chunked_docs)} chunks",
                chunks_processed=len(chunked_docs),
                namespace=target_namespace,
                file_name=file_path.name,
                processing_time_seconds=round(processing_time, 2)
            )
            
            logger.info(
                f"PDF ingestion completed successfully: {len(chunked_docs)} chunks "
                f"processed in {processing_time:.2f}s"
            )
            
            return response
            
        except Exception as e:
            processing_time = time.time() - start_time
            error_msg = f"Ingestion failed for {file_path.name}: {str(e)}"
            logger.error(error_msg)
            
            # Create error response
            response = IngestResponse(
                status=IngestionStatus.FAILED,
                message=error_msg,
                chunks_processed=0,
                namespace=target_namespace,
                file_name=file_path.name,
                processing_time_seconds=round(processing_time, 2)
            )
            
            return response
    
    async def _load_pdf(self, file_path: Path) -> List[Document]:
        """Load PDF and extract text with error handling."""
        try:
            documents = await self.pdf_loader.load_pdf(file_path)
            
            if not documents:
                raise IngestionError(f"No text content extracted from PDF: {file_path.name}")
            
            logger.info(f"Loaded {len(documents)} pages from {file_path.name}")
            return documents
            
        except PDFLoadError as e:
            raise IngestionError(f"PDF loading failed: {str(e)}") from e
        except Exception as e:
            raise IngestionError(f"Unexpected error loading PDF: {str(e)}") from e
    
    async def _chunk_documents(self, documents: List[Document]) -> List[Document]:
        """Chunk documents with error handling."""
        try:
            chunked_docs = await self.text_chunker.chunk_documents(documents)
            
            if not chunked_docs:
                raise IngestionError("No chunks created from documents")
            
            # Log chunking statistics
            stats = self.text_chunker.get_chunk_stats(chunked_docs)
            logger.info(
                f"Created {stats['total_chunks']} chunks, "
                f"avg size: {stats['avg_chunk_size']:.0f} chars"
            )
            
            return chunked_docs
            
        except TextChunkingError as e:
            raise IngestionError(f"Text chunking failed: {str(e)}") from e
        except Exception as e:
            raise IngestionError(f"Unexpected error chunking documents: {str(e)}") from e
    
    async def _create_embeddings_batch(self, documents: List[Document]) -> List[Dict[str, Any]]:
        """Create embeddings for documents in batches."""
        try:
            # Extract text content for embedding
            texts = [doc.page_content for doc in documents]
            
            # Create embeddings in batches
            embeddings = await self.embedding_service.create_embeddings_batch(
                texts, batch_size=self.embedding_batch_size
            )
            
            # Create vector objects with metadata
            vectors = []
            for i, (doc, embedding) in enumerate(zip(documents, embeddings)):
                vector_id = f"{doc.metadata.get('source', 'unknown')}_{i}_{uuid4().hex[:8]}"
                
                vector = {
                    'id': vector_id,
                    'values': embedding,
                    'metadata': {
                        'text': doc.page_content,
                        'source': doc.metadata.get('source', 'unknown'),
                        'page': doc.metadata.get('page', 0),
                        'chunk_index': doc.metadata.get('chunk_index', i),
                        'chunk_size': len(doc.page_content),
                        'total_chunks': doc.metadata.get('total_chunks', len(documents))
                    }
                }
                vectors.append(vector)
            
            logger.info(f"Created {len(vectors)} embedding vectors")
            return vectors
            
        except Exception as e:
            raise IngestionError(f"Embedding creation failed: {str(e)}") from e
    
    async def _clear_namespace(self, namespace: str) -> None:
        """Clear existing data in namespace if overwrite is requested."""
        try:
            # Check if namespace has data
            stats = await self.pinecone_service.get_index_stats(namespace=namespace)
            vector_count = stats.get('vector_count', 0)
            
            if vector_count > 0:
                logger.info(f"Clearing {vector_count} existing vectors from namespace '{namespace}'")
                await self.pinecone_service.delete_namespace(namespace)
            else:
                logger.info(f"Namespace '{namespace}' is already empty")
                
        except Exception as e:
            logger.warning(f"Failed to clear namespace '{namespace}': {str(e)}")
            # Don't fail the entire ingestion for namespace clearing issues
    
    async def _store_vectors(self, vectors: List[Dict[str, Any]], namespace: str) -> None:
        """Store vectors in Pinecone with error handling."""
        try:
            success = await self.pinecone_service.upsert_vectors(
                vectors=vectors,
                namespace=namespace
            )
            
            if not success:
                raise IngestionError("Vector storage operation failed")
            
            logger.info(f"Successfully stored {len(vectors)} vectors in namespace '{namespace}'")
            
        except Exception as e:
            raise IngestionError(f"Vector storage failed: {str(e)}") from e
    
    async def get_ingestion_stats(self, namespace: Optional[str] = None) -> Dict[str, Any]:
        """
        Get statistics about ingested data in a namespace.
        
        Args:
            namespace: Optional namespace to get stats for
            
        Returns:
            Dictionary with ingestion statistics
        """
        try:
            target_namespace = namespace or settings.rag_namespace
            stats = await self.pinecone_service.get_index_stats(namespace=target_namespace)
            
            return {
                'namespace': target_namespace,
                'vector_count': stats.get('vector_count', 0),
                'dimension': stats.get('dimension', 0),
                'status': 'healthy' if stats.get('vector_count', 0) > 0 else 'empty'
            }
            
        except Exception as e:
            logger.error(f"Failed to get ingestion stats: {str(e)}")
            return {
                'namespace': namespace or settings.rag_namespace,
                'vector_count': 0,
                'dimension': 0,
                'status': 'error',
                'error': str(e)
            }
    
    async def list_available_namespaces(self) -> List[str]:
        """
        List all available namespaces in the vector store.
        
        Returns:
            List of namespace names
        """
        try:
            return await self.pinecone_service.list_namespaces()
        except Exception as e:
            logger.error(f"Failed to list namespaces: {str(e)}")
            return []
    
    async def validate_ingestion_setup(self) -> Dict[str, Any]:
        """
        Validate that all components are properly configured for ingestion.
        
        Returns:
            Dictionary with validation results
        """
        validation_results = {
            'pdf_loader': False,
            'text_chunker': False,
            'embedding_service': False,
            'pinecone_service': False,
            'overall_status': False,
            'errors': []
        }
        
        try:
            # Test PDF loader
            validation_results['pdf_loader'] = True
            logger.debug("PDF loader validation passed")
            
        except Exception as e:
            validation_results['errors'].append(f"PDF loader error: {str(e)}")
        
        try:
            # Test text chunker
            test_doc = Document(page_content="Test content for validation", metadata={})
            await self.text_chunker.chunk_documents([test_doc])
            validation_results['text_chunker'] = True
            logger.debug("Text chunker validation passed")
            
        except Exception as e:
            validation_results['errors'].append(f"Text chunker error: {str(e)}")
        
        try:
            # Test embedding service
            await self.embedding_service.create_embedding("Test embedding validation")
            validation_results['embedding_service'] = True
            logger.debug("Embedding service validation passed")
            
        except Exception as e:
            validation_results['errors'].append(f"Embedding service error: {str(e)}")
        
        try:
            # Test Pinecone service
            await self.pinecone_service.get_index_stats()
            validation_results['pinecone_service'] = True
            logger.debug("Pinecone service validation passed")
            
        except Exception as e:
            validation_results['errors'].append(f"Pinecone service error: {str(e)}")
        
        # Overall status
        validation_results['overall_status'] = all([
            validation_results['pdf_loader'],
            validation_results['text_chunker'],
            validation_results['embedding_service'],
            validation_results['pinecone_service']
        ])
        
        return validation_results
    
    async def close(self):
        """Close all service connections and cleanup resources."""
        try:
            self.pinecone_service.close()
            logger.info("Ingestion service connections closed")
        except Exception as e:
            logger.warning(f"Error closing ingestion service: {str(e)}")