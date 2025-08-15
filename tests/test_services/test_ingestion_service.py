"""
Integration tests for the IngestionService.

These tests verify the complete ingestion pipeline from PDF to vector storage,
including error handling, batch processing, and service integration.
"""

import pytest
import tempfile
import asyncio
from pathlib import Path
from unittest.mock import Mock, patch, AsyncMock, MagicMock
from langchain.schema import Document

from app.services.ingestion_service import IngestionService, IngestionError
from app.models.ingestion import IngestionStatus
from app.utils.pdf_loader import PDFLoadError
from app.utils.text_chunker import TextChunkingError


class TestIngestionService:
    """Integration tests for IngestionService."""
    
    @pytest.fixture
    def mock_settings(self):
        """Mock settings for testing."""
        mock_settings = Mock()
        mock_settings.chunk_size = 1000
        mock_settings.chunk_overlap = 150
        mock_settings.rag_namespace = "test-namespace"
        return mock_settings
    
    @pytest.fixture
    def sample_documents(self):
        """Sample documents for testing."""
        return [
            Document(
                page_content="This is the first page of a sample PDF document. " * 20,
                metadata={"source": "test.pdf", "page": 1, "total_pages": 2}
            ),
            Document(
                page_content="This is the second page with different content. " * 25,
                metadata={"source": "test.pdf", "page": 2, "total_pages": 2}
            )
        ]
    
    @pytest.fixture
    def sample_chunks(self):
        """Sample chunked documents for testing."""
        return [
            Document(
                page_content="This is chunk 1 content. " * 15,
                metadata={
                    "source": "test.pdf", 
                    "page": 1, 
                    "chunk_index": 0,
                    "chunk_size": 375,
                    "total_chunks": 3
                }
            ),
            Document(
                page_content="This is chunk 2 content. " * 15,
                metadata={
                    "source": "test.pdf", 
                    "page": 1, 
                    "chunk_index": 1,
                    "chunk_size": 375,
                    "total_chunks": 3
                }
            ),
            Document(
                page_content="This is chunk 3 content. " * 15,
                metadata={
                    "source": "test.pdf", 
                    "page": 2, 
                    "chunk_index": 2,
                    "chunk_size": 375,
                    "total_chunks": 3
                }
            )
        ]
    
    @pytest.fixture
    def sample_embeddings(self):
        """Sample embeddings for testing."""
        return [
            [0.1, 0.2, 0.3, 0.4, 0.5],
            [0.6, 0.7, 0.8, 0.9, 1.0],
            [1.1, 1.2, 1.3, 1.4, 1.5]
        ]
    
    @pytest.fixture
    def ingestion_service(self, mock_settings):
        """Create IngestionService instance for testing."""
        with patch('app.services.ingestion_service.settings', mock_settings):
            return IngestionService(
                chunk_size=500,
                chunk_overlap=100,
                embedding_batch_size=2
            )
    
    @pytest.fixture
    def temp_pdf_file(self):
        """Create a temporary PDF file for testing."""
        with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as tmp_file:
            # Write some dummy PDF content
            tmp_file.write(b'%PDF-1.4\n1 0 obj\n<<\n/Type /Catalog\n/Pages 2 0 R\n>>\nendobj\n')
            tmp_file.flush()
            yield Path(tmp_file.name)
        
        # Cleanup
        Path(tmp_file.name).unlink(missing_ok=True)
    
    @pytest.mark.asyncio
    async def test_ingest_pdf_complete_pipeline_success(
        self, 
        ingestion_service, 
        temp_pdf_file,
        sample_documents,
        sample_chunks,
        sample_embeddings
    ):
        """Test complete PDF ingestion pipeline with successful execution."""
        # Mock all service components
        with patch.object(ingestion_service.pdf_loader, 'load_pdf', return_value=sample_documents) as mock_pdf, \
             patch.object(ingestion_service.text_chunker, 'chunk_documents', return_value=sample_chunks) as mock_chunk, \
             patch.object(ingestion_service.embedding_service, 'create_embeddings_batch', return_value=sample_embeddings) as mock_embed, \
             patch.object(ingestion_service.pinecone_service, 'upsert_vectors', return_value=True) as mock_upsert:
            
            # Execute ingestion
            result = await ingestion_service.ingest_pdf(
                file_path=temp_pdf_file,
                namespace="test-ns",
                overwrite=False
            )
            
            # Verify result
            assert result.status == IngestionStatus.SUCCESS
            assert result.chunks_processed == 3
            assert result.namespace == "test-ns"
            assert result.file_name == temp_pdf_file.name
            assert result.processing_time_seconds >= 0
            assert "Successfully processed and stored 3 chunks" in result.message
            
            # Verify service calls
            mock_pdf.assert_called_once_with(temp_pdf_file)
            mock_chunk.assert_called_once_with(sample_documents)
            mock_embed.assert_called_once_with(
                [doc.page_content for doc in sample_chunks],
                batch_size=2
            )
            mock_upsert.assert_called_once()
            
            # Verify vector format
            upsert_call_args = mock_upsert.call_args
            vectors = upsert_call_args[1]['vectors']
            assert len(vectors) == 3
            
            for i, vector in enumerate(vectors):
                assert 'id' in vector
                assert 'values' in vector
                assert 'metadata' in vector
                assert vector['values'] == sample_embeddings[i]
                assert vector['metadata']['text'] == sample_chunks[i].page_content
                assert vector['metadata']['source'] == 'test.pdf'
                assert vector['metadata']['chunk_index'] == i
    
    @pytest.mark.asyncio
    async def test_ingest_pdf_with_overwrite(
        self,
        ingestion_service,
        temp_pdf_file,
        sample_documents,
        sample_chunks,
        sample_embeddings
    ):
        """Test PDF ingestion with namespace overwrite."""
        with patch.object(ingestion_service.pdf_loader, 'load_pdf', return_value=sample_documents), \
             patch.object(ingestion_service.text_chunker, 'chunk_documents', return_value=sample_chunks), \
             patch.object(ingestion_service.embedding_service, 'create_embeddings_batch', return_value=sample_embeddings), \
             patch.object(ingestion_service.pinecone_service, 'upsert_vectors', return_value=True), \
             patch.object(ingestion_service.pinecone_service, 'get_index_stats', return_value={'vector_count': 100}) as mock_stats, \
             patch.object(ingestion_service.pinecone_service, 'delete_namespace', return_value=True) as mock_delete:
            
            result = await ingestion_service.ingest_pdf(
                file_path=temp_pdf_file,
                namespace="test-ns",
                overwrite=True
            )
            
            assert result.status == IngestionStatus.SUCCESS
            mock_stats.assert_called_once_with(namespace="test-ns")
            mock_delete.assert_called_once_with("test-ns")
    
    @pytest.mark.asyncio
    async def test_ingest_pdf_uses_default_namespace(
        self,
        ingestion_service,
        temp_pdf_file,
        sample_documents,
        sample_chunks,
        sample_embeddings,
        mock_settings
    ):
        """Test that ingestion uses default namespace when none provided."""
        with patch.object(ingestion_service.pdf_loader, 'load_pdf', return_value=sample_documents), \
             patch.object(ingestion_service.text_chunker, 'chunk_documents', return_value=sample_chunks), \
             patch.object(ingestion_service.embedding_service, 'create_embeddings_batch', return_value=sample_embeddings), \
             patch.object(ingestion_service.pinecone_service, 'upsert_vectors', return_value=True) as mock_upsert, \
             patch('app.services.ingestion_service.settings', mock_settings):
            
            result = await ingestion_service.ingest_pdf(file_path=temp_pdf_file)
            
            assert result.namespace == mock_settings.rag_namespace
            upsert_call_args = mock_upsert.call_args
            assert upsert_call_args[1]['namespace'] == mock_settings.rag_namespace
    
    @pytest.mark.asyncio
    async def test_ingest_pdf_pdf_loading_failure(self, ingestion_service, temp_pdf_file):
        """Test ingestion failure during PDF loading."""
        with patch.object(ingestion_service.pdf_loader, 'load_pdf', side_effect=PDFLoadError("Failed to load PDF")):
            
            result = await ingestion_service.ingest_pdf(file_path=temp_pdf_file)
            
            assert result.status == IngestionStatus.FAILED
            assert result.chunks_processed == 0
            assert "PDF loading failed" in result.message
            assert result.processing_time_seconds >= 0
    
    @pytest.mark.asyncio
    async def test_ingest_pdf_empty_document(self, ingestion_service, temp_pdf_file):
        """Test ingestion failure when PDF has no content."""
        with patch.object(ingestion_service.pdf_loader, 'load_pdf', return_value=[]):
            
            result = await ingestion_service.ingest_pdf(file_path=temp_pdf_file)
            
            assert result.status == IngestionStatus.FAILED
            assert "No text content extracted from PDF" in result.message
    
    @pytest.mark.asyncio
    async def test_ingest_pdf_chunking_failure(
        self,
        ingestion_service,
        temp_pdf_file,
        sample_documents
    ):
        """Test ingestion failure during text chunking."""
        with patch.object(ingestion_service.pdf_loader, 'load_pdf', return_value=sample_documents), \
             patch.object(ingestion_service.text_chunker, 'chunk_documents', side_effect=TextChunkingError("Chunking failed")):
            
            result = await ingestion_service.ingest_pdf(file_path=temp_pdf_file)
            
            assert result.status == IngestionStatus.FAILED
            assert "Text chunking failed" in result.message
    
    @pytest.mark.asyncio
    async def test_ingest_pdf_embedding_failure(
        self,
        ingestion_service,
        temp_pdf_file,
        sample_documents,
        sample_chunks
    ):
        """Test ingestion failure during embedding creation."""
        with patch.object(ingestion_service.pdf_loader, 'load_pdf', return_value=sample_documents), \
             patch.object(ingestion_service.text_chunker, 'chunk_documents', return_value=sample_chunks), \
             patch.object(ingestion_service.embedding_service, 'create_embeddings_batch', side_effect=Exception("Embedding failed")):
            
            result = await ingestion_service.ingest_pdf(file_path=temp_pdf_file)
            
            assert result.status == IngestionStatus.FAILED
            assert "Embedding creation failed" in result.message
    
    @pytest.mark.asyncio
    async def test_ingest_pdf_vector_storage_failure(
        self,
        ingestion_service,
        temp_pdf_file,
        sample_documents,
        sample_chunks,
        sample_embeddings
    ):
        """Test ingestion failure during vector storage."""
        with patch.object(ingestion_service.pdf_loader, 'load_pdf', return_value=sample_documents), \
             patch.object(ingestion_service.text_chunker, 'chunk_documents', return_value=sample_chunks), \
             patch.object(ingestion_service.embedding_service, 'create_embeddings_batch', return_value=sample_embeddings), \
             patch.object(ingestion_service.pinecone_service, 'upsert_vectors', return_value=False):
            
            result = await ingestion_service.ingest_pdf(file_path=temp_pdf_file)
            
            assert result.status == IngestionStatus.FAILED
            assert "Vector storage operation failed" in result.message
    
    @pytest.mark.asyncio
    async def test_batch_embedding_processing(
        self,
        ingestion_service,
        temp_pdf_file,
        sample_documents
    ):
        """Test that embeddings are processed in batches."""
        # Create more chunks than batch size
        many_chunks = [
            Document(
                page_content=f"Chunk {i} content. " * 10,
                metadata={"source": "test.pdf", "chunk_index": i}
            )
            for i in range(5)  # 5 chunks with batch size of 2
        ]
        
        # Mock embeddings for all chunks
        embeddings = [[float(i)] * 5 for i in range(5)]
        
        with patch.object(ingestion_service.pdf_loader, 'load_pdf', return_value=sample_documents), \
             patch.object(ingestion_service.text_chunker, 'chunk_documents', return_value=many_chunks), \
             patch.object(ingestion_service.embedding_service, 'create_embeddings_batch') as mock_embed, \
             patch.object(ingestion_service.pinecone_service, 'upsert_vectors', return_value=True):
            
            mock_embed.return_value = embeddings
            
            result = await ingestion_service.ingest_pdf(file_path=temp_pdf_file)
            
            assert result.status == IngestionStatus.SUCCESS
            assert result.chunks_processed == 5
            
            # Verify batch processing was called with correct batch size
            mock_embed.assert_called_once_with(
                [doc.page_content for doc in many_chunks],
                batch_size=2
            )
    
    @pytest.mark.asyncio
    async def test_get_ingestion_stats_success(self, ingestion_service):
        """Test getting ingestion statistics."""
        mock_stats = {
            'vector_count': 150,
            'dimension': 768
        }
        
        with patch.object(ingestion_service.pinecone_service, 'get_index_stats', return_value=mock_stats):
            stats = await ingestion_service.get_ingestion_stats("test-ns")
            
            assert stats['namespace'] == 'test-ns'
            assert stats['vector_count'] == 150
            assert stats['dimension'] == 768
            assert stats['status'] == 'healthy'
    
    @pytest.mark.asyncio
    async def test_get_ingestion_stats_empty_namespace(self, ingestion_service):
        """Test getting statistics for empty namespace."""
        mock_stats = {
            'vector_count': 0,
            'dimension': 768
        }
        
        with patch.object(ingestion_service.pinecone_service, 'get_index_stats', return_value=mock_stats):
            stats = await ingestion_service.get_ingestion_stats("empty-ns")
            
            assert stats['status'] == 'empty'
            assert stats['vector_count'] == 0
    
    @pytest.mark.asyncio
    async def test_get_ingestion_stats_error(self, ingestion_service):
        """Test handling of errors when getting ingestion statistics."""
        with patch.object(ingestion_service.pinecone_service, 'get_index_stats', side_effect=Exception("Stats error")):
            stats = await ingestion_service.get_ingestion_stats("test-ns")
            
            assert stats['status'] == 'error'
            assert 'error' in stats
            assert stats['vector_count'] == 0
    
    @pytest.mark.asyncio
    async def test_list_available_namespaces_success(self, ingestion_service):
        """Test listing available namespaces."""
        mock_namespaces = ['prod-v1', 'test-v1', 'dev-v1']
        
        with patch.object(ingestion_service.pinecone_service, 'list_namespaces', return_value=mock_namespaces):
            namespaces = await ingestion_service.list_available_namespaces()
            
            assert namespaces == mock_namespaces
    
    @pytest.mark.asyncio
    async def test_list_available_namespaces_error(self, ingestion_service):
        """Test handling of errors when listing namespaces."""
        with patch.object(ingestion_service.pinecone_service, 'list_namespaces', side_effect=Exception("List error")):
            namespaces = await ingestion_service.list_available_namespaces()
            
            assert namespaces == []
    
    @pytest.mark.asyncio
    async def test_validate_ingestion_setup_all_services_healthy(self, ingestion_service, sample_documents):
        """Test validation when all services are healthy."""
        mock_embedding = [0.1, 0.2, 0.3]
        mock_stats = {'vector_count': 100}
        
        with patch.object(ingestion_service.text_chunker, 'chunk_documents', return_value=sample_documents), \
             patch.object(ingestion_service.embedding_service, 'create_embedding', return_value=mock_embedding), \
             patch.object(ingestion_service.pinecone_service, 'get_index_stats', return_value=mock_stats):
            
            validation = await ingestion_service.validate_ingestion_setup()
            
            assert validation['overall_status'] is True
            assert validation['pdf_loader'] is True
            assert validation['text_chunker'] is True
            assert validation['embedding_service'] is True
            assert validation['pinecone_service'] is True
            assert len(validation['errors']) == 0
    
    @pytest.mark.asyncio
    async def test_validate_ingestion_setup_with_failures(self, ingestion_service):
        """Test validation when some services fail."""
        with patch.object(ingestion_service.text_chunker, 'chunk_documents', side_effect=Exception("Chunker error")), \
             patch.object(ingestion_service.embedding_service, 'create_embedding', side_effect=Exception("Embedding error")), \
             patch.object(ingestion_service.pinecone_service, 'get_index_stats', return_value={}):
            
            validation = await ingestion_service.validate_ingestion_setup()
            
            assert validation['overall_status'] is False
            assert validation['pdf_loader'] is True  # No error
            assert validation['text_chunker'] is False
            assert validation['embedding_service'] is False
            assert validation['pinecone_service'] is True  # No error
            assert len(validation['errors']) == 2
            assert any("Text chunker error" in error for error in validation['errors'])
            assert any("Embedding service error" in error for error in validation['errors'])
    
    @pytest.mark.asyncio
    async def test_close_service(self, ingestion_service):
        """Test closing ingestion service and cleanup."""
        with patch.object(ingestion_service.pinecone_service, 'close') as mock_close:
            await ingestion_service.close()
            mock_close.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_close_service_with_error(self, ingestion_service):
        """Test closing service handles errors gracefully."""
        with patch.object(ingestion_service.pinecone_service, 'close', side_effect=Exception("Close error")):
            # Should not raise exception
            await ingestion_service.close()
    
    def test_initialization_with_custom_parameters(self):
        """Test service initialization with custom parameters."""
        service = IngestionService(
            chunk_size=800,
            chunk_overlap=100,
            embedding_batch_size=5,
            use_langchain_pdf=False
        )
        
        assert service.chunk_size == 800
        assert service.chunk_overlap == 100
        assert service.embedding_batch_size == 5
    
    def test_initialization_with_defaults(self, mock_settings):
        """Test service initialization with default parameters."""
        with patch('app.services.ingestion_service.settings', mock_settings):
            service = IngestionService()
            
            assert service.chunk_size == mock_settings.chunk_size
            assert service.chunk_overlap == mock_settings.chunk_overlap
            assert service.embedding_batch_size == 10  # Default value
    
    @pytest.mark.asyncio
    async def test_clear_namespace_with_existing_data(self, ingestion_service):
        """Test clearing namespace that contains existing data."""
        mock_stats = {'vector_count': 50}
        
        with patch.object(ingestion_service.pinecone_service, 'get_index_stats', return_value=mock_stats), \
             patch.object(ingestion_service.pinecone_service, 'delete_namespace', return_value=True) as mock_delete:
            
            await ingestion_service._clear_namespace("test-ns")
            
            mock_delete.assert_called_once_with("test-ns")
    
    @pytest.mark.asyncio
    async def test_clear_namespace_already_empty(self, ingestion_service):
        """Test clearing namespace that is already empty."""
        mock_stats = {'vector_count': 0}
        
        with patch.object(ingestion_service.pinecone_service, 'get_index_stats', return_value=mock_stats), \
             patch.object(ingestion_service.pinecone_service, 'delete_namespace') as mock_delete:
            
            await ingestion_service._clear_namespace("test-ns")
            
            mock_delete.assert_not_called()
    
    @pytest.mark.asyncio
    async def test_clear_namespace_handles_errors(self, ingestion_service):
        """Test that namespace clearing handles errors gracefully."""
        with patch.object(ingestion_service.pinecone_service, 'get_index_stats', side_effect=Exception("Stats error")):
            # Should not raise exception - errors are logged but don't fail ingestion
            await ingestion_service._clear_namespace("test-ns")
    
    @pytest.mark.asyncio
    async def test_vector_metadata_format(
        self,
        ingestion_service,
        temp_pdf_file,
        sample_documents,
        sample_chunks,
        sample_embeddings
    ):
        """Test that vectors are created with proper metadata format."""
        with patch.object(ingestion_service.pdf_loader, 'load_pdf', return_value=sample_documents), \
             patch.object(ingestion_service.text_chunker, 'chunk_documents', return_value=sample_chunks), \
             patch.object(ingestion_service.embedding_service, 'create_embeddings_batch', return_value=sample_embeddings), \
             patch.object(ingestion_service.pinecone_service, 'upsert_vectors', return_value=True) as mock_upsert:
            
            await ingestion_service.ingest_pdf(file_path=temp_pdf_file)
            
            # Get the vectors that were upserted
            upsert_call_args = mock_upsert.call_args
            vectors = upsert_call_args[1]['vectors']
            
            # Verify vector structure and metadata
            for i, vector in enumerate(vectors):
                assert 'id' in vector
                assert 'values' in vector
                assert 'metadata' in vector
                
                # Verify ID format
                assert vector['id'].startswith('test.pdf_')
                assert len(vector['id'].split('_')) == 3  # source_index_uuid
                
                # Verify metadata fields
                metadata = vector['metadata']
                assert metadata['text'] == sample_chunks[i].page_content
                assert metadata['source'] == 'test.pdf'
                assert metadata['page'] == sample_chunks[i].metadata['page']
                assert metadata['chunk_index'] == i
                assert metadata['chunk_size'] == len(sample_chunks[i].page_content)
                assert metadata['total_chunks'] == 3


class TestIngestionServiceErrorScenarios:
    """Test error scenarios and edge cases for IngestionService."""
    
    @pytest.fixture
    def mock_settings(self):
        """Mock settings for testing."""
        mock_settings = Mock()
        mock_settings.chunk_size = 1000
        mock_settings.chunk_overlap = 150
        mock_settings.rag_namespace = "test-namespace"
        return mock_settings
    
    @pytest.fixture
    def sample_documents(self):
        """Sample documents for testing."""
        return [
            Document(
                page_content="This is the first page of a sample PDF document. " * 20,
                metadata={"source": "test.pdf", "page": 1, "total_pages": 2}
            ),
            Document(
                page_content="This is the second page with different content. " * 25,
                metadata={"source": "test.pdf", "page": 2, "total_pages": 2}
            )
        ]
    
    @pytest.fixture
    def sample_chunks(self):
        """Sample chunked documents for testing."""
        return [
            Document(
                page_content="This is chunk 1 content. " * 15,
                metadata={
                    "source": "test.pdf", 
                    "page": 1, 
                    "chunk_index": 0,
                    "chunk_size": 375,
                    "total_chunks": 3
                }
            ),
            Document(
                page_content="This is chunk 2 content. " * 15,
                metadata={
                    "source": "test.pdf", 
                    "page": 1, 
                    "chunk_index": 1,
                    "chunk_size": 375,
                    "total_chunks": 3
                }
            ),
            Document(
                page_content="This is chunk 3 content. " * 15,
                metadata={
                    "source": "test.pdf", 
                    "page": 2, 
                    "chunk_index": 2,
                    "chunk_size": 375,
                    "total_chunks": 3
                }
            )
        ]
    
    @pytest.fixture
    def sample_embeddings(self):
        """Sample embeddings for testing."""
        return [
            [0.1, 0.2, 0.3, 0.4, 0.5],
            [0.6, 0.7, 0.8, 0.9, 1.0],
            [1.1, 1.2, 1.3, 1.4, 1.5]
        ]
    
    @pytest.fixture
    def ingestion_service(self, mock_settings):
        """Create IngestionService instance for error testing."""
        with patch('app.services.ingestion_service.settings', mock_settings):
            return IngestionService(embedding_batch_size=1)
    
    @pytest.mark.asyncio
    async def test_ingest_nonexistent_file(self, ingestion_service):
        """Test ingestion with nonexistent file."""
        nonexistent_file = Path("/nonexistent/file.pdf")
        
        result = await ingestion_service.ingest_pdf(file_path=nonexistent_file)
        
        assert result.status == IngestionStatus.FAILED
        assert "Ingestion failed" in result.message
    
    @pytest.mark.asyncio
    async def test_ingest_with_concurrent_operations(
        self,
        ingestion_service,
        sample_documents,
        sample_chunks,
        sample_embeddings
    ):
        """Test concurrent ingestion operations."""
        # Create multiple temporary files
        temp_files = []
        for i in range(3):
            with tempfile.NamedTemporaryFile(suffix=f'_test_{i}.pdf', delete=False) as tmp_file:
                tmp_file.write(b'%PDF-1.4\ntest content\n')
                temp_files.append(Path(tmp_file.name))
        
        try:
            # Mock all service components
            with patch.object(ingestion_service.pdf_loader, 'load_pdf', return_value=sample_documents), \
                 patch.object(ingestion_service.text_chunker, 'chunk_documents', return_value=sample_chunks), \
                 patch.object(ingestion_service.embedding_service, 'create_embeddings_batch', return_value=sample_embeddings), \
                 patch.object(ingestion_service.pinecone_service, 'upsert_vectors', return_value=True):
                
                # Run concurrent ingestion operations
                tasks = [
                    ingestion_service.ingest_pdf(file_path=file, namespace=f"test-ns-{i}")
                    for i, file in enumerate(temp_files)
                ]
                
                results = await asyncio.gather(*tasks)
                
                # Verify all operations succeeded
                assert len(results) == 3
                for i, result in enumerate(results):
                    assert result.status == IngestionStatus.SUCCESS
                    assert result.namespace == f"test-ns-{i}"
                    assert result.chunks_processed == 3
        
        finally:
            # Cleanup temporary files
            for file in temp_files:
                file.unlink(missing_ok=True)
    
    @pytest.mark.asyncio
    async def test_memory_usage_with_large_batch(self, ingestion_service):
        """Test memory handling with large document batches."""
        # Create a large number of small chunks
        large_chunk_set = [
            Document(
                page_content=f"Small chunk {i} with minimal content.",
                metadata={"source": "large_doc.pdf", "chunk_index": i}
            )
            for i in range(100)  # 100 small chunks
        ]
        
        # Mock embeddings for all chunks
        embeddings = [[0.1] * 768 for _ in range(100)]
        
        with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as tmp_file:
            tmp_file.write(b'%PDF-1.4\nlarge document content\n')
            temp_file = Path(tmp_file.name)
        
        try:
            with patch.object(ingestion_service.pdf_loader, 'load_pdf', return_value=[large_chunk_set[0]]), \
                 patch.object(ingestion_service.text_chunker, 'chunk_documents', return_value=large_chunk_set), \
                 patch.object(ingestion_service.embedding_service, 'create_embeddings_batch', return_value=embeddings), \
                 patch.object(ingestion_service.pinecone_service, 'upsert_vectors', return_value=True):
                
                result = await ingestion_service.ingest_pdf(file_path=temp_file)
                
                assert result.status == IngestionStatus.SUCCESS
                assert result.chunks_processed == 100
        
        finally:
            temp_file.unlink(missing_ok=True)