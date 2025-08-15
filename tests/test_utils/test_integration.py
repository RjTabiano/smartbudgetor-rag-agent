"""
Integration tests for PDF processing utilities.
"""

import pytest
from langchain.schema import Document

from app.utils.text_chunker import TextChunker
from app.utils.document_formatter import DocumentFormatter


class TestUtilsIntegration:
    """Integration tests for utils working together."""
    
    @pytest.mark.asyncio
    async def test_text_chunker_and_formatter_integration(self):
        """Test text chunker and document formatter working together."""
        # Create sample documents
        documents = [
            Document(
                page_content="This is a long document that needs to be chunked into smaller pieces for better processing. " * 20,
                metadata={"source": "test.pdf", "page": 1}
            )
        ]
        
        # Chunk the documents
        chunker = TextChunker(chunk_size=200, chunk_overlap=50)
        chunked_docs = await chunker.chunk_documents(documents)
        
        # Should create multiple chunks
        assert len(chunked_docs) > 1
        
        # Format the chunks for embedding
        formatter = DocumentFormatter()
        formatted_docs = formatter.format_documents_for_embedding(chunked_docs, namespace="test")
        
        # Should have same number of documents
        assert len(formatted_docs) == len(chunked_docs)
        
        # Each document should have proper metadata
        for i, doc in enumerate(formatted_docs):
            assert doc.metadata["namespace"] == "test"
            assert doc.metadata["document_id"] == f"test_{i}"
            assert "formatted_at" in doc.metadata
            assert "chunk_index" in doc.metadata
            
        # Test source citation extraction
        citations = [formatter.extract_source_citation(doc) for doc in formatted_docs]
        assert all("[source: test.pdf, p.1]" in citation for citation in citations)
    
    def test_document_formatter_stats(self):
        """Test document formatter statistics."""
        documents = [
            Document(page_content="Short", metadata={"source": "doc1.pdf"}),
            Document(page_content="Medium length content", metadata={"source": "doc2.pdf"}),
            Document(page_content="This is a much longer document with more content", metadata={"source": "doc1.pdf"})
        ]
        
        formatter = DocumentFormatter()
        stats = formatter.get_document_summary(documents)
        
        assert stats["total_documents"] == 3
        assert stats["total_characters"] > 0
        assert stats["total_words"] > 0
        assert stats["avg_doc_length"] > 0
        assert len(stats["sources"]) == 2  # Two unique sources
    
    @pytest.mark.asyncio
    async def test_chunker_stats(self):
        """Test text chunker statistics."""
        documents = [
            Document(page_content="A" * 500, metadata={}),  # 500 chars
            Document(page_content="B" * 300, metadata={}),  # 300 chars
        ]
        
        chunker = TextChunker(chunk_size=200, chunk_overlap=50)
        chunked_docs = await chunker.chunk_documents(documents)
        
        stats = chunker.get_chunk_stats(chunked_docs)
        
        assert stats["total_chunks"] > 2  # Should create multiple chunks
        assert stats["total_characters"] > 800  # Total includes overlaps from chunking
        assert stats["min_chunk_size"] > 0
        assert stats["max_chunk_size"] <= 200  # Respects chunk size limit
        assert stats["avg_chunk_size"] > 0