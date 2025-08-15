"""
Unit tests for text chunking utilities.
"""

import pytest
from unittest.mock import Mock, patch, AsyncMock
from langchain.schema import Document

from app.utils.text_chunker import (
    TextChunker, 
    TextChunkingError, 
    chunk_documents_async, 
    chunk_text_async
)


class TestTextChunker:
    """Test cases for TextChunker class."""
    
    def test_init_default(self):
        """Test TextChunker initialization with default parameters."""
        chunker = TextChunker()
        assert chunker.chunk_size == 1000
        assert chunker.chunk_overlap == 150
        assert chunker.separators == ["\n\n", "\n", " ", ""]
        assert chunker.keep_separator is True
        assert hasattr(chunker, '_splitter')
        assert hasattr(chunker, '_executor')
    
    def test_init_custom(self):
        """Test TextChunker initialization with custom parameters."""
        custom_separators = ["\n", " "]
        chunker = TextChunker(
            chunk_size=500,
            chunk_overlap=50,
            separators=custom_separators,
            keep_separator=False
        )
        assert chunker.chunk_size == 500
        assert chunker.chunk_overlap == 50
        assert chunker.separators == custom_separators
        assert chunker.keep_separator is False
    
    @pytest.mark.asyncio
    async def test_chunk_documents_empty_list(self):
        """Test chunking empty document list."""
        chunker = TextChunker()
        result = await chunker.chunk_documents([])
        assert result == []
    
    @pytest.mark.asyncio
    @patch('app.utils.text_chunker.RecursiveCharacterTextSplitter')
    async def test_chunk_documents_success(self, mock_splitter_class):
        """Test successful document chunking."""
        # Mock input documents
        input_docs = [
            Document(page_content="First document content", metadata={"source": "doc1.pdf"}),
            Document(page_content="Second document content", metadata={"source": "doc2.pdf"})
        ]
        
        # Mock chunked output
        chunked_docs = [
            Document(page_content="First document", metadata={"source": "doc1.pdf"}),
            Document(page_content="content", metadata={"source": "doc1.pdf"}),
            Document(page_content="Second document", metadata={"source": "doc2.pdf"}),
            Document(page_content="content", metadata={"source": "doc2.pdf"})
        ]
        
        # Mock splitter
        mock_splitter_instance = Mock()
        mock_splitter_instance.split_documents.return_value = chunked_docs
        mock_splitter_class.return_value = mock_splitter_instance
        
        chunker = TextChunker()
        result = await chunker.chunk_documents(input_docs)
        
        assert len(result) == 4
        # Check that chunk metadata was added
        for i, doc in enumerate(result):
            assert doc.metadata["chunk_index"] == i
            assert doc.metadata["chunk_size"] == len(doc.page_content)
            assert doc.metadata["total_chunks"] == 4
    
    @pytest.mark.asyncio
    @patch('app.utils.text_chunker.RecursiveCharacterTextSplitter')
    async def test_chunk_documents_error(self, mock_splitter_class):
        """Test document chunking error handling."""
        input_docs = [Document(page_content="Test content", metadata={})]
        
        # Mock splitter to raise exception
        mock_splitter_instance = Mock()
        mock_splitter_instance.split_documents.side_effect = Exception("Chunking failed")
        mock_splitter_class.return_value = mock_splitter_instance
        
        chunker = TextChunker()
        
        with pytest.raises(TextChunkingError, match="Failed to chunk documents"):
            await chunker.chunk_documents(input_docs)
    
    @pytest.mark.asyncio
    async def test_chunk_text_empty_string(self):
        """Test chunking empty text string."""
        chunker = TextChunker()
        result = await chunker.chunk_text("")
        assert result == []
        
        result = await chunker.chunk_text("   ")  # Whitespace only
        assert result == []
    
    @pytest.mark.asyncio
    @patch('app.utils.text_chunker.RecursiveCharacterTextSplitter')
    async def test_chunk_text_success(self, mock_splitter_class):
        """Test successful text chunking."""
        input_text = "This is a long text that will be split into chunks."
        chunks = ["This is a long text", "that will be split", "into chunks."]
        metadata = {"source": "test.txt"}
        
        # Mock splitter
        mock_splitter_instance = Mock()
        mock_splitter_instance.split_text.return_value = chunks
        mock_splitter_class.return_value = mock_splitter_instance
        
        chunker = TextChunker()
        result = await chunker.chunk_text(input_text, metadata)
        
        assert len(result) == 3
        for i, doc in enumerate(result):
            assert doc.page_content == chunks[i]
            assert doc.metadata["source"] == "test.txt"
            assert doc.metadata["chunk_index"] == i
            assert doc.metadata["chunk_size"] == len(chunks[i])
            assert doc.metadata["total_chunks"] == 3
    
    @pytest.mark.asyncio
    @patch('app.utils.text_chunker.RecursiveCharacterTextSplitter')
    async def test_chunk_text_no_metadata(self, mock_splitter_class):
        """Test text chunking without metadata."""
        input_text = "Test text"
        chunks = ["Test text"]
        
        # Mock splitter
        mock_splitter_instance = Mock()
        mock_splitter_instance.split_text.return_value = chunks
        mock_splitter_class.return_value = mock_splitter_instance
        
        chunker = TextChunker()
        result = await chunker.chunk_text(input_text)
        
        assert len(result) == 1
        assert result[0].page_content == "Test text"
        assert result[0].metadata["chunk_index"] == 0
        assert result[0].metadata["total_chunks"] == 1
    
    @pytest.mark.asyncio
    @patch('app.utils.text_chunker.RecursiveCharacterTextSplitter')
    async def test_chunk_text_error(self, mock_splitter_class):
        """Test text chunking error handling."""
        # Mock splitter to raise exception
        mock_splitter_instance = Mock()
        mock_splitter_instance.split_text.side_effect = Exception("Text splitting failed")
        mock_splitter_class.return_value = mock_splitter_instance
        
        chunker = TextChunker()
        
        with pytest.raises(TextChunkingError, match="Failed to chunk text"):
            await chunker.chunk_text("Test text")
    
    def test_get_chunk_stats_empty(self):
        """Test chunk statistics for empty document list."""
        chunker = TextChunker()
        stats = chunker.get_chunk_stats([])
        
        expected = {
            "total_chunks": 0,
            "total_characters": 0,
            "avg_chunk_size": 0,
            "min_chunk_size": 0,
            "max_chunk_size": 0
        }
        assert stats == expected
    
    def test_get_chunk_stats_with_documents(self):
        """Test chunk statistics for document list."""
        documents = [
            Document(page_content="Short", metadata={}),
            Document(page_content="Medium length text", metadata={}),
            Document(page_content="This is a much longer piece of text content", metadata={})
        ]
        
        chunker = TextChunker()
        stats = chunker.get_chunk_stats(documents)
        
        assert stats["total_chunks"] == 3
        assert stats["total_characters"] == 5 + 18 + 43  # Sum of lengths: "Short" + "Medium length text" + "This is a much longer piece of text content"
        assert stats["avg_chunk_size"] == (5 + 18 + 43) / 3
        assert stats["min_chunk_size"] == 5
        assert stats["max_chunk_size"] == 43


class TestTextChunkerConvenienceFunctions:
    """Test cases for convenience functions."""
    
    @pytest.mark.asyncio
    @patch('app.utils.text_chunker.TextChunker')
    async def test_chunk_documents_async(self, mock_chunker_class):
        """Test chunk_documents_async convenience function."""
        input_docs = [Document(page_content="Test", metadata={})]
        expected_result = [Document(page_content="Test chunk", metadata={"chunk_index": 0})]
        
        mock_chunker_instance = Mock()
        mock_chunker_instance.chunk_documents = AsyncMock(return_value=expected_result)
        mock_chunker_class.return_value = mock_chunker_instance
        
        result = await chunk_documents_async(input_docs, chunk_size=500, chunk_overlap=50)
        
        assert result == expected_result
        mock_chunker_class.assert_called_once_with(chunk_size=500, chunk_overlap=50)
        mock_chunker_instance.chunk_documents.assert_called_once_with(input_docs)
    
    @pytest.mark.asyncio
    @patch('app.utils.text_chunker.TextChunker')
    async def test_chunk_text_async(self, mock_chunker_class):
        """Test chunk_text_async convenience function."""
        input_text = "Test text"
        metadata = {"source": "test"}
        expected_result = [Document(page_content="Test text", metadata={"source": "test", "chunk_index": 0})]
        
        mock_chunker_instance = Mock()
        mock_chunker_instance.chunk_text = AsyncMock(return_value=expected_result)
        mock_chunker_class.return_value = mock_chunker_instance
        
        result = await chunk_text_async(input_text, metadata, chunk_size=500, chunk_overlap=50)
        
        assert result == expected_result
        mock_chunker_class.assert_called_once_with(chunk_size=500, chunk_overlap=50)
        mock_chunker_instance.chunk_text.assert_called_once_with(input_text, metadata)


@pytest.fixture
def sample_documents():
    """Fixture providing sample documents for testing."""
    return [
        Document(
            page_content="This is the first document with some content that should be chunked appropriately.",
            metadata={"source": "doc1.pdf", "page": 1}
        ),
        Document(
            page_content="This is the second document with different content that also needs to be processed.",
            metadata={"source": "doc2.pdf", "page": 1}
        )
    ]


@pytest.fixture
def long_text():
    """Fixture providing long text for chunking tests."""
    return """
    This is a very long piece of text that will definitely need to be chunked into smaller pieces.
    It contains multiple paragraphs and sentences that should be split appropriately.
    
    The text chunker should handle this content well and create meaningful chunks that preserve
    the context and readability of the original text while staying within the specified limits.
    
    This paragraph continues the text to make it even longer so we can test the chunking
    functionality more thoroughly and ensure it works correctly with various text lengths.
    """