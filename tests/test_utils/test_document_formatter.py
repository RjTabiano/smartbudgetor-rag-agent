"""
Unit tests for document formatting utilities.
"""

import pytest
from pathlib import Path
from unittest.mock import Mock, patch
from datetime import datetime
from langchain.schema import Document

from app.utils.document_formatter import (
    DocumentFormatter,
    DocumentFormattingError,
    format_documents_for_embedding,
    extract_source_citations
)


class TestDocumentFormatter:
    """Test cases for DocumentFormatter class."""
    
    def test_init(self):
        """Test DocumentFormatter initialization."""
        formatter = DocumentFormatter()
        assert hasattr(formatter, 'whitespace_pattern')
        assert hasattr(formatter, 'special_chars_pattern')
        assert hasattr(formatter, 'page_break_pattern')
    
    def test_clean_text_empty(self):
        """Test cleaning empty text."""
        formatter = DocumentFormatter()
        assert formatter.clean_text("") == ""
        assert formatter.clean_text(None) == ""
    
    def test_clean_text_whitespace(self):
        """Test cleaning text with excessive whitespace."""
        formatter = DocumentFormatter()
        
        # Multiple spaces
        result = formatter.clean_text("This  has   multiple    spaces")
        assert result == "This has multiple spaces"
        
        # Tabs and newlines
        result = formatter.clean_text("This\thas\n\ntabs\nand\nnewlines")
        assert result == "This has tabs and newlines"
        
        # Leading/trailing whitespace
        result = formatter.clean_text("  \n\t  Text with padding  \n\t  ")
        assert result == "Text with padding"
    
    def test_clean_text_page_breaks(self):
        """Test cleaning text with page breaks."""
        formatter = DocumentFormatter()
        
        # Form feed characters
        result = formatter.clean_text("Page 1\fPage 2\x0cPage 3")
        assert result == "Page 1 Page 2 Page 3"
    
    def test_clean_text_special_characters(self):
        """Test cleaning text with special characters."""
        formatter = DocumentFormatter()
        
        # Null bytes and replacement characters
        result = formatter.clean_text("Text\x00with\ufffdspecial chars")
        assert result == "Textwithspecial chars"
    
    @patch('pathlib.Path.exists')
    @patch('pathlib.Path.stat')
    def test_extract_metadata_from_path_existing_file(self, mock_stat, mock_exists):
        """Test metadata extraction from existing file path."""
        mock_exists.return_value = True
        mock_stat_result = Mock()
        mock_stat_result.st_size = 1024
        mock_stat_result.st_mtime = 1640995200.0  # 2022-01-01 00:00:00
        mock_stat.return_value = mock_stat_result
        
        formatter = DocumentFormatter()
        metadata = formatter.extract_metadata_from_path("test/document.pdf")
        
        assert metadata["filename"] == "document.pdf"
        assert metadata["file_stem"] == "document"
        assert metadata["file_extension"] == ".pdf"
        assert metadata["file_size"] == 1024
        assert "created_at" in metadata
        assert "modified_at" in metadata
    
    @patch('pathlib.Path.exists')
    def test_extract_metadata_from_path_nonexistent_file(self, mock_exists):
        """Test metadata extraction from non-existent file path."""
        mock_exists.return_value = False
        
        formatter = DocumentFormatter()
        metadata = formatter.extract_metadata_from_path("nonexistent.pdf")
        
        assert metadata["filename"] == "nonexistent.pdf"
        assert metadata["file_stem"] == "nonexistent"
        assert metadata["file_extension"] == ".pdf"
        assert metadata["file_size"] == 0
        assert "created_at" in metadata
        assert "modified_at" not in metadata
    
    def test_enhance_document_metadata(self):
        """Test enhancing document with additional metadata."""
        formatter = DocumentFormatter()
        
        original_doc = Document(
            page_content="This is test content with multiple words.",
            metadata={"source": "test.pdf", "page": 1}
        )
        
        additional_metadata = {"custom_field": "custom_value"}
        
        enhanced_doc = formatter.enhance_document_metadata(original_doc, additional_metadata)
        
        # Check original metadata is preserved
        assert enhanced_doc.metadata["source"] == "test.pdf"
        assert enhanced_doc.metadata["page"] == 1
        
        # Check additional metadata is added
        assert enhanced_doc.metadata["custom_field"] == "custom_value"
        
        # Check text statistics are added
        assert enhanced_doc.metadata["text_length"] == len(original_doc.page_content)
        assert enhanced_doc.metadata["word_count"] == 7
        assert enhanced_doc.metadata["line_count"] == 1
        assert "processed_at" in enhanced_doc.metadata
    
    def test_enhance_document_metadata_no_additional(self):
        """Test enhancing document without additional metadata."""
        formatter = DocumentFormatter()
        
        original_doc = Document(
            page_content="Test content\nwith multiple\nlines",
            metadata={"source": "test.pdf"}
        )
        
        enhanced_doc = formatter.enhance_document_metadata(original_doc)
        
        assert enhanced_doc.metadata["source"] == "test.pdf"
        assert enhanced_doc.metadata["text_length"] == len(original_doc.page_content)
        assert enhanced_doc.metadata["word_count"] == 5
        assert enhanced_doc.metadata["line_count"] == 3
    
    def test_format_documents_for_embedding_empty(self):
        """Test formatting empty document list."""
        formatter = DocumentFormatter()
        result = formatter.format_documents_for_embedding([])
        assert result == []
    
    def test_format_documents_for_embedding_success(self):
        """Test successful document formatting for embedding."""
        formatter = DocumentFormatter()
        
        input_docs = [
            Document(
                page_content="  This is   test content  \n\n  with whitespace  ",
                metadata={"source": "test.pdf", "page": 1}
            ),
            Document(
                page_content="Another document\fwith page breaks",
                metadata={"source": "test.pdf", "page": 2}
            )
        ]
        
        result = formatter.format_documents_for_embedding(input_docs, namespace="test")
        
        assert len(result) == 2
        
        # Check first document
        assert result[0].page_content == "This is test content with whitespace"
        assert result[0].metadata["source"] == "test.pdf"
        assert result[0].metadata["page"] == 1
        assert result[0].metadata["namespace"] == "test"
        assert result[0].metadata["document_id"] == "test_0"
        assert "formatted_at" in result[0].metadata
        assert "original_length" in result[0].metadata
        assert "cleaned_length" in result[0].metadata
        
        # Check second document
        assert result[1].page_content == "Another document with page breaks"
        assert result[1].metadata["document_id"] == "test_1"
    
    def test_format_documents_for_embedding_empty_content(self):
        """Test formatting documents with empty content after cleaning."""
        formatter = DocumentFormatter()
        
        input_docs = [
            Document(page_content="Valid content", metadata={"source": "test.pdf"}),
            Document(page_content="   \n\n   ", metadata={"source": "test.pdf"}),  # Empty after cleaning
            Document(page_content="More valid content", metadata={"source": "test.pdf"})
        ]
        
        result = formatter.format_documents_for_embedding(input_docs)
        
        # Should filter out empty document
        assert len(result) == 2
        assert result[0].page_content == "Valid content"
        assert result[1].page_content == "More valid content"
    
    @patch('app.utils.document_formatter.DocumentFormatter.clean_text')
    def test_format_documents_for_embedding_error(self, mock_clean_text):
        """Test error handling in document formatting."""
        mock_clean_text.side_effect = Exception("Cleaning failed")
        
        formatter = DocumentFormatter()
        input_docs = [Document(page_content="Test", metadata={})]
        
        with pytest.raises(DocumentFormattingError, match="Failed to format documents"):
            formatter.format_documents_for_embedding(input_docs)
    
    def test_create_vector_metadata(self):
        """Test creating vector metadata."""
        formatter = DocumentFormatter()
        
        document = Document(
            page_content="This is test content for vector storage.",
            metadata={
                "source": "test.pdf",
                "page": 1,
                "chunk_index": 0
            }
        )
        
        vector_id = "test_vector_001"
        metadata = formatter.create_vector_metadata(document, vector_id)
        
        # Check original metadata is preserved
        assert metadata["source"] == "test.pdf"
        assert metadata["page"] == 1
        assert metadata["chunk_index"] == 0
        
        # Check vector-specific metadata is added
        assert metadata["vector_id"] == vector_id
        assert metadata["text"] == document.page_content
        assert "text_preview" in metadata
        assert "indexed_at" in metadata
        
        # Check text preview
        assert metadata["text_preview"] == document.page_content  # Short enough to not be truncated
    
    def test_create_vector_metadata_long_text(self):
        """Test creating vector metadata with long text."""
        formatter = DocumentFormatter()
        
        long_content = "A" * 300  # Long text that will be truncated
        document = Document(page_content=long_content, metadata={"source": "test.pdf"})
        
        metadata = formatter.create_vector_metadata(document, "test_id")
        
        assert metadata["text"] == long_content
        assert len(metadata["text_preview"]) == 203  # 200 chars + "..."
        assert metadata["text_preview"].endswith("...")
    
    def test_extract_source_citation_full_info(self):
        """Test extracting source citation with full information."""
        formatter = DocumentFormatter()
        
        document = Document(
            page_content="Test content",
            metadata={
                "source": "/path/to/document.pdf",
                "filename": "document.pdf",
                "page": 5
            }
        )
        
        citation = formatter.extract_source_citation(document)
        assert citation == "[source: document.pdf, p.5]"
    
    def test_extract_source_citation_no_filename(self):
        """Test extracting source citation without filename."""
        formatter = DocumentFormatter()
        
        document = Document(
            page_content="Test content",
            metadata={
                "source": "/path/to/document.pdf",
                "page": 3
            }
        )
        
        citation = formatter.extract_source_citation(document)
        assert citation == "[source: document.pdf, p.3]"
    
    def test_extract_source_citation_no_page(self):
        """Test extracting source citation without page number."""
        formatter = DocumentFormatter()
        
        document = Document(
            page_content="Test content",
            metadata={
                "source": "document.pdf",
                "filename": "document.pdf"
            }
        )
        
        citation = formatter.extract_source_citation(document)
        assert citation == "[source: document.pdf]"
    
    def test_extract_source_citation_minimal_info(self):
        """Test extracting source citation with minimal information."""
        formatter = DocumentFormatter()
        
        document = Document(
            page_content="Test content",
            metadata={}
        )
        
        citation = formatter.extract_source_citation(document)
        assert citation == "[source: Unknown]"
    
    def test_get_document_summary_empty(self):
        """Test getting summary for empty document list."""
        formatter = DocumentFormatter()
        summary = formatter.get_document_summary([])
        
        expected = {
            "total_documents": 0,
            "total_characters": 0,
            "total_words": 0,
            "avg_doc_length": 0,
            "sources": []
        }
        assert summary == expected
    
    def test_get_document_summary_with_documents(self):
        """Test getting summary for document list."""
        formatter = DocumentFormatter()
        
        documents = [
            Document(
                page_content="Short text",
                metadata={"source": "doc1.pdf"}
            ),
            Document(
                page_content="This is a longer piece of text content",
                metadata={"source": "doc2.pdf"}
            ),
            Document(
                page_content="Another document from the first source",
                metadata={"source": "doc1.pdf"}
            )
        ]
        
        summary = formatter.get_document_summary(documents)
        
        assert summary["total_documents"] == 3
        assert summary["total_characters"] == 10 + 38 + 38  # Sum of content lengths
        assert summary["total_words"] == 2 + 8 + 6  # Sum of word counts
        assert summary["avg_doc_length"] == (10 + 38 + 38) / 3
        assert set(summary["sources"]) == {"doc1.pdf", "doc2.pdf"}
        assert summary["unique_sources"] == 2


class TestDocumentFormatterConvenienceFunctions:
    """Test cases for convenience functions."""
    
    @patch('app.utils.document_formatter.DocumentFormatter')
    def test_format_documents_for_embedding_function(self, mock_formatter_class):
        """Test format_documents_for_embedding convenience function."""
        input_docs = [Document(page_content="Test", metadata={})]
        expected_result = [Document(page_content="Formatted test", metadata={"namespace": "test"})]
        
        mock_formatter_instance = Mock()
        mock_formatter_instance.format_documents_for_embedding.return_value = expected_result
        mock_formatter_class.return_value = mock_formatter_instance
        
        result = format_documents_for_embedding(input_docs, namespace="test")
        
        assert result == expected_result
        mock_formatter_class.assert_called_once()
        mock_formatter_instance.format_documents_for_embedding.assert_called_once_with(input_docs, "test")
    
    @patch('app.utils.document_formatter.DocumentFormatter')
    def test_extract_source_citations_function(self, mock_formatter_class):
        """Test extract_source_citations convenience function."""
        input_docs = [
            Document(page_content="Test 1", metadata={"source": "doc1.pdf", "page": 1}),
            Document(page_content="Test 2", metadata={"source": "doc2.pdf", "page": 2})
        ]
        expected_citations = ["[source: doc1.pdf, p.1]", "[source: doc2.pdf, p.2]"]
        
        mock_formatter_instance = Mock()
        mock_formatter_instance.extract_source_citation.side_effect = expected_citations
        mock_formatter_class.return_value = mock_formatter_instance
        
        result = extract_source_citations(input_docs)
        
        assert result == expected_citations
        assert mock_formatter_instance.extract_source_citation.call_count == 2


@pytest.fixture
def sample_document():
    """Fixture providing a sample document."""
    return Document(
        page_content="This is a sample document with some content for testing purposes.",
        metadata={
            "source": "sample.pdf",
            "page": 1,
            "filename": "sample.pdf"
        }
    )


@pytest.fixture
def sample_documents():
    """Fixture providing multiple sample documents."""
    return [
        Document(
            page_content="First document content",
            metadata={"source": "doc1.pdf", "page": 1}
        ),
        Document(
            page_content="Second document content",
            metadata={"source": "doc2.pdf", "page": 1}
        ),
        Document(
            page_content="Third document content",
            metadata={"source": "doc1.pdf", "page": 2}
        )
    ]