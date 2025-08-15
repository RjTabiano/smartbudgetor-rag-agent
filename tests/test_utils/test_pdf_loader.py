"""
Unit tests for PDF loading utilities.
"""

import pytest
import asyncio
from pathlib import Path
from unittest.mock import Mock, patch, mock_open, AsyncMock
from langchain.schema import Document

from app.utils.pdf_loader import PDFLoader, PDFLoadError, load_pdf_async


class TestPDFLoader:
    """Test cases for PDFLoader class."""
    
    def test_init_default(self):
        """Test PDFLoader initialization with default parameters."""
        loader = PDFLoader()
        assert loader.use_langchain is True
        assert hasattr(loader, '_executor')
    
    def test_init_pypdf(self):
        """Test PDFLoader initialization with pypdf."""
        loader = PDFLoader(use_langchain=False)
        assert loader.use_langchain is False
        assert hasattr(loader, '_executor')
    
    @pytest.mark.asyncio
    async def test_load_pdf_file_not_found(self):
        """Test loading non-existent PDF file."""
        loader = PDFLoader()
        
        with pytest.raises(FileNotFoundError):
            await loader.load_pdf("nonexistent.pdf")
    
    @pytest.mark.asyncio
    async def test_load_pdf_not_pdf_file(self):
        """Test loading non-PDF file."""
        loader = PDFLoader()
        
        with patch('pathlib.Path.exists', return_value=True):
            with pytest.raises(PDFLoadError, match="File is not a PDF"):
                await loader.load_pdf("test.txt")
    
    @pytest.mark.asyncio
    async def test_load_with_langchain_success(self):
        """Test successful PDF loading with LangChain."""
        # Mock documents
        mock_docs = [
            Document(page_content="Page 1 content", metadata={"page": 1}),
            Document(page_content="Page 2 content", metadata={"page": 2})
        ]
        
        # Mock PyPDFLoader
        mock_loader_instance = Mock()
        mock_loader_instance.load.return_value = mock_docs
        mock_loader_class = Mock(return_value=mock_loader_instance)
        
        loader = PDFLoader(use_langchain=True)
        
        # Create a mock Path object with .pdf suffix
        mock_path = Mock()
        mock_path.exists.return_value = True
        mock_path.suffix = '.pdf'
        
        with patch('pathlib.Path', return_value=mock_path), \
             patch('app.utils.pdf_loader.PyPDFLoader', mock_loader_class):
            
            result = await loader.load_pdf("test.pdf")
            
            assert len(result) == 2
            assert result[0].page_content == "Page 1 content"
            assert result[1].page_content == "Page 2 content"
            mock_loader_class.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_load_with_pypdf_success(self):
        """Test successful PDF loading with pypdf."""
        # Mock PDF pages
        mock_page1 = Mock()
        mock_page1.extract_text.return_value = "Page 1 content"
        mock_page2 = Mock()
        mock_page2.extract_text.return_value = "Page 2 content"
        
        # Mock PDF reader
        mock_reader_instance = Mock()
        mock_reader_instance.pages = [mock_page1, mock_page2]
        mock_pdf_reader = Mock(return_value=mock_reader_instance)
        
        loader = PDFLoader(use_langchain=False)
        
        # Create a mock Path object with .pdf suffix
        mock_path = Mock()
        mock_path.exists.return_value = True
        mock_path.suffix = '.pdf'
        
        with patch('pathlib.Path', return_value=mock_path), \
             patch('builtins.open', mock_open(read_data=b'mock pdf content')), \
             patch('app.utils.pdf_loader.pypdf.PdfReader', mock_pdf_reader):
            
            result = await loader.load_pdf("test.pdf")
            
            assert len(result) == 2
            assert result[0].page_content == "Page 1 content"
            assert result[0].metadata["page"] == 1
            assert result[0].metadata["total_pages"] == 2
            assert result[1].page_content == "Page 2 content"
            assert result[1].metadata["page"] == 2
    
    @pytest.mark.asyncio
    async def test_load_with_pypdf_empty_pages(self):
        """Test PDF loading with empty pages."""
        # Mock PDF pages with empty content
        mock_page1 = Mock()
        mock_page1.extract_text.return_value = "Page 1 content"
        mock_page2 = Mock()
        mock_page2.extract_text.return_value = ""  # Empty page
        mock_page3 = Mock()
        mock_page3.extract_text.return_value = "   "  # Whitespace only
        
        # Mock PDF reader
        mock_reader_instance = Mock()
        mock_reader_instance.pages = [mock_page1, mock_page2, mock_page3]
        mock_pdf_reader = Mock(return_value=mock_reader_instance)
        
        loader = PDFLoader(use_langchain=False)
        
        # Create a mock Path object with .pdf suffix
        mock_path = Mock()
        mock_path.exists.return_value = True
        mock_path.suffix = '.pdf'
        
        with patch('pathlib.Path', return_value=mock_path), \
             patch('builtins.open', mock_open(read_data=b'mock pdf content')), \
             patch('app.utils.pdf_loader.pypdf.PdfReader', mock_pdf_reader):
            
            result = await loader.load_pdf("test.pdf")
            
            # Should only include page with content
            assert len(result) == 1
            assert result[0].page_content == "Page 1 content"
            assert result[0].metadata["page"] == 1
    
    @pytest.mark.asyncio
    async def test_load_with_langchain_error(self):
        """Test PDF loading error with LangChain."""
        mock_loader_class = Mock(side_effect=Exception("Loading failed"))
        
        loader = PDFLoader(use_langchain=True)
        
        # Create a mock Path object with .pdf suffix
        mock_path = Mock()
        mock_path.exists.return_value = True
        mock_path.suffix = '.pdf'
        
        with patch('pathlib.Path', return_value=mock_path), \
             patch('app.utils.pdf_loader.PyPDFLoader', mock_loader_class):
            
            with pytest.raises(PDFLoadError, match="Failed to load PDF"):
                await loader.load_pdf("test.pdf")


class TestPDFLoaderConvenienceFunction:
    """Test cases for convenience functions."""
    
    @pytest.mark.asyncio
    async def test_load_pdf_async_langchain(self):
        """Test load_pdf_async convenience function with LangChain."""
        mock_docs = [Document(page_content="Test content", metadata={"page": 1})]
        
        mock_loader_instance = Mock()
        mock_loader_instance.load_pdf = AsyncMock(return_value=mock_docs)
        mock_loader_class = Mock(return_value=mock_loader_instance)
        
        with patch('app.utils.pdf_loader.PDFLoader', mock_loader_class):
            result = await load_pdf_async("test.pdf", use_langchain=True)
            
            assert result == mock_docs
            mock_loader_class.assert_called_once_with(use_langchain=True)
            mock_loader_instance.load_pdf.assert_called_once_with("test.pdf")
    
    @pytest.mark.asyncio
    async def test_load_pdf_async_pypdf(self):
        """Test load_pdf_async convenience function with pypdf."""
        mock_docs = [Document(page_content="Test content", metadata={"page": 1})]
        
        mock_loader_instance = Mock()
        mock_loader_instance.load_pdf = AsyncMock(return_value=mock_docs)
        mock_loader_class = Mock(return_value=mock_loader_instance)
        
        with patch('app.utils.pdf_loader.PDFLoader', mock_loader_class):
            result = await load_pdf_async("test.pdf", use_langchain=False)
            
            assert result == mock_docs
            mock_loader_class.assert_called_once_with(use_langchain=False)
            mock_loader_instance.load_pdf.assert_called_once_with("test.pdf")


@pytest.fixture
def sample_pdf_path():
    """Fixture providing a sample PDF path."""
    return Path("tests/fixtures/sample.pdf")


@pytest.fixture
def sample_documents():
    """Fixture providing sample documents."""
    return [
        Document(
            page_content="This is page 1 content with some text.",
            metadata={"source": "test.pdf", "page": 1}
        ),
        Document(
            page_content="This is page 2 content with more text.",
            metadata={"source": "test.pdf", "page": 2}
        )
    ]