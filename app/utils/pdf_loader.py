"""
PDF loading utilities for processing documents.

This module provides functionality to load and extract text from PDF files
using both pypdf and LangChain PyPDFLoader for flexibility and robustness.
"""

import logging
from pathlib import Path
from typing import List, Optional, Union
import asyncio
from concurrent.futures import ThreadPoolExecutor

import pypdf
from langchain_community.document_loaders import PyPDFLoader
from langchain.schema import Document

logger = logging.getLogger(__name__)


class PDFLoadError(Exception):
    """Exception raised when PDF loading fails."""
    pass


class PDFLoader:
    """
    PDF loader that supports both pypdf and LangChain PyPDFLoader.
    
    Provides methods to extract text from PDF files with metadata extraction
    and error handling.
    """
    
    def __init__(self, use_langchain: bool = True):
        """
        Initialize PDF loader.
        
        Args:
            use_langchain: If True, use LangChain PyPDFLoader, otherwise use pypdf
        """
        self.use_langchain = use_langchain
        self._executor = ThreadPoolExecutor(max_workers=2)
    
    async def load_pdf(self, file_path: Union[str, Path]) -> List[Document]:
        """
        Load PDF file and extract text with metadata.
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            List of Document objects with text content and metadata
            
        Raises:
            PDFLoadError: If PDF loading fails
            FileNotFoundError: If file doesn't exist
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"PDF file not found: {file_path}")
        
        if not file_path.suffix.lower() == '.pdf':
            raise PDFLoadError(f"File is not a PDF: {file_path}")
        
        try:
            if self.use_langchain:
                return await self._load_with_langchain(file_path)
            else:
                return await self._load_with_pypdf(file_path)
        except Exception as e:
            logger.error(f"Failed to load PDF {file_path}: {str(e)}")
            raise PDFLoadError(f"Failed to load PDF: {str(e)}") from e
    
    async def _load_with_langchain(self, file_path: Path) -> List[Document]:
        """Load PDF using LangChain PyPDFLoader."""
        def _load():
            loader = PyPDFLoader(str(file_path))
            return loader.load()
        
        loop = asyncio.get_event_loop()
        documents = await loop.run_in_executor(self._executor, _load)
        
        logger.info(f"Loaded {len(documents)} pages from {file_path.name} using LangChain")
        return documents
    
    async def _load_with_pypdf(self, file_path: Path) -> List[Document]:
        """Load PDF using pypdf."""
        def _load():
            documents = []
            with open(file_path, 'rb') as file:
                pdf_reader = pypdf.PdfReader(file)
                
                for page_num, page in enumerate(pdf_reader.pages):
                    text = page.extract_text()
                    if text.strip():  # Only include pages with text
                        doc = Document(
                            page_content=text,
                            metadata={
                                "source": str(file_path),
                                "page": page_num + 1,
                                "total_pages": len(pdf_reader.pages)
                            }
                        )
                        documents.append(doc)
            
            return documents
        
        loop = asyncio.get_event_loop()
        documents = await loop.run_in_executor(self._executor, _load)
        
        logger.info(f"Loaded {len(documents)} pages from {file_path.name} using pypdf")
        return documents
    
    def __del__(self):
        """Clean up thread pool executor."""
        if hasattr(self, '_executor'):
            self._executor.shutdown(wait=False)


async def load_pdf_async(
    file_path: Union[str, Path], 
    use_langchain: bool = True
) -> List[Document]:
    """
    Convenience function to load a PDF file asynchronously.
    
    Args:
        file_path: Path to the PDF file
        use_langchain: If True, use LangChain PyPDFLoader, otherwise use pypdf
        
    Returns:
        List of Document objects with text content and metadata
        
    Raises:
        PDFLoadError: If PDF loading fails
        FileNotFoundError: If file doesn't exist
    """
    loader = PDFLoader(use_langchain=use_langchain)
    return await loader.load_pdf(file_path)