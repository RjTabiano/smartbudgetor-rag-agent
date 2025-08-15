"""
Text chunking utilities for splitting documents into manageable pieces.

This module provides functionality to split text documents into chunks
using LangChain's RecursiveCharacterTextSplitter with configurable parameters.
"""

import logging
from typing import List, Optional, Dict, Any
import asyncio
from concurrent.futures import ThreadPoolExecutor

from langchain.schema import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


class TextChunkingError(Exception):
    """Exception raised when text chunking fails."""
    pass


class TextChunker:
    """
    Text chunker using RecursiveCharacterTextSplitter.
    
    Provides methods to split documents into chunks with configurable
    chunk size, overlap, and separators.
    """
    
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        separators: Optional[List[str]] = None,
        keep_separator: bool = True
    ):
        """
        Initialize text chunker.
        
        Args:
            chunk_size: Maximum size of each chunk
            chunk_overlap: Number of characters to overlap between chunks
            separators: List of separators to use for splitting
            keep_separator: Whether to keep separators in the chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", " ", ""]
        self.keep_separator = keep_separator
        
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=self.separators,
            keep_separator=keep_separator
        )
        
        self._executor = ThreadPoolExecutor(max_workers=2)
        
        logger.info(
            f"Initialized TextChunker with chunk_size={chunk_size}, "
            f"chunk_overlap={chunk_overlap}"
        )
    
    async def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split a list of documents into chunks.
        
        Args:
            documents: List of Document objects to chunk
            
        Returns:
            List of chunked Document objects with updated metadata
            
        Raises:
            TextChunkingError: If chunking fails
        """
        if not documents:
            logger.warning("No documents provided for chunking")
            return []
        
        try:
            def _chunk():
                return self._splitter.split_documents(documents)
            
            loop = asyncio.get_event_loop()
            chunked_docs = await loop.run_in_executor(self._executor, _chunk)
            
            # Add chunk-specific metadata
            for i, doc in enumerate(chunked_docs):
                doc.metadata.update({
                    "chunk_index": i,
                    "chunk_size": len(doc.page_content),
                    "total_chunks": len(chunked_docs)
                })
            
            logger.info(
                f"Split {len(documents)} documents into {len(chunked_docs)} chunks"
            )
            return chunked_docs
            
        except Exception as e:
            logger.error(f"Failed to chunk documents: {str(e)}")
            raise TextChunkingError(f"Failed to chunk documents: {str(e)}") from e
    
    async def chunk_text(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[Document]:
        """
        Split a single text string into chunks.
        
        Args:
            text: Text string to chunk
            metadata: Optional metadata to include in each chunk
            
        Returns:
            List of chunked Document objects
            
        Raises:
            TextChunkingError: If chunking fails
        """
        if not text or not text.strip():
            logger.warning("Empty text provided for chunking")
            return []
        
        try:
            def _chunk():
                return self._splitter.split_text(text)
            
            loop = asyncio.get_event_loop()
            chunks = await loop.run_in_executor(self._executor, _chunk)
            
            # Create Document objects from chunks
            documents = []
            base_metadata = metadata or {}
            
            for i, chunk in enumerate(chunks):
                doc_metadata = base_metadata.copy()
                doc_metadata.update({
                    "chunk_index": i,
                    "chunk_size": len(chunk),
                    "total_chunks": len(chunks)
                })
                
                doc = Document(
                    page_content=chunk,
                    metadata=doc_metadata
                )
                documents.append(doc)
            
            logger.info(f"Split text into {len(documents)} chunks")
            return documents
            
        except Exception as e:
            logger.error(f"Failed to chunk text: {str(e)}")
            raise TextChunkingError(f"Failed to chunk text: {str(e)}") from e
    
    def get_chunk_stats(self, documents: List[Document]) -> Dict[str, Any]:
        """
        Get statistics about chunked documents.
        
        Args:
            documents: List of chunked documents
            
        Returns:
            Dictionary with chunk statistics
        """
        if not documents:
            return {
                "total_chunks": 0,
                "total_characters": 0,
                "avg_chunk_size": 0,
                "min_chunk_size": 0,
                "max_chunk_size": 0
            }
        
        chunk_sizes = [len(doc.page_content) for doc in documents]
        total_chars = sum(chunk_sizes)
        
        return {
            "total_chunks": len(documents),
            "total_characters": total_chars,
            "avg_chunk_size": total_chars / len(documents),
            "min_chunk_size": min(chunk_sizes),
            "max_chunk_size": max(chunk_sizes)
        }
    
    def __del__(self):
        """Clean up thread pool executor."""
        if hasattr(self, '_executor'):
            self._executor.shutdown(wait=False)


async def chunk_documents_async(
    documents: List[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 150
) -> List[Document]:
    """
    Convenience function to chunk documents asynchronously.
    
    Args:
        documents: List of Document objects to chunk
        chunk_size: Maximum size of each chunk
        chunk_overlap: Number of characters to overlap between chunks
        
    Returns:
        List of chunked Document objects
        
    Raises:
        TextChunkingError: If chunking fails
    """
    chunker = TextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return await chunker.chunk_documents(documents)


async def chunk_text_async(
    text: str,
    metadata: Optional[Dict[str, Any]] = None,
    chunk_size: int = 1000,
    chunk_overlap: int = 150
) -> List[Document]:
    """
    Convenience function to chunk text asynchronously.
    
    Args:
        text: Text string to chunk
        metadata: Optional metadata to include in each chunk
        chunk_size: Maximum size of each chunk
        chunk_overlap: Number of characters to overlap between chunks
        
    Returns:
        List of chunked Document objects
        
    Raises:
        TextChunkingError: If chunking fails
    """
    chunker = TextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return await chunker.chunk_text(text, metadata)