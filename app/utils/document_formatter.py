"""
Document formatting utilities for metadata extraction and text processing.

This module provides functionality to format documents, extract metadata,
and prepare text for embedding and storage.
"""

import logging
import re
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
from datetime import datetime

from langchain.schema import Document

logger = logging.getLogger(__name__)


class DocumentFormattingError(Exception):
    """Exception raised when document formatting fails."""
    pass


class DocumentFormatter:
    """
    Document formatter for metadata extraction and text processing.
    
    Provides methods to clean text, extract metadata, and format documents
    for optimal embedding and retrieval.
    """
    
    def __init__(self):
        """Initialize document formatter."""
        # Common patterns for text cleaning
        self.whitespace_pattern = re.compile(r'\s+')
        self.special_chars_pattern = re.compile(r'[^\w\s\-.,!?;:()\[\]{}"\']')
        self.page_break_pattern = re.compile(r'\f|\x0c')
        
        logger.info("Initialized DocumentFormatter")
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text content.
        
        Args:
            text: Raw text to clean
            
        Returns:
            Cleaned text string
        """
        if not text:
            return ""
        
        # Remove page breaks
        text = self.page_break_pattern.sub(' ', text)
        
        # Normalize whitespace
        text = self.whitespace_pattern.sub(' ', text)
        
        # Remove excessive special characters but keep basic punctuation
        # This is conservative to preserve meaning
        text = text.replace('\x00', '')  # Remove null bytes
        text = text.replace('\ufffd', '')  # Remove replacement characters
        
        # Strip and ensure single spaces
        text = text.strip()
        
        return text
    
    def extract_metadata_from_path(self, file_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Extract metadata from file path.
        
        Args:
            file_path: Path to the file
            
        Returns:
            Dictionary with extracted metadata
        """
        file_path = Path(file_path)
        
        metadata = {
            "filename": file_path.name,
            "file_stem": file_path.stem,
            "file_extension": file_path.suffix,
            "file_size": file_path.stat().st_size if file_path.exists() else 0,
            "created_at": datetime.now().isoformat(),
        }
        
        # Add file modification time if file exists
        if file_path.exists():
            metadata["modified_at"] = datetime.fromtimestamp(
                file_path.stat().st_mtime
            ).isoformat()
        
        return metadata
    
    def enhance_document_metadata(
        self, 
        document: Document, 
        additional_metadata: Optional[Dict[str, Any]] = None
    ) -> Document:
        """
        Enhance document with additional metadata.
        
        Args:
            document: Document to enhance
            additional_metadata: Additional metadata to add
            
        Returns:
            Document with enhanced metadata
        """
        enhanced_doc = Document(
            page_content=document.page_content,
            metadata=document.metadata.copy()
        )
        
        # Add text statistics
        text = document.page_content
        enhanced_doc.metadata.update({
            "text_length": len(text),
            "word_count": len(text.split()),
            "line_count": len(text.splitlines()),
            "processed_at": datetime.now().isoformat()
        })
        
        # Add additional metadata if provided
        if additional_metadata:
            enhanced_doc.metadata.update(additional_metadata)
        
        return enhanced_doc
    
    def format_documents_for_embedding(
        self, 
        documents: List[Document],
        namespace: str = "default"
    ) -> List[Document]:
        """
        Format documents for embedding and vector storage.
        
        Args:
            documents: List of documents to format
            namespace: Namespace for vector storage
            
        Returns:
            List of formatted documents
            
        Raises:
            DocumentFormattingError: If formatting fails
        """
        if not documents:
            logger.warning("No documents provided for formatting")
            return []
        
        try:
            formatted_docs = []
            
            for i, doc in enumerate(documents):
                # Clean the text content
                cleaned_text = self.clean_text(doc.page_content)
                
                if not cleaned_text.strip():
                    logger.warning(f"Document {i} has no content after cleaning, skipping")
                    continue
                
                # Create formatted document
                formatted_doc = Document(
                    page_content=cleaned_text,
                    metadata=doc.metadata.copy()
                )
                
                # Add formatting metadata
                formatted_doc.metadata.update({
                    "namespace": namespace,
                    "document_id": f"{namespace}_{i}",
                    "formatted_at": datetime.now().isoformat(),
                    "original_length": len(doc.page_content),
                    "cleaned_length": len(cleaned_text)
                })
                
                formatted_docs.append(formatted_doc)
            
            logger.info(
                f"Formatted {len(formatted_docs)} documents for embedding "
                f"(filtered from {len(documents)} original documents)"
            )
            return formatted_docs
            
        except Exception as e:
            logger.error(f"Failed to format documents: {str(e)}")
            raise DocumentFormattingError(f"Failed to format documents: {str(e)}") from e
    
    def create_vector_metadata(
        self, 
        document: Document, 
        vector_id: str
    ) -> Dict[str, Any]:
        """
        Create metadata for vector storage.
        
        Args:
            document: Source document
            vector_id: Unique vector ID
            
        Returns:
            Dictionary with vector metadata
        """
        # Start with document metadata
        vector_metadata = document.metadata.copy()
        
        # Add vector-specific metadata
        vector_metadata.update({
            "vector_id": vector_id,
            "text": document.page_content,
            "text_preview": document.page_content[:200] + "..." if len(document.page_content) > 200 else document.page_content,
            "indexed_at": datetime.now().isoformat()
        })
        
        # Ensure all values are JSON serializable
        for key, value in vector_metadata.items():
            if isinstance(value, (datetime, Path)):
                vector_metadata[key] = str(value)
            elif not isinstance(value, (str, int, float, bool, list, dict, type(None))):
                vector_metadata[key] = str(value)
        
        return vector_metadata
    
    def extract_source_citation(self, document: Document) -> str:
        """
        Extract source citation from document metadata.
        
        Args:
            document: Document to extract citation from
            
        Returns:
            Formatted citation string
        """
        metadata = document.metadata
        
        # Extract source information
        source = metadata.get("source", "Unknown")
        filename = metadata.get("filename", Path(source).name if source != "Unknown" else "Unknown")
        page = metadata.get("page", "Unknown")
        
        # Format citation
        if page != "Unknown":
            citation = f"[source: {filename}, p.{page}]"
        else:
            citation = f"[source: {filename}]"
        
        return citation
    
    def get_document_summary(self, documents: List[Document]) -> Dict[str, Any]:
        """
        Get summary statistics for a list of documents.
        
        Args:
            documents: List of documents to summarize
            
        Returns:
            Dictionary with document statistics
        """
        if not documents:
            return {
                "total_documents": 0,
                "total_characters": 0,
                "total_words": 0,
                "avg_doc_length": 0,
                "sources": []
            }
        
        total_chars = sum(len(doc.page_content) for doc in documents)
        total_words = sum(len(doc.page_content.split()) for doc in documents)
        sources = list(set(doc.metadata.get("source", "Unknown") for doc in documents))
        
        return {
            "total_documents": len(documents),
            "total_characters": total_chars,
            "total_words": total_words,
            "avg_doc_length": total_chars / len(documents),
            "sources": sources,
            "unique_sources": len(sources)
        }


def format_documents_for_embedding(
    documents: List[Document],
    namespace: str = "default"
) -> List[Document]:
    """
    Convenience function to format documents for embedding.
    
    Args:
        documents: List of documents to format
        namespace: Namespace for vector storage
        
    Returns:
        List of formatted documents
        
    Raises:
        DocumentFormattingError: If formatting fails
    """
    formatter = DocumentFormatter()
    return formatter.format_documents_for_embedding(documents, namespace)


def extract_source_citations(documents: List[Document]) -> List[str]:
    """
    Convenience function to extract source citations from documents.
    
    Args:
        documents: List of documents to extract citations from
        
    Returns:
        List of formatted citation strings
    """
    formatter = DocumentFormatter()
    return [formatter.extract_source_citation(doc) for doc in documents]