"""Ingestion-related Pydantic models for file upload and processing."""

from pydantic import BaseModel, Field, field_validator
from typing import Optional
from datetime import datetime
from enum import Enum


class IngestionStatus(str, Enum):
    """Enumeration for ingestion status values."""
    SUCCESS = "success"
    FAILED = "failed"
    PROCESSING = "processing"


class IngestRequest(BaseModel):
    """Model for ingestion API requests."""
    
    namespace: Optional[str] = Field(
        None,
        description="Optional namespace for vector storage organization"
    )
    overwrite: bool = Field(
        default=False,
        description="Whether to overwrite existing data in the namespace"
    )
    
    model_config = {
        "json_schema_extra": {
            "example": {
                "namespace": "product-catalog-v2",
                "overwrite": False
            }
        }
    }


class IngestResponse(BaseModel):
    """Model for ingestion API responses."""
    
    status: IngestionStatus = Field(
        ...,
        description="Status of the ingestion process"
    )
    message: str = Field(
        ...,
        description="Human-readable message about the ingestion result"
    )
    chunks_processed: int = Field(
        default=0,
        ge=0,
        description="Number of text chunks successfully processed"
    )
    namespace: str = Field(
        ...,
        description="Namespace where the data was stored"
    )
    file_name: Optional[str] = Field(
        None,
        description="Name of the processed file"
    )
    processing_time_seconds: Optional[float] = Field(
        None,
        ge=0,
        description="Time taken to process the file in seconds"
    )
    timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="Timestamp when the ingestion was completed"
    )
    
    model_config = {
        "json_schema_extra": {
            "example": {
                "status": "success",
                "message": "Successfully processed and stored 45 chunks",
                "chunks_processed": 45,
                "namespace": "product-catalog-v2",
                "file_name": "product_catalog.pdf",
                "processing_time_seconds": 12.5,
                "timestamp": "2024-01-15T10:30:00Z"
            }
        }
    }


class FileUpload(BaseModel):
    """Model for file upload validation."""
    
    filename: str = Field(
        ...,
        description="Name of the uploaded file"
    )
    content_type: str = Field(
        ...,
        description="MIME type of the uploaded file"
    )
    size_bytes: int = Field(
        ...,
        ge=1,
        le=50 * 1024 * 1024,  # 50MB limit
        description="Size of the uploaded file in bytes"
    )
    
    @field_validator('content_type')
    @classmethod
    def validate_content_type(cls, v):
        """Validate that the uploaded file is a PDF."""
        allowed_types = ['application/pdf']
        if v not in allowed_types:
            raise ValueError(f'File type {v} not supported. Only PDF files are allowed.')
        return v
    
    @field_validator('filename')
    @classmethod
    def validate_filename(cls, v):
        """Validate filename format and extension."""
        if not v.lower().endswith('.pdf'):
            raise ValueError('File must have a .pdf extension')
        if len(v) > 255:
            raise ValueError('Filename too long (max 255 characters)')
        return v
    
    model_config = {
        "json_schema_extra": {
            "example": {
                "filename": "product_catalog.pdf",
                "content_type": "application/pdf",
                "size_bytes": 2048576
            }
        }
    }