
import logging
import uuid
import tempfile
import os
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, UploadFile, File, Form, Depends, status
from fastapi.responses import JSONResponse

from app.models.chat import ChatRequest, ChatResponse
from app.models.ingestion import IngestRequest, IngestResponse, IngestionStatus
from app.models.errors import (
    ErrorResponse, 
    ValidationErrorResponse, 
    ExternalServiceErrorResponse,
    FileProcessingErrorResponse,
    ErrorType
)
from app.services.rag_service import RAGService
from app.services.ingestion_service import IngestionService
from app.core.config import settings

logger = logging.getLogger(__name__)

# Create API router
router = APIRouter(prefix="/api", tags=["api"])

# Service dependencies
def get_rag_service() -> RAGService:
    """Dependency to get RAG service instance."""
    return RAGService()

def get_ingestion_service() -> IngestionService:
    """Dependency to get ingestion service instance."""
    return IngestionService()


@router.post(
    "/chat",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    tags=["chat"],
    summary="Chat with AI Assistant",
    description="Send a message to the RAG-powered AI assistant and receive a contextual response",
    responses={
        400: {"model": ValidationErrorResponse, "description": "Invalid request format or empty message"},
        500: {"model": ExternalServiceErrorResponse, "description": "Internal server error"},
        502: {"model": ExternalServiceErrorResponse, "description": "External AI service unavailable"}
    }
)
async def chat(
    request: ChatRequest,
    rag_service: RAGService = Depends(get_rag_service)
) -> ChatResponse:
    """
    Process a chat message and return an AI-generated response.
    
    This endpoint uses RAG (Retrieval-Augmented Generation) to provide
    contextually relevant responses based on ingested documents.
    
    Args:
        request: Chat request containing user message and optional session_id
        rag_service: RAG service dependency
        
    Returns:
        ChatResponse with generated answer and source citations
        
    Raises:
        HTTPException: For validation errors or service failures
    """
    request_id = str(uuid.uuid4())
    
    try:
        logger.info(f"Processing chat request {request_id}: {request.message[:100]}...")
        
        # Validate request
        if not request.message.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error": ErrorType.VALIDATION_ERROR,
                    "message": "Message cannot be empty",
                    "request_id": request_id
                }
            )
        
        # Generate response using RAG service
        response = await rag_service.generate_response(request)
        
        logger.info(f"Successfully processed chat request {request_id}")
        return response
        
    except HTTPException:
        raise
    except ValueError as e:
        logger.error(f"Validation error for request {request_id}: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error": ErrorType.VALIDATION_ERROR,
                "message": f"Invalid request: {str(e)}",
                "request_id": request_id
            }
        )
    except RuntimeError as e:
        logger.error(f"RAG service error for request {request_id}: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail={
                "error": ErrorType.EXTERNAL_SERVICE_ERROR,
                "message": "AI service temporarily unavailable",
                "details": {"service_error": str(e)},
                "request_id": request_id
            }
        )
    except Exception as e:
        logger.error(f"Unexpected error for request {request_id}: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": ErrorType.INTERNAL_ERROR,
                "message": "Internal server error",
                "request_id": request_id
            }
        )


@router.post(
    "/ingest",
    response_model=IngestResponse,
    status_code=status.HTTP_200_OK,
    tags=["ingestion"],
    summary="Ingest PDF Document",
    description="Upload and process a PDF document into the vector database for RAG queries",
    responses={
        400: {"model": ValidationErrorResponse, "description": "Invalid file format or empty file"},
        413: {"model": ValidationErrorResponse, "description": "File too large (max 50MB)"},
        422: {"model": FileProcessingErrorResponse, "description": "PDF processing failed"},
        500: {"model": ExternalServiceErrorResponse, "description": "Vector storage or embedding service error"}
    }
)
async def ingest_document(
    file: UploadFile = File(..., description="PDF file to ingest"),
    namespace: Optional[str] = Form(None, description="Optional namespace for organization"),
    overwrite: bool = Form(False, description="Whether to overwrite existing data"),
    ingestion_service: IngestionService = Depends(get_ingestion_service)
) -> IngestResponse:
    """
    Ingest a PDF document into the vector database.
    
    This endpoint processes uploaded PDF files by:
    1. Extracting text content
    2. Chunking the text into manageable pieces
    3. Creating embeddings using AI models
    4. Storing vectors in the database for later retrieval
    
    Args:
        file: PDF file to upload and process
        namespace: Optional namespace for organizing documents
        overwrite: Whether to overwrite existing data in the namespace
        ingestion_service: Ingestion service dependency
        
    Returns:
        IngestResponse with processing results and statistics
        
    Raises:
        HTTPException: For validation errors or processing failures
    """
    request_id = str(uuid.uuid4())
    temp_file_path = None
    
    try:
        logger.info(f"Processing ingestion request {request_id} for file: {file.filename}")
        
        # Validate file
        if not file.filename:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error": ErrorType.VALIDATION_ERROR,
                    "message": "No file provided",
                    "request_id": request_id
                }
            )
        
        if not file.filename.lower().endswith('.pdf'):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error": ErrorType.VALIDATION_ERROR,
                    "message": "Only PDF files are supported",
                    "details": {"filename": file.filename},
                    "request_id": request_id
                }
            )
        
        # Check file size (50MB limit)
        file_size = 0
        content = await file.read()
        file_size = len(content)
        
        if file_size > 50 * 1024 * 1024:  # 50MB
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail={
                    "error": ErrorType.VALIDATION_ERROR,
                    "message": "File too large (max 50MB)",
                    "details": {"file_size_mb": file_size / (1024 * 1024)},
                    "request_id": request_id
                }
            )
        
        if file_size == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error": ErrorType.VALIDATION_ERROR,
                    "message": "Empty file provided",
                    "request_id": request_id
                }
            )
        
        # Save uploaded file to temporary location
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as temp_file:
            temp_file.write(content)
            temp_file_path = temp_file.name
        
        logger.info(f"Saved uploaded file to temporary location: {temp_file_path}")
        
        # Use provided namespace or default
        target_namespace = namespace or settings.rag_namespace
        
        # Process the file using ingestion service
        response = await ingestion_service.ingest_pdf(
            file_path=temp_file_path,
            namespace=target_namespace,
            overwrite=overwrite
        )
        
        # Log result
        if response.status == IngestionStatus.SUCCESS:
            logger.info(
                f"Successfully processed ingestion request {request_id}: "
                f"{response.chunks_processed} chunks in {response.processing_time_seconds}s"
            )
        else:
            logger.error(f"Ingestion failed for request {request_id}: {response.message}")
        
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error for ingestion request {request_id}: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": ErrorType.INTERNAL_ERROR,
                "message": "File processing failed",
                "details": {"processing_error": str(e)},
                "request_id": request_id
            }
        )
    finally:
        # Clean up temporary file
        if temp_file_path and os.path.exists(temp_file_path):
            try:
                os.unlink(temp_file_path)
                logger.debug(f"Cleaned up temporary file: {temp_file_path}")
            except Exception as e:
                logger.warning(f"Failed to clean up temporary file {temp_file_path}: {str(e)}")


@router.get(
    "/health",
    response_model=dict,
    status_code=status.HTTP_200_OK,
    tags=["health"],
    summary="System Health Check",
    description="Comprehensive health check for all system components including external services"
)
async def health_check(
    rag_service: RAGService = Depends(get_rag_service)
) -> dict:
    """
    Comprehensive health check for all system components.
    
    This endpoint tests the health of:
    - RAG service components
    - External API connections (Gemini, Pinecone)
    - Vector database connectivity
    
    Returns:
        Dictionary with health status of each component
    """
    try:
        logger.debug("Performing comprehensive health check")
        
        # Get health status from RAG service
        health_status = await rag_service.health_check()
        
        # Add basic application info
        health_status.update({
            "app_name": settings.app_name,
            "version": settings.app_version,
            "environment": "development" if settings.debug else "production"
        })
        
        # Determine overall status
        unhealthy_services = [
            service for service, status in health_status.items()
            if isinstance(status, str) and ('unhealthy' in status or 'degraded' in status)
            and service not in ['timestamp', 'app_name', 'version', 'environment']
        ]
        
        if unhealthy_services:
            health_status['overall_status'] = 'degraded'
            logger.warning(f"Health check shows degraded services: {unhealthy_services}")
        else:
            health_status['overall_status'] = 'healthy'
            logger.debug("Health check passed - all services healthy")
        
        return health_status
        
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return {
            "overall_status": "unhealthy",
            "error": str(e),
            "app_name": settings.app_name,
            "version": settings.app_version
        }


@router.get(
    "/stats",
    response_model=dict,
    status_code=status.HTTP_200_OK,
    tags=["system"],
    summary="System Statistics",
    description="Get detailed system statistics including vector counts, namespaces, and configuration"
)
async def get_system_stats(
    namespace: Optional[str] = None,
    rag_service: RAGService = Depends(get_rag_service),
    ingestion_service: IngestionService = Depends(get_ingestion_service)
) -> dict:
    """
    Get system statistics and information.
    
    Args:
        namespace: Optional namespace to get stats for
        
    Returns:
        Dictionary with system statistics
    """
    try:
        logger.debug(f"Getting system stats for namespace: {namespace}")
        
        # Get RAG service info
        rag_info = await rag_service.get_namespace_info(namespace)
        
        # Get ingestion stats
        ingestion_stats = await ingestion_service.get_ingestion_stats(namespace)
        
        # Get available namespaces
        namespaces = await ingestion_service.list_available_namespaces()
        
        stats = {
            "current_namespace": namespace or settings.rag_namespace,
            "vector_count": rag_info.get('vector_count', 0),
            "retrieval_k": rag_info.get('retrieval_k', settings.retrieval_k),
            "similarity_threshold": rag_info.get('similarity_threshold', 0.7),
            "available_namespaces": namespaces,
            "ingestion_status": ingestion_stats.get('status', 'unknown'),
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap
        }
        
        logger.debug("Successfully retrieved system stats")
        return stats
        
    except Exception as e:
        logger.error(f"Failed to get system stats: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": ErrorType.INTERNAL_ERROR,
                "message": "Failed to retrieve system statistics",
                "details": {"error": str(e)}
            }
        )