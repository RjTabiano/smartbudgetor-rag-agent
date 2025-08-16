"""FastAPI application factory."""

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.core.config import settings
from app.core.logging import setup_logging, get_logger
from app.core.error_handlers import setup_error_handlers
from app.core.rate_limiter import RateLimitMiddleware
from app.api.routes import router
from app.models.errors import ErrorResponse, ErrorType

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager with startup validation."""
    # Startup
    logger.info(f"Starting {settings.app_name} v{settings.app_version}")
    logger.info(f"Debug mode: {settings.debug}")
    logger.info(f"RAG namespace: {settings.rag_namespace}")
    logger.info(f"Chunk size: {settings.chunk_size}, overlap: {settings.chunk_overlap}")
    logger.info(f"Retrieval K: {settings.retrieval_k}")
    logger.info(f"Rate limiting: {settings.rate_limit_requests} requests per {settings.rate_limit_window}s")
    
    # Validate external service configuration
    try:
        logger.info("Validating external service configuration...")
        
        # Check API keys are present (not empty)
        if not settings.google_api_key or settings.google_api_key.strip() == "":
            raise ValueError("Google API key is required")
        if not settings.pinecone_api_key or settings.pinecone_api_key.strip() == "":
            raise ValueError("Pinecone API key is required")
        if not settings.pinecone_index_name or settings.pinecone_index_name.strip() == "":
            raise ValueError("Pinecone index name is required")
            
        logger.info("Configuration validation passed")
        
    except Exception as e:
        logger.error(f"Startup validation failed: {e}")
        raise
    
    logger.info("API endpoints available:")
    logger.info("  - POST /api/chat - Chat with the AI assistant")
    logger.info("  - POST /api/ingest - Ingest PDF documents")
    logger.info("  - GET /api/health - Comprehensive health check")
    logger.info("  - GET /api/stats - System statistics")
    logger.info("  - GET /docs - API documentation")
    logger.info("Application startup complete")
    
    yield
    
    # Shutdown
    logger.info("Initiating graceful shutdown...")
    logger.info("Cleaning up resources...")
    logger.info("Application shutdown complete")


def create_app() -> FastAPI:
    """Create and configure FastAPI application with dependency injection."""
    
    # Setup logging
    setup_logging()
    
    # Create FastAPI app with comprehensive configuration
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        debug=settings.debug,
        description="""
        ## SmartBudgetor RAG Chatbot Backend API
        
        A powerful RAG (Retrieval-Augmented Generation) chatbot backend for SmartBudgetor.
        
        ### Features
        - **PDF Document Ingestion**: Upload and process product documentation
        - **Intelligent Chat**: Context-aware responses using Google Gemini models
        - **Vector Search**: Efficient similarity search with Pinecone
        - **Source Citations**: Responses include source references
        - **Rate Limited**: Built-in protection against abuse
        
        ### Getting Started
        1. Configure your API keys in environment variables
        2. Upload PDF documents using the `/api/ingest` endpoint
        3. Start chatting using the `/api/chat` endpoint
        
        ### Authentication
        This API uses API key authentication. Ensure your `GOOGLE_API_KEY` and `PINECONE_API_KEY` 
        are properly configured in your environment.
        
        ### Rate Limits
        - Default: 100 requests per 60 seconds per client
        - Health endpoints are exempt from rate limiting
        
        ### Error Handling
        All endpoints return structured error responses with appropriate HTTP status codes.
        """,
        lifespan=lifespan,
        docs_url="/docs",  # Always enable docs for better developer experience
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        contact={
            "name": "SmartBudgetor RAG Chatbot API Support",
            "url": "https://github.com/RjTabiano/smartbudgetor-rag-agent",
            "email": "tabianorj@gmail.com"
        },
        license_info={
            "name": "MIT License",
            "url": "https://opensource.org/licenses/MIT",
        },
        servers=[
            {"url": f"http://localhost:{settings.port}", "description": "Development server"},
            {"url": "", "description": "Production server"},
        ],
        openapi_tags=[
            {
                "name": "chat",
                "description": "Chat operations for interacting with the RAG chatbot",
            },
            {
                "name": "ingestion", 
                "description": "Document ingestion operations for uploading and processing PDFs",
            },
            {
                "name": "health",
                "description": "Health check and system status endpoints",
            },
            {
                "name": "system",
                "description": "System information and statistics endpoints",
            }
        ]
    )
    
    # Add rate limiting middleware
    app.add_middleware(
        RateLimitMiddleware,
        requests_per_window=settings.rate_limit_requests,
        window_seconds=settings.rate_limit_window,
        exempt_paths=["/health", "/", "/docs", "/openapi.json", "/redoc"]
    )
    
    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Configure appropriately for production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Setup comprehensive error handlers
    setup_error_handlers(app)
    
    # Include API routes
    app.include_router(router)
    

    
    @app.get("/")
    async def root():
        """Root endpoint with API information."""
        return {
            "app_name": settings.app_name,
            "version": settings.app_version,
            "status": "running",
            "endpoints": {
                "chat": "/api/chat",
                "ingest": "/api/ingest", 
                "health": "/api/health",
                "stats": "/api/stats",
                "docs": "/docs"
            }
        }
    
    @app.get("/health")
    async def basic_health_check():
        """Basic health check endpoint."""
        return {
            "status": "healthy",
            "app_name": settings.app_name,
            "version": settings.app_version
        }
    
    return app


# Create app instance
app = create_app()