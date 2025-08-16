"""Main application entry point."""

import sys
import uvicorn
from app.core.config import settings, get_settings
from app.core.logging import setup_logging, get_logger


def validate_startup_requirements():
    """Validate that all required configuration is available."""
    try:
        # This will raise an exception if required env vars are missing
        settings = get_settings()
        
        # Additional validation checks
        print("✓ Configuration validation passed")
        print(f"✓ App: {settings.app_name} v{settings.app_version}")
        print(f"✓ Debug mode: {settings.debug}")
        print(f"✓ Port: {settings.port}")
        print(f"✓ RAG namespace: {settings.rag_namespace}")
        print(f"✓ Chunk configuration: size={settings.chunk_size}, overlap={settings.chunk_overlap}")
        print(f"✓ Models: embedding={settings.embedding_model}, llm={settings.llm_model}")
        print(f"✓ Rate limiting: {settings.rate_limit_requests} requests per {settings.rate_limit_window}s")
        
        return True
    except Exception as e:
        print(f"❌ Configuration validation failed: {e}")
        print("\n📋 Required environment variables:")
        print("   GOOGLE_API_KEY      - Your Google API key for Gemini models")
        print("   PINECONE_API_KEY    - Your Pinecone API key")
        print("   PINECONE_INDEX_NAME - Name of your Pinecone index")
        print("\n⚙️  Optional environment variables (with defaults):")
        print("   RAG_NAMESPACE       - Namespace for vector storage (default: prod-v1)")
        print("   DEBUG               - Enable debug mode (default: false)")
        print("   LOG_LEVEL           - Logging level (default: INFO)")
        print("   PORT                - Server port (default: 8001)")
        print("   HOST                - Server host (default: 127.0.0.1)")
        print("   CHUNK_SIZE          - Text chunk size (default: 1000)")
        print("   CHUNK_OVERLAP       - Text chunk overlap (default: 150)")
        print("   RETRIEVAL_K         - Number of chunks to retrieve (default: 5)")
        print("   MAX_TOKENS          - Maximum tokens for LLM (default: 1000)")
        print("   TEMPERATURE         - LLM temperature (default: 0.1)")
        print("\n💡 Copy .env.example to .env and configure your API keys")
        return False


def main():
    """Run the application with startup validation."""
    # Validate configuration before starting
    if not validate_startup_requirements():
        sys.exit(1)
    
    # Setup logging
    setup_logging()
    logger = get_logger(__name__)
    
    try:
        logger.info(f"Starting {settings.app_name} v{settings.app_version}")
        logger.info(f"Debug mode: {settings.debug}")
        logger.info(f"Log level: {settings.log_level}")
        # Use configurable port and host
        port = getattr(settings, 'port', 8001)
        host = getattr(settings, 'host', '127.0.0.1')
        
        logger.info(f"Server will be available at http://{host}:{port}")
        logger.info(f"API documentation available at http://{host}:{port}/docs")
        
        # Run the server
        uvicorn.run(
            "app.main:app",
            host=host,
            port=port,
            reload=settings.debug,
            log_level=settings.log_level.lower(),
            access_log=True,
            server_header=False,  # Security: don't expose server info
            date_header=False     # Security: don't expose date header
        )
        
    except KeyboardInterrupt:
        logger.info("Received shutdown signal, stopping server...")
    except Exception as e:
        logger.error(f"Failed to start server: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()