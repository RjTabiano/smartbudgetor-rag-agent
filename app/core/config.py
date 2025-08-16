"""Configuration management with environment variables."""

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings
from typing import Optional
import os


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # API Configuration
    app_name: str = "SmartBudgetor RAG Chatbot"
    app_version: str = "1.0.0"
    debug: bool = False
    port: int = 8001  # Default to 8001 to avoid conflicts with common ports
    host: str = "127.0.0.1"  # Default host for development
    
    # External Service API Keys
    google_api_key: str = Field(
        ...,
        description="Google API key for Gemini models"
    )
    pinecone_api_key: str = Field(
        ...,
        description="Pinecone API key for vector storage"
    )
    
    # Pinecone Configuration
    pinecone_index_name: str = Field(
        ...,
        description="Name of the Pinecone index to use"
    )
    rag_namespace: str = Field(
        default="prod-v1",
        description="Namespace for vector storage organization"
    )
    
    # RAG Configuration
    chunk_size: int = 1000
    chunk_overlap: int = 150
    retrieval_k: int = 5
    
    # Embedding Model
    embedding_model: str = "gemini-embedding-001"
    
    # LLM Configuration
    llm_model: str = "gemini-2.5-flash"
    max_tokens: int = 1000
    temperature: float = 0.1
    
    # Logging Configuration
    log_level: str = "INFO"
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # Timeout Configuration
    request_timeout: int = 30
    external_api_timeout: int = 60
    embedding_timeout: int = 120
    llm_timeout: int = 180
    
    # Rate Limiting Configuration
    rate_limit_requests: int = 100
    rate_limit_window: int = 60  # seconds
    
    # Retry Configuration
    max_retries: int = 3
    retry_delay: float = 1.0
    retry_backoff_factor: float = 2.0
    
    @field_validator('google_api_key', 'pinecone_api_key')
    @classmethod
    def validate_api_keys(cls, v):
        """Validate that API keys are not empty."""
        if not v or v.strip() == "":
            raise ValueError("API key cannot be empty")
        return v.strip()
    
    @field_validator('chunk_size')
    @classmethod
    def validate_chunk_size(cls, v):
        """Validate chunk size is reasonable."""
        if v < 100 or v > 5000:
            raise ValueError("chunk_size must be between 100 and 5000")
        return v
    
    @field_validator('chunk_overlap')
    @classmethod
    def validate_chunk_overlap(cls, v, info):
        """Validate chunk overlap is less than chunk size."""
        chunk_size = info.data.get('chunk_size', 1000)
        if v >= chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")
        return v
    
    @field_validator('retrieval_k')
    @classmethod
    def validate_retrieval_k(cls, v):
        """Validate retrieval k is reasonable."""
        if v < 1 or v > 20:
            raise ValueError("retrieval_k must be between 1 and 20")
        return v
    
    @field_validator('port')
    @classmethod
    def validate_port(cls, v):
        """Validate port is in valid range."""
        if v < 1024 or v > 65535:
            raise ValueError("port must be between 1024 and 65535")
        return v
    
    model_config = {
        "env_file": ".env",
        "case_sensitive": False,
        "validate_assignment": True
    }


def get_settings() -> Settings:
    """Get application settings with validation."""
    try:
        return Settings()
    except Exception as e:
        raise RuntimeError(f"Failed to load configuration: {str(e)}")


def get_test_settings() -> Settings:
    """Get test settings with default values."""
    import os
    
    test_defaults = {
        "GOOGLE_API_KEY": "test-google-api-key",
        "PINECONE_API_KEY": "test-pinecone-api-key", 
        "PINECONE_INDEX_NAME": "test-index",
        "RAG_NAMESPACE": "test-namespace"
    }
    
    for key, value in test_defaults.items():
        if key not in os.environ:
            os.environ[key] = value
    
    return Settings()


# Global settings instance
try:
    settings = get_settings()
except RuntimeError:
    # Fallback to test settings if regular settings fail
    settings = get_test_settings()