"""Test configuration and fixtures."""

import pytest
import os
from unittest.mock import patch


@pytest.fixture(autouse=True)
def mock_environment_variables():
    """Mock environment variables for testing."""
    test_env = {
        "GOOGLE_API_KEY": "test-google-api-key",
        "PINECONE_API_KEY": "test-pinecone-api-key",
        "PINECONE_INDEX_NAME": "test-index",
        "RAG_NAMESPACE": "test-namespace",
        "LOG_LEVEL": "DEBUG",
        "RATE_LIMIT_REQUESTS": "10",
        "RATE_LIMIT_WINDOW": "60"
    }
    
    with patch.dict(os.environ, test_env, clear=False):
        yield


@pytest.fixture
def mock_external_services():
    """Mock external services for testing."""
    with patch('google.generativeai.configure'), \
         patch('google.generativeai.embed_content'), \
         patch('google.generativeai.GenerativeModel'), \
         patch('pinecone.Pinecone'):
        yield


@pytest.fixture
def sample_embedding():
    """Sample embedding vector for testing."""
    return [0.1, 0.2, 0.3, 0.4, 0.5] * 153  # 768 dimensions


@pytest.fixture
def sample_context_chunks():
    """Sample context chunks for testing."""
    return [
        {
            "text": "This is a sample product description.",
            "source": "product_catalog.pdf",
            "page": 1,
            "chunk_index": 0,
            "score": 0.9,
            "id": "chunk_001"
        },
        {
            "text": "Our return policy allows 30 days for returns.",
            "source": "policies.pdf",
            "page": 5,
            "chunk_index": 1,
            "score": 0.8,
            "id": "chunk_002"
        }
    ]


@pytest.fixture
def sample_vectors():
    """Sample vectors for testing."""
    return [
        {
            "id": "test_vector_1",
            "values": [0.1, 0.2, 0.3, 0.4, 0.5],
            "metadata": {
                "text": "Sample text 1",
                "source": "test.pdf",
                "page": 1
            }
        },
        {
            "id": "test_vector_2",
            "values": [0.6, 0.7, 0.8, 0.9, 1.0],
            "metadata": {
                "text": "Sample text 2",
                "source": "test.pdf",
                "page": 2
            }
        }
    ]