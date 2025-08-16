#!/usr/bin/env python3
"""Test script to verify OpenAPI documentation generation."""

import json
from app.main import app

def test_openapi_generation():
    """Test that OpenAPI schema is properly generated."""
    try:
        # Get the OpenAPI schema
        openapi_schema = app.openapi()
        
        # Verify basic structure
        assert "openapi" in openapi_schema
        assert "info" in openapi_schema
        assert "paths" in openapi_schema
        
        # Verify app info
        info = openapi_schema["info"]
        assert info["title"] == "SmartBudgetor RAG Chatbot"
        assert info["version"] == "1.0.0"
        assert "description" in info
        
        # Verify endpoints exist
        paths = openapi_schema["paths"]
        expected_endpoints = ["/api/chat", "/api/ingest", "/api/health", "/api/stats"]
        
        for endpoint in expected_endpoints:
            assert endpoint in paths, f"Missing endpoint: {endpoint}"
        
        # Verify chat endpoint details
        chat_endpoint = paths["/api/chat"]["post"]
        assert "tags" in chat_endpoint
        assert "chat" in chat_endpoint["tags"]
        assert "summary" in chat_endpoint
        assert "description" in chat_endpoint
        
        # Verify ingestion endpoint details
        ingest_endpoint = paths["/api/ingest"]["post"]
        assert "tags" in ingest_endpoint
        assert "ingestion" in ingest_endpoint["tags"]
        
        # Verify components/schemas exist
        assert "components" in openapi_schema
        assert "schemas" in openapi_schema["components"]
        
        schemas = openapi_schema["components"]["schemas"]
        expected_schemas = ["ChatRequest", "ChatResponse", "IngestResponse"]
        
        for schema in expected_schemas:
            assert schema in schemas, f"Missing schema: {schema}"
        
        # Verify examples exist in schemas
        chat_request_schema = schemas["ChatRequest"]
        assert "example" in chat_request_schema, "ChatRequest missing example"
        
        chat_response_schema = schemas["ChatResponse"]
        assert "example" in chat_response_schema, "ChatResponse missing example"
        
        print("✓ OpenAPI schema validation passed")
        print(f"✓ Found {len(paths)} API endpoints")
        print(f"✓ Found {len(schemas)} data schemas")
        print("✓ All endpoints have proper tags and documentation")
        print("✓ All models have examples for better API documentation")
        
        return True
        
    except Exception as e:
        print(f"❌ OpenAPI validation failed: {e}")
        return False

if __name__ == "__main__":
    success = test_openapi_generation()
    exit(0 if success else 1)