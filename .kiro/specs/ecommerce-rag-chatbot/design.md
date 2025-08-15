# Design Document

## Overview

The E-commerce RAG Chatbot Backend is a FastAPI-based system that implements Retrieval-Augmented Generation (RAG) to provide intelligent customer support. The system ingests PDF documents containing product information, policies, and FAQs, then uses Google's Gemini models with Pinecone vector storage to deliver contextually accurate responses to customer queries.

## Architecture

The system follows a clean architecture pattern with clear separation of concerns:

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   API Layer     │    │  Service Layer  │    │ External APIs   │
│                 │    │                 │    │                 │
│ • Chat API      │───▶│ • RAG Service   │───▶│ • Gemini API    │
│ • Ingest API    │    │ • Ingest Svc    │    │ • Pinecone API  │
│                 │    │ • Pinecone Svc  │    │                 │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │
         ▼                       ▼
┌─────────────────┐    ┌─────────────────┐
│  Models Layer   │    │  Utils Layer    │
│                 │    │                 │
│ • Chat Models   │    │ • PDF Loader    │
│ • Ingest Models │    │ • Chunking      │
│                 │    │ • Formatter     │
└─────────────────┘    └─────────────────┘
```

### Core Components

1. **API Layer**: FastAPI endpoints for chat and ingestion operations
2. **Service Layer**: Business logic for RAG operations, ingestion, and vector storage
3. **Models Layer**: Pydantic models for request/response validation
4. **Utils Layer**: Helper functions for PDF processing, text chunking, and formatting
5. **Core Layer**: Configuration management and logging

## Components and Interfaces

### API Endpoints

#### Chat API (`/api/chat`)
```python
POST /chat
Request: ChatRequest
Response: ChatResponse

class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None

class ChatResponse(BaseModel):
    response: str
    sources: List[str]
    session_id: str
```

#### Ingestion API (`/api/ingest`)
```python
POST /ingest
Request: File upload (multipart/form-data)
Response: IngestResponse

class IngestResponse(BaseModel):
    status: str
    message: str
    chunks_processed: int
    namespace: str
```

### Service Interfaces

#### RAG Service
```python
class RAGService:
    async def generate_response(self, query: str) -> ChatResponse
    async def retrieve_context(self, query: str, k: int = 5) -> List[Document]
    async def generate_answer(self, query: str, context: List[Document]) -> str
```

#### Ingestion Service
```python
class IngestionService:
    async def process_pdf(self, file_path: str, namespace: str) -> IngestResponse
    async def chunk_document(self, content: str) -> List[str]
    async def create_embeddings(self, chunks: List[str]) -> List[List[float]]
```

#### Pinecone Service
```python
class PineconeService:
    async def upsert_vectors(self, vectors: List[dict], namespace: str) -> bool
    async def query_vectors(self, query_vector: List[float], k: int, namespace: str) -> List[dict]
    async def delete_namespace(self, namespace: str) -> bool
```

## Data Models

### Vector Storage Schema
```python
{
    "id": "doc_chunk_001",
    "values": [0.1, 0.2, ...],  # 768-dimensional embedding
    "metadata": {
        "text": "chunk content",
        "source": "document_name.pdf",
        "page": 1,
        "chunk_index": 0
    }
}
```

### Configuration Model
```python
class Settings(BaseSettings):
    google_api_key: str
    pinecone_api_key: str
    pinecone_index_name: str
    rag_namespace: str = "prod-v1"
    chunk_size: int = 1000
    chunk_overlap: int = 150
    retrieval_k: int = 5
    
    class Config:
        env_file = ".env"
```

### System Prompt Template
```python
SYSTEM_PROMPT = """You are ShopBot, an AI assistant for an e-commerce site.

Instructions:
- Use ONLY the provided Context to answer customer questions
- If the answer is not in the context, say you don't know
- Be concise, friendly, and helpful
- Always cite your sources as [source: title, p.page]
- Never invent or hallucinate product details
- Focus on helping customers with product information, policies, and FAQs

Context:
{context}

Question: {question}

Answer:"""
```

## Error Handling

### Error Categories and Responses

1. **Validation Errors (400)**
   - Invalid request format
   - Missing required fields
   - File format not supported

2. **Authentication Errors (401)**
   - Invalid API keys
   - Expired credentials

3. **External Service Errors (502/503)**
   - Gemini API failures
   - Pinecone connection issues
   - Rate limiting

4. **Internal Errors (500)**
   - Unexpected exceptions
   - Configuration issues

### Error Response Format
```python
class ErrorResponse(BaseModel):
    error: str
    message: str
    details: Optional[dict] = None
    timestamp: datetime
```

### Retry Strategy
- Exponential backoff for external API calls
- Maximum 3 retry attempts
- Circuit breaker pattern for persistent failures

## Testing Strategy

### Unit Tests
- Service layer methods
- Utility functions
- Model validation
- Configuration loading

### Integration Tests
- API endpoint functionality
- External service integration
- End-to-end RAG pipeline
- Error handling scenarios

### Test Data
- Sample PDF documents
- Mock embeddings
- Predefined query/response pairs

### Testing Tools
- pytest for test framework
- httpx for async API testing
- pytest-mock for mocking external services
- pytest-asyncio for async test support

### Test Coverage Requirements
- Minimum 80% code coverage
- All critical paths tested
- Error scenarios covered
- External service mocking

## Performance Considerations

### Caching Strategy
- Cache embeddings for frequently asked questions
- Redis for session management
- Response caching for identical queries

### Optimization Techniques
- Async/await for I/O operations
- Connection pooling for external services
- Batch processing for embeddings
- Lazy loading of models

### Monitoring and Metrics
- Response time tracking
- Error rate monitoring
- Token usage tracking
- Vector search performance

## Security Considerations

### API Security
- Input validation and sanitization
- Rate limiting per client
- CORS configuration
- Request size limits

### Data Protection
- Secure environment variable handling
- No sensitive data in logs
- Encrypted API communications
- Namespace isolation

### Access Control
- API key authentication
- Role-based access for admin endpoints
- Audit logging for sensitive operations

## Deployment Architecture

### Environment Configuration
```
Development:
- Local Pinecone index
- Debug logging enabled
- Mock external services for testing

Production:
- Production Pinecone index
- Structured logging
- Health check endpoints
- Monitoring integration
```

### Scalability Design
- Stateless service design
- Horizontal scaling capability
- Load balancer compatibility
- Database connection pooling

This design provides a robust, scalable foundation for the RAG chatbot backend while maintaining clean architecture principles and comprehensive error handling.