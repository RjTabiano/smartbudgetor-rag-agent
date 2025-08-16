# SmartBudgetor RAG Chatbot Backend

A FastAPI-based RAG (Retrieval-Augmented Generation) chatbot backend for SmartBudgetor.

## 🚀 Features

- **PDF Document Ingestion**: Upload and process PDF documents containing product information
- **Intelligent Chat**: RAG-powered responses using Google Gemini models
- **Vector Storage**: Efficient similarity search with Pinecone
- **Clean Architecture**: Modular design with clear separation of concerns
- **Comprehensive API**: RESTful endpoints with automatic documentation
- **Error Handling**: Robust error handling with structured responses
- **Rate Limiting**: Built-in rate limiting for API protection
- **Configuration Validation**: Startup validation with clear error messages

## 📁 Project Structure

```
├── app/
│   ├── api/              # FastAPI endpoints and routes
│   │   ├── routes.py     # Main API router
│   │   └── endpoints/    # Individual endpoint modules
│   ├── core/             # Core configuration and utilities
│   │   ├── config.py     # Environment configuration
│   │   ├── logging.py    # Logging setup
│   │   └── error_handlers.py # Global error handling
│   ├── models/           # Pydantic data models
│   │   ├── chat.py       # Chat request/response models
│   │   ├── ingestion.py  # Document ingestion models
│   │   └── errors.py     # Error response models
│   ├── services/         # Business logic services
│   │   ├── rag_service.py      # RAG query processing
│   │   ├── ingestion_service.py # Document ingestion
│   │   ├── pinecone_service.py # Vector storage operations
│   │   └── llm_service.py      # LLM integration
│   └── utils/            # Helper utilities
│       ├── pdf_loader.py       # PDF processing
│       ├── chunking.py         # Text chunking
│       └── formatters.py       # Response formatting
├── tests/                # Comprehensive test suite
├── main.py              # Application entry point
├── requirements.txt     # Python dependencies
├── .env.example         # Environment variables template
└── README.md           # This file
```

## 🛠️ Setup

### Prerequisites

- Python 3.8+
- Google AI API key (for Gemini models)
- Pinecone API key and index

### Installation

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd ecommerce-rag-chatbot
   ```

2. **Create virtual environment (recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```
   
   Edit `.env` with your configuration:
   ```env
   # Required
   GOOGLE_API_KEY=your_google_api_key_here
   PINECONE_API_KEY=your_pinecone_api_key_here
   PINECONE_INDEX_NAME=your_pinecone_index_name
   
   # Optional (defaults provided)
   RAG_NAMESPACE=prod-v1
   DEBUG=false
   PORT=8001
   ```

### API Keys Setup

#### Google AI API Key
1. Visit [Google AI Studio](https://makersuite.google.com/app/apikey)
2. Create a new API key
3. Add it to your `.env` file as `GOOGLE_API_KEY`

#### Pinecone Setup
1. Sign up at [Pinecone](https://www.pinecone.io/)
2. Create a new index with:
   - Dimensions: 768 (for gemini-embedding-001)
   - Metric: cosine
3. Get your API key from the dashboard
4. Add both to your `.env` file

## 🚀 Running the Application

### Development Mode
```bash
python main.py
```

### Production Mode
```bash
# Set production environment
export DEBUG=false
export LOG_LEVEL=INFO

# Run with gunicorn (install separately)
pip install gunicorn
gunicorn app.main:app -w 4 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8001
```

The API will be available at `http://localhost:8001`

## 📚 API Documentation

Once running, access the interactive documentation:

- **Swagger UI**: `http://localhost:8001/docs`
- **ReDoc**: `http://localhost:8001/redoc`
- **OpenAPI JSON**: `http://localhost:8001/openapi.json`

### Main Endpoints

#### Chat Endpoint
```http
POST /api/chat
Content-Type: application/json

{
  "message": "What is your return policy?",
  "session_id": "optional-session-id"
}
```

#### Document Ingestion
```http
POST /api/ingest
Content-Type: multipart/form-data

file: <PDF file>
namespace: optional-namespace
```

#### Health Check
```http
GET /api/health
```

## 🧪 Testing

### Run All Tests
```bash
pytest
```

### Run with Coverage
```bash
pytest --cov=app --cov-report=html
```

### Run Specific Test Categories
```bash
# Unit tests only
pytest tests/test_services/

# Integration tests
pytest tests/test_api.py

# End-to-end tests
pytest tests/test_e2e_application.py
```

## 🔧 Configuration

### Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `GOOGLE_API_KEY` | ✅ | - | Google AI API key for Gemini models |
| `PINECONE_API_KEY` | ✅ | - | Pinecone API key |
| `PINECONE_INDEX_NAME` | ✅ | - | Pinecone index name |
| `RAG_NAMESPACE` | ❌ | `prod-v1` | Vector storage namespace |
| `DEBUG` | ❌ | `false` | Enable debug mode |
| `PORT` | ❌ | `8001` | Server port |
| `HOST` | ❌ | `127.0.0.1` | Server host |
| `LOG_LEVEL` | ❌ | `INFO` | Logging level |
| `CHUNK_SIZE` | ❌ | `1000` | Text chunk size for processing |
| `CHUNK_OVERLAP` | ❌ | `150` | Overlap between text chunks |
| `RETRIEVAL_K` | ❌ | `5` | Number of chunks to retrieve |
| `MAX_TOKENS` | ❌ | `1000` | Maximum tokens for LLM responses |
| `TEMPERATURE` | ❌ | `0.1` | LLM temperature (0.0-1.0) |

### Model Configuration

The system uses Google's Gemini models:
- **Embedding**: `gemini-embedding-001` (768 dimensions)
- **LLM**: `gemini-2.5-flash` for response generation

## 🏗️ Architecture

The application follows clean architecture principles:

### Layers
1. **API Layer**: FastAPI endpoints with request/response handling
2. **Service Layer**: Business logic and external service integration
3. **Models Layer**: Pydantic models for data validation
4. **Utils Layer**: Helper functions and utilities
5. **Core Layer**: Configuration, logging, and error handling

### Key Components
- **RAG Service**: Orchestrates retrieval and generation
- **Ingestion Service**: Processes PDF documents into vector storage
- **Pinecone Service**: Manages vector storage operations
- **LLM Service**: Handles Gemini API interactions

## 🔍 Monitoring and Logging

### Health Checks
- Basic health: `GET /health`
- Comprehensive health: `GET /api/health`
- System stats: `GET /api/stats`

### Logging
Structured logging with configurable levels:
```python
# Log levels: DEBUG, INFO, WARNING, ERROR, CRITICAL
LOG_LEVEL=INFO
```

### Rate Limiting
Built-in rate limiting (configurable):
- Default: 100 requests per 60 seconds
- Exempt paths: `/health`, `/docs`, `/openapi.json`

## 🚨 Error Handling

The system provides structured error responses:

```json
{
  "error": "ValidationError",
  "message": "Invalid request format",
  "details": {...},
  "timestamp": "2024-01-01T12:00:00Z"
}
```

Common error types:
- `ValidationError` (400): Invalid request data
- `AuthenticationError` (401): Invalid API keys
- `ExternalServiceError` (502/503): External API failures
- `InternalError` (500): Unexpected server errors

## 🔒 Security

### Best Practices Implemented
- Input validation and sanitization
- Rate limiting per client
- CORS configuration
- Request size limits
- Secure environment variable handling
- No sensitive data in logs

### Production Considerations
- Use HTTPS in production
- Configure CORS origins appropriately
- Set up proper logging and monitoring
- Use secrets management for API keys
- Implement authentication if needed

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Ensure all tests pass
6. Submit a pull request

### Code Style
- Follow PEP 8
- Use type hints
- Add docstrings for public methods
- Maintain test coverage above 80%

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🆘 Troubleshooting

### Common Issues

#### Configuration Errors
```bash
❌ Configuration validation failed: Google API key is required
```
**Solution**: Ensure all required environment variables are set in `.env`

#### Pinecone Connection Issues
```bash
❌ Failed to connect to Pinecone
```
**Solution**: Verify your Pinecone API key and index name

#### Model Access Issues
```bash
❌ Failed to access Gemini model
```
**Solution**: Check your Google API key and ensure Gemini API access

### Getting Help

1. Check the [API documentation](http://localhost:8001/docs)
2. Review the logs for detailed error messages
3. Ensure all environment variables are correctly configured
4. Verify external service connectivity

## 📈 Performance

### Optimization Features
- Async/await for I/O operations
- Connection pooling for external services
- Batch processing for embeddings
- Caching for frequently accessed data

### Monitoring Metrics
- Response time tracking
- Error rate monitoring
- Token usage tracking
- Vector search performance