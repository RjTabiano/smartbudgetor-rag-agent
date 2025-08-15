# SmartBudgetor RAG Chatbot Backend (Ongoing)

A FastAPI-based RAG (Retrieval-Augmented Generation) chatbot backend for SmartBudgetor.

## Project Structure

```
├── app/
│   ├── api/          # FastAPI endpoints
│   ├── core/         # Configuration and logging
│   ├── models/       # Pydantic models
│   ├── services/     # Business logic
│   └── utils/        # Helper functions
├── tests/            # Test suite
├── main.py           # Application entry point
├── requirements.txt  # Python dependencies
└── .env.example      # Environment variables template
```

## Setup

1. **Clone the repository and install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   ```bash
   cp .env.example .env
   # Edit .env with your API keys and configuration
   ```

3. **Required environment variables:**
   - `GOOGLE_API_KEY`: Your Google AI API key
   - `PINECONE_API_KEY`: Your Pinecone API key
   - `PINECONE_INDEX_NAME`: Name of your Pinecone index

## Running the Application

```bash
python main.py
```

The API will be available at `http://localhost:8000`

## API Documentation

Once running, visit:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## Development

This project follows clean architecture principles with clear separation of concerns across different layers.

## Next Steps

This is the initial project structure. Additional features will be implemented in subsequent tasks:
- Data models and validation
- PDF processing utilities
- Vector storage integration
- RAG service implementation
- API endpoints