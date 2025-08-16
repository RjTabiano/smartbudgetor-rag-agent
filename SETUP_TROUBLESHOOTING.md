# Setup Troubleshooting Guide

## Quick Setup (Windows)

### Option 1: Automated Setup
Run one of these scripts:
```bash
# Command Prompt
setup_env.bat

# PowerShell (recommended)
.\setup_env.ps1
```

### Option 2: Manual Setup
```bash
# 1. Activate your existing venv
venv\Scripts\activate

# 2. Upgrade pip first
python -m pip install --upgrade pip

# 3. Try minimal requirements first
pip install -r requirements-minimal.txt

# 4. If that works, try full requirements
pip install -r requirements.txt
```

## Common Issues and Solutions

### Issue 1: "pip install -r requirements.txt" fails

**Solution A: Use minimal requirements**
```bash
pip install -r requirements-minimal.txt
```

**Solution B: Install dependencies individually**
```bash
# Core dependencies first
pip install fastapi uvicorn pydantic pydantic-settings
pip install google-generativeai pinecone-client
pip install pypdf httpx python-multipart python-dotenv aiofiles
pip install pytest pytest-asyncio

# Skip LangChain if it causes issues (optional for basic functionality)
# pip install langchain langchain-community langchain-text-splitters
```

### Issue 2: PowerShell execution policy error

**Solution:**
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### Issue 3: Python not found

**Solution:**
1. Install Python 3.8+ from https://python.org
2. Make sure "Add Python to PATH" is checked during installation
3. Restart your terminal/command prompt

### Issue 4: Virtual environment activation fails

**Solution:**
```bash
# Delete and recreate venv
rmdir /s venv
python -m venv venv
venv\Scripts\activate
```

### Issue 5: Specific package installation fails

**Common problematic packages and alternatives:**

**LangChain issues:**
```bash
# Skip LangChain for now - it's optional for basic functionality
# The app will work without it for testing
```

**Pinecone issues:**
```bash
# Try older version
pip install pinecone-client==2.2.0
```

**Google AI issues:**
```bash
# Try without version constraint
pip install google-generativeai
```

## Minimal Working Setup

If you just want to test the application quickly:

```bash
# Activate venv
venv\Scripts\activate

# Install only essential packages
pip install fastapi uvicorn pydantic pydantic-settings python-dotenv

# Create .env file
copy .env.example .env

# Edit .env with dummy values for testing:
# GOOGLE_API_KEY=test-key
# PINECONE_API_KEY=test-key  
# PINECONE_INDEX_NAME=test-index

# Test the app
python main.py
```

## Verification Steps

After setup, verify everything works:

```bash
# 1. Check Python and packages
python -c "import fastapi, uvicorn, pydantic; print('✓ Core packages installed')"

# 2. Check configuration
python -c "from main import validate_startup_requirements; validate_startup_requirements()"

# 3. Test app creation
python -c "from app.main import app; print('✓ App created successfully')"

# 4. Run the application
python main.py
```

## Getting API Keys

### Google AI API Key
1. Go to https://makersuite.google.com/app/apikey
2. Click "Create API Key"
3. Copy the key to your .env file

### Pinecone Setup
1. Sign up at https://www.pinecone.io/
2. Create a new index:
   - Name: `ecommerce-rag-index`
   - Dimensions: `768`
   - Metric: `cosine`
3. Get your API key from the dashboard
4. Add both to your .env file

## Testing Without External Services

For development/testing without real API keys:

```bash
# The app includes test fallbacks, so you can run:
python main.py

# It will use test configuration and still start up
# You won't be able to use chat/ingest features, but you can test:
# - http://localhost:8001/docs (API documentation)
# - http://localhost:8001/health (health check)
# - http://localhost:8001/ (basic info)
```

## Need Help?

If you're still having issues:

1. Check the error message carefully
2. Try the minimal setup first
3. Make sure you're in the activated virtual environment
4. Check that Python 3.8+ is installed
5. Try installing packages one by one to identify the problematic one