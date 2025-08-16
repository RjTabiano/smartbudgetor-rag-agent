# SmartBudgetor RAG Chatbot Environment Setup Script
Write-Host "Setting up SmartBudgetor RAG Chatbot environment..." -ForegroundColor Green
Write-Host ""

# Check if Python is available
try {
    $pythonVersion = python --version 2>&1
    Write-Host "✓ Python is available: $pythonVersion" -ForegroundColor Green
} catch {
    Write-Host "❌ ERROR: Python is not installed or not in PATH" -ForegroundColor Red
    Write-Host "Please install Python 3.8+ and add it to your PATH" -ForegroundColor Yellow
    Read-Host "Press Enter to exit"
    exit 1
}

# Check if virtual environment exists
if (-not (Test-Path "venv")) {
    Write-Host "Creating virtual environment..." -ForegroundColor Yellow
    python -m venv venv
    if ($LASTEXITCODE -ne 0) {
        Write-Host "❌ ERROR: Failed to create virtual environment" -ForegroundColor Red
        Read-Host "Press Enter to exit"
        exit 1
    }
    Write-Host "✓ Virtual environment created" -ForegroundColor Green
} else {
    Write-Host "✓ Virtual environment already exists" -ForegroundColor Green
}

# Activate virtual environment
Write-Host "Activating virtual environment..." -ForegroundColor Yellow
& "venv\Scripts\Activate.ps1"
if ($LASTEXITCODE -ne 0) {
    Write-Host "❌ ERROR: Failed to activate virtual environment" -ForegroundColor Red
    Write-Host "You may need to run: Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser" -ForegroundColor Yellow
    Read-Host "Press Enter to exit"
    exit 1
}

Write-Host "✓ Virtual environment activated" -ForegroundColor Green

# Upgrade pip first
Write-Host "Upgrading pip..." -ForegroundColor Yellow
python -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) {
    Write-Host "⚠️ WARNING: Failed to upgrade pip, continuing anyway..." -ForegroundColor Yellow
}

# Install requirements
Write-Host "Installing dependencies..." -ForegroundColor Yellow
pip install -r requirements.txt

if ($LASTEXITCODE -ne 0) {
    Write-Host "❌ ERROR: Failed to install requirements" -ForegroundColor Red
    Write-Host ""
    Write-Host "Trying to install dependencies one by one..." -ForegroundColor Yellow
    Write-Host ""
    
    # Core dependencies
    $dependencies = @(
        "fastapi==0.104.1",
        "uvicorn[standard]==0.24.0",
        "pydantic[email]==2.5.0",
        "pydantic-settings==2.1.0",
        "google-generativeai==0.3.2",
        "pinecone-client==2.2.4",
        "pypdf==3.17.1",
        "httpx==0.25.2",
        "python-multipart==0.0.6",
        "python-dotenv==1.0.0",
        "aiofiles==23.2.1",
        "langchain==0.1.0",
        "langchain-community==0.0.10",
        "langchain-text-splitters==0.0.1",
        "pytest==7.4.3",
        "pytest-asyncio==0.21.1",
        "pytest-mock==3.12.0",
        "pytest-cov==4.1.0"
    )
    
    foreach ($dep in $dependencies) {
        Write-Host "Installing $dep..." -ForegroundColor Cyan
        pip install $dep
        if ($LASTEXITCODE -eq 0) {
            Write-Host "✓ Installed $dep" -ForegroundColor Green
        } else {
            Write-Host "❌ Failed to install $dep" -ForegroundColor Red
        }
    }
}

Write-Host ""
Write-Host "✓ Dependencies installed successfully!" -ForegroundColor Green
Write-Host ""

# Create .env file if it doesn't exist
if (-not (Test-Path ".env")) {
    Write-Host "Creating .env file from template..." -ForegroundColor Yellow
    Copy-Item ".env.example" ".env"
    Write-Host "✓ Created .env file - please edit it with your API keys" -ForegroundColor Green
    Write-Host ""
    Write-Host "IMPORTANT: You need to add your API keys to the .env file:" -ForegroundColor Yellow
    Write-Host "- GOOGLE_API_KEY: Get from https://makersuite.google.com/app/apikey" -ForegroundColor Cyan
    Write-Host "- PINECONE_API_KEY: Get from https://www.pinecone.io/" -ForegroundColor Cyan
    Write-Host "- PINECONE_INDEX_NAME: Your Pinecone index name" -ForegroundColor Cyan
} else {
    Write-Host "✓ .env file already exists" -ForegroundColor Green
}

Write-Host ""
Write-Host "Setup complete! To run the application:" -ForegroundColor Green
Write-Host "1. Edit .env file with your API keys" -ForegroundColor Cyan
Write-Host "2. Run: python main.py" -ForegroundColor Cyan
Write-Host ""
Write-Host "To activate the environment in the future, run:" -ForegroundColor Yellow
Write-Host "venv\Scripts\Activate.ps1" -ForegroundColor Cyan
Write-Host ""
Read-Host "Press Enter to continue"