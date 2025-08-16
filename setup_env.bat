@echo off
echo Setting up SmartBudgetor RAG Chatbot environment...
echo.

REM Check if Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.8+ and add it to your PATH
    pause
    exit /b 1
)

echo ✓ Python is available
python --version

REM Check if virtual environment exists
if not exist "venv" (
    echo Creating virtual environment...
    python -m venv venv
    if errorlevel 1 (
        echo ERROR: Failed to create virtual environment
        pause
        exit /b 1
    )
    echo ✓ Virtual environment created
) else (
    echo ✓ Virtual environment already exists
)

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate.bat
if errorlevel 1 (
    echo ERROR: Failed to activate virtual environment
    pause
    exit /b 1
)

echo ✓ Virtual environment activated

REM Upgrade pip first
echo Upgrading pip...
python -m pip install --upgrade pip
if errorlevel 1 (
    echo WARNING: Failed to upgrade pip, continuing anyway...
)

REM Install requirements
echo Installing dependencies...
pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: Failed to install requirements
    echo.
    echo Trying to install dependencies one by one...
    echo.
    
    REM Try installing core dependencies first
    echo Installing FastAPI...
    pip install fastapi==0.104.1
    
    echo Installing Uvicorn...
    pip install "uvicorn[standard]==0.24.0"
    
    echo Installing Pydantic...
    pip install "pydantic[email]==2.5.0"
    pip install pydantic-settings==2.1.0
    
    echo Installing Google AI...
    pip install google-generativeai==0.3.2
    
    echo Installing Pinecone...
    pip install pinecone-client==2.2.4
    
    echo Installing PDF processing...
    pip install pypdf==3.17.1
    
    echo Installing other dependencies...
    pip install httpx==0.25.2
    pip install python-multipart==0.0.6
    pip install python-dotenv==1.0.0
    pip install aiofiles==23.2.1
    
    echo Installing LangChain (this might take a while)...
    pip install langchain==0.1.0
    pip install langchain-community==0.0.10
    pip install langchain-text-splitters==0.0.1
    
    echo Installing development dependencies...
    pip install pytest==7.4.3
    pip install pytest-asyncio==0.21.1
    pip install pytest-mock==3.12.0
    pip install pytest-cov==4.1.0
)

echo.
echo ✓ Dependencies installed successfully!
echo.

REM Create .env file if it doesn't exist
if not exist ".env" (
    echo Creating .env file from template...
    copy .env.example .env
    echo ✓ Created .env file - please edit it with your API keys
    echo.
    echo IMPORTANT: You need to add your API keys to the .env file:
    echo - GOOGLE_API_KEY: Get from https://makersuite.google.com/app/apikey
    echo - PINECONE_API_KEY: Get from https://www.pinecone.io/
    echo - PINECONE_INDEX_NAME: Your Pinecone index name
) else (
    echo ✓ .env file already exists
)

echo.
echo Setup complete! To run the application:
echo 1. Edit .env file with your API keys
echo 2. Run: python main.py
echo.
echo To activate the environment in the future, run:
echo venv\Scripts\activate
echo.
pause