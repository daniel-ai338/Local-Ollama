@echo off
setlocal
cd /d "%~dp0"

if not exist "backend\.venv\Scripts\python.exe" (
    echo Missing backend Python venv at backend\.venv
    echo From the backend folder run:
    echo   python -m venv .venv
    echo   .venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)

if not exist "frontend\node_modules\" (
    echo frontend\node_modules not found. Run once: cd frontend ^&^& npm install
    pause
    exit /b 1
)

echo Starting API on http://127.0.0.1:8080 ...
start "RAG API" /D "%~dp0backend" cmd /k "call .venv\Scripts\activate.bat && uvicorn app.main:app --host 127.0.0.1 --port 8080 --reload"

timeout /t 2 /nobreak >nul

echo Starting UI ^(Vite^) ...
start "RAG UI" /D "%~dp0frontend" cmd /k "npm run dev"

echo.
echo Two windows opened: RAG API and RAG UI. Close them to stop the servers.
pause
