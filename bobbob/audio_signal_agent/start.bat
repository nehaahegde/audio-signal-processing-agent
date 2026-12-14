@echo off
title Audio Signal Processing Assistant Agent
echo.
echo ============================================================
echo   Audio Signal Processing Assistant Agent
echo   Powered by IBM WatsonX AI
echo ============================================================
echo.

REM Check Python
where python >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Python is not installed or not in PATH.
    pause
    exit /b 1
)

REM Install dependencies
echo [1/3] Installing dependencies...
pip install -r requirements.txt --quiet
echo       Done.

echo.
echo [2/3] Launching Streamlit UI on http://localhost:8501
echo       (Press Ctrl+C to stop)
echo.
echo [3/3] Also starting Flask API on http://localhost:5000
echo.

REM Start Flask in background
start "Flask API" /MIN python app.py

REM Start Streamlit in foreground
python -m streamlit run streamlit_app.py ^
    --server.port 8501 ^
    --server.address 0.0.0.0 ^
    --server.headless true ^
    --theme.base dark ^
    --theme.primaryColor "#00d4ff" ^
    --theme.backgroundColor "#0d0d1a" ^
    --theme.secondaryBackgroundColor "#1a1a2e" ^
    --theme.textColor "#e0e0f0"

pause
