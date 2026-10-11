@echo off
chcp 65001 >nul
cd /d "%~dp0"

title BiliSpeed Server

if not exist ".env" (
    echo [ERROR] .env file not found.
    echo Please run install.bat first, or copy .env.example to .env and fill in OPENAI_API_KEY.
    pause
    exit /b 1
)

REM Local GPU speech-to-text (optional). Starts the WSL service if it was set up;
REM BiliSpeed falls back to OpenAI Whisper when it is not running.
wsl -e bash -c "test -d ~/bilispeed-asr" >nul 2>nul
if not errorlevel 1 (
    echo Starting local ASR service in WSL...
    start "" /b wsl --cd "%~dp0." -e bash asr_server/run_wsl.sh
)

REM Open browser after a short delay so the server has time to bind port 8000.
start "" /b cmd /c "timeout /t 3 >nul && start http://localhost:8000"

echo ============================================
echo   BiliSpeed running on http://localhost:8000
echo   Close this window to stop the server.
echo ============================================
echo.

python main.py

echo.
echo Server stopped.
pause
