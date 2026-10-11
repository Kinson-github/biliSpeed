@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================
echo   BiliSpeed - Installing dependencies
echo ============================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python not found in PATH.
    echo Please install Python 3.10+ from https://www.python.org/downloads/
    echo and make sure "Add Python to PATH" is checked.
    pause
    exit /b 1
)

python -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo [ERROR] pip install failed. See messages above.
    pause
    exit /b 1
)

if not exist ".env" (
    if exist ".env.example" (
        copy ".env.example" ".env" >nul
        echo.
        echo [!] Created .env from template.
        echo     Opening .env in Notepad - please paste your OPENAI_API_KEY and save.
        notepad .env
    )
)

echo.
echo ============================================
echo   Done. Double-click start.bat to launch.
echo ============================================
pause
