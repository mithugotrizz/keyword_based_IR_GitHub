@echo off
setlocal enabledelayedexpansion

REM Navigate to the project root directory
cd /d "%~dp0"

echo ========================================================
echo       Smart Notes Search Engine - Windows Launcher
echo ========================================================
echo.

REM 1. Check if Python is installed and available in PATH
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not added to your system PATH.
    echo Please install Python 3.10+ from https://www.python.org/
    echo Remember to check "Add Python to PATH" during installation.
    echo.
    pause
    exit /b 1
)

echo [OK] Python detected:
python --version
echo.

REM 2. Create virtual environment if it does not exist
if not exist "venv\Scripts\activate.bat" (
    echo [INFO] Virtual environment not found. Creating 'venv'...
    python -m venv venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        echo Please ensure virtualenv / venv module is available in your Python installation.
        echo.
        pause
        exit /b 1
    )
    echo [OK] Virtual environment created successfully.
    echo.
)

REM 3. Activate the virtual environment
call venv\Scripts\activate.bat
if errorlevel 1 (
    echo [ERROR] Failed to activate virtual environment.
    pause
    exit /b 1
)

REM 4. Check if required packages are installed, install if missing
python -c "import flask, pytest, fitz" >nul 2>&1
if errorlevel 1 (
    echo [INFO] Installing required dependencies from requirements.txt...
    pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Failed to install dependencies.
        echo Please check your internet connection or pip configuration.
        echo.
        pause
        exit /b 1
    )
    echo [OK] Dependencies installed successfully.
    echo.
) else (
    echo [OK] Dependencies already satisfied. Skipping install.
    echo.
)

REM 5. Display banner and start the Flask application
echo ========================================================
echo  Smart Notes Search Engine is running!
echo  Open your web browser and navigate to:
echo.
echo       http://127.0.0.1:5000
echo.
echo  Press Ctrl+C in this terminal window to stop the server.
echo ========================================================
echo.

python app.py

if errorlevel 1 (
    echo.
    echo [NOTICE] Application process exited with code %errorlevel%.
)

echo.
pause
