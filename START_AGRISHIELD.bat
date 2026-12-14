@echo off
setlocal
title AgriShield - Early Blight Detection in Crops
cd /d "%~dp0"

echo ============================================================
echo   AgriShield: Early Blight Detection in Crops
echo   Starting local offline-ready Streamlit server...
echo ============================================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found at "%~dp0.venv\Scripts\python.exe".
    echo Please create the virtual environment and install requirements.txt first.
    pause
    exit /b 1
)

if not exist "app.py" (
    echo [ERROR] app.py not found in "%~dp0".
    pause
    exit /b 1
)

set "TF_CPP_MIN_LOG_LEVEL=2"

echo Launching AgriShield web interface...
echo Your default web browser will open automatically once TensorFlow finishes loading.
echo Keep this window open while using the app. Press Ctrl+C to stop the server.
echo.

".venv\Scripts\python.exe" -m streamlit run app.py --server.headless false --browser.gatherUsageStats false

if errorlevel 1 (
    echo.
    echo [ERROR] AgriShield stopped with an error. See details above.
    pause
    exit /b 1
)

endlocal
