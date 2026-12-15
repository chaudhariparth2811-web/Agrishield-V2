@echo off
setlocal
title AgriShield v2.0 - Multi-Crop & Multi-Disease AI Detection System
cd /d "%~dp0"

echo ============================================================
echo   AgriShield v2.0: Multi-Crop Disease AI Detection System
echo   Starting local 100%% offline-ready Streamlit server...
echo ============================================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found at "%~dp0.venv\Scripts\python.exe".
    echo Create it with: python -m venv .venv
    echo Then install:  .venv\Scripts\python.exe -m pip install -r requirements.txt
    pause
    exit /b 1
)

if not exist "app.py" (
    echo [ERROR] app.py not found in "%~dp0".
    pause
    exit /b 1
)

set "TF_CPP_MIN_LOG_LEVEL=2"
set "STREAMLIT_BROWSER_GATHER_USAGE_STATS=false"

echo Launching AgriShield v2.0 web interface...
echo Your default browser will open automatically once TensorFlow finishes loading.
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
