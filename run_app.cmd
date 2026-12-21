@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Creating the Python environment...
    py -3.12 -m venv .venv
    if errorlevel 1 (
        echo Please install Python 3.12 and run this file again.
        pause
        exit /b 1
    )
)
".venv\Scripts\python.exe" -c "import flask, joblib, sklearn, pandas, numpy" >nul 2>&1
if errorlevel 1 (
    echo Installing project dependencies...
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        pause
        exit /b 1
    )
)
if not exist "results\model.joblib" (
    echo Training and evaluating the model...
    ".venv\Scripts\python.exe" train.py
    if errorlevel 1 (
        pause
        exit /b 1
    )
)
".venv\Scripts\python.exe" app.py
if errorlevel 1 pause
