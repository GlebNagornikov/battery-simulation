@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    echo Python environment missing. See README.md.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m src.launch
if errorlevel 1 pause
