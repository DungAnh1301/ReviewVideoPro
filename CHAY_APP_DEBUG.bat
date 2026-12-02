@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONUTF8=1"
if exist "runtime\venv\Scripts\python.exe" (
    "runtime\venv\Scripts\python.exe" app_gui.py
) else (
    python app_gui.py
)
if errorlevel 1 (
    echo.
    echo [LOI] App bi dong dot ngot! Xem dong loi o tren.
    pause
)
