@echo off
chcp 65001 >nul
title ReviewVideo Pro - Cai Dat Tu Dong Cho May Moi (1-Click)
cd /d "%~dp0"

echo ============================================================
echo   REVIEWVIDEO PRO - CAI DAT TU DONG CHO MAY MOI (1-CLICK)
echo ============================================================
echo.

:: 1. Kiem tra / Cai Python
set "PY_CMD="
where py >nul 2>&1 && (
    py -3.12 --version >nul 2>&1 && set "PY_CMD=py -3.12"
)
if not defined PY_CMD (
    where py >nul 2>&1 && (
        py -3 --version >nul 2>&1 && set "PY_CMD=py -3"
    )
)
if not defined PY_CMD (
    where python >nul 2>&1 && (
        python --version 2>&1 | findstr /R "Python 3\." >nul && set "PY_CMD=python"
    )
)
if not defined PY_CMD (
    echo [1/4] May chua co Python - dang tu dong cai Python 3.12 qua winget...
    winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
    set "PATH=%LOCALAPPDATA%\Programs\Python\Python312;%LOCALAPPDATA%\Programs\Python\Python312\Scripts;%PATH%"
    if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" (
        set "PY_CMD=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
    ) else (
        echo.
        echo [LOI] Khong tu cai duoc Python. Hay tai Python 3.12 tai https://www.python.org/downloads/
        echo (Nho tich o "Add Python to PATH") roi chay lai file nay!
        pause
        exit /b 1
    )
)
echo [1/4] Da co Python: %PY_CMD%

:: 2. Tao venv & cai thu vien Python
echo.
echo [2/4] Dang tao moi truong runtime\venv va cai thu vien (mat 1-3 phut lan dau)...
if not exist "runtime\venv\Scripts\python.exe" (
    %PY_CMD% -m venv runtime\venv
)
runtime\venv\Scripts\python.exe -m pip install --upgrade pip
runtime\venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo [LOI] Cai thu vien Python that bai! Kiem tra lai mang Internet roi chay lai.
    pause
    exit /b 1
)

:: 3. Kiem tra / Cai FFmpeg & Deno
echo.
echo [3/4] Kiem tra FFmpeg va Deno...
where ffmpeg >nul 2>&1
if errorlevel 1 (
    echo   - Dang tu dong cai FFmpeg qua winget...
    winget install -e --id Gyan.FFmpeg --accept-package-agreements --accept-source-agreements
)
where deno >nul 2>&1
if errorlevel 1 (
    if not exist "bin\deno.exe" (
        echo   - Dang tu dong cai Deno qua winget...
        winget install -e --id DenoLand.Deno --accept-package-agreements --accept-source-agreements
    )
)

:: 4. Kiem tra / Cai Node.js & Codex CLI
echo.
echo [4/4] Kiem tra Node.js va Codex CLI (ChatGPT)...
where node >nul 2>&1
if errorlevel 1 (
    if not exist "C:\Program Files\nodejs\node.exe" (
        echo   - Dang tu dong cai Node.js LTS qua winget...
        winget install -e --id OpenJS.NodeJS.LTS --accept-package-agreements --accept-source-agreements
    )
)
set "PATH=C:\Program Files\nodejs;%APPDATA%\npm;%PATH%"
where codex >nul 2>&1
if errorlevel 1 (
    if exist "C:\Program Files\nodejs\npm.cmd" (
        echo   - Dang cai Codex CLI (@openai/codex)...
        call "C:\Program Files\nodejs\npm.cmd" install -g @openai/codex
    )
)

echo.
echo ============================================================
echo   CAI DAT HOAN TAT! DANG MO REVIEWVIDEO PRO...
echo ============================================================
start "" "%~dp0ReviewVideoPro.exe"
timeout /t 3 >nul
exit /b 0
