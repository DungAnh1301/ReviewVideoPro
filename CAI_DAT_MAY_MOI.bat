@echo off
chcp 65001 >nul
title ReviewVideo Pro - Cai Dat Tu Dong Cho May Moi
cd /d "%~dp0"

echo ============================================================
echo   REVIEWVIDEO PRO - CAI DAT TU DONG CHO MAY MOI (1-CLICK)
echo ============================================================
echo.

:: 1. Tim Python 3 that (bo qua stub Microsoft Store)
set "PY_CMD="

if exist "%LOCALAPPDATA%\Programs\Python\Python313\python.exe" set "PY_CMD=%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
if not defined PY_CMD if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PY_CMD=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not defined PY_CMD if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" set "PY_CMD=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
if not defined PY_CMD if exist "C:\Program Files\Python313\python.exe" set "PY_CMD=C:\Program Files\Python313\python.exe"
if not defined PY_CMD if exist "C:\Program Files\Python312\python.exe" set "PY_CMD=C:\Program Files\Python312\python.exe"
if not defined PY_CMD if exist "C:\Program Files\Python311\python.exe" set "PY_CMD=C:\Program Files\Python311\python.exe"

if not defined PY_CMD (
    py -3 -c "import sys; print(sys.executable)" > "%TEMP%\rvp_py.txt" 2>nul
    if exist "%TEMP%\rvp_py.txt" (
        set /p PY_CMD=<"%TEMP%\rvp_py.txt"
        del "%TEMP%\rvp_py.txt" >nul 2>&1
    )
)

if defined PY_CMD goto :have_python

echo [1/4] May chua co Python 3 - dang tu dong cai Python 3.12...
where winget >nul 2>&1
if not errorlevel 1 (
    winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
)

if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PY_CMD=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not defined PY_CMD if exist "C:\Program Files\Python312\python.exe" set "PY_CMD=C:\Program Files\Python312\python.exe"

if not defined PY_CMD (
    echo   - Dang tai bo cai Python 3.12 truc tiep tu python.org...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "Invoke-WebRequest -Uri 'https://www.python.org/ftp/python/3.12.8/python-3.12.8-amd64.exe' -OutFile '%TEMP%\py312_setup.exe'"
    if exist "%TEMP%\py312_setup.exe" (
        echo   - Dang cai dat Python 3.12 (vui long cho 30-60 giay)...
        "%TEMP%\py312_setup.exe" /quiet InstallAllUsers=0 PrependPath=1 Include_test=0
        del "%TEMP%\py312_setup.exe" >nul 2>&1
    )
    if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PY_CMD=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
)

if not defined PY_CMD (
    echo.
    echo [LOI] Khong tu cai duoc Python 3.12!
    echo Hay tai tay tai: https://www.python.org/downloads/ (tich Add Python to PATH) roi chay lai.
    pause
    exit /b 1
)

:have_python
echo [1/4] Da tim thay Python: "%PY_CMD%"

:: 2. Tao venv & cai thu vien Python
echo.
echo [2/4] Dang tao moi truong runtime\venv va cai thu vien (mat 1-3 phut lan dau)...
if not exist "runtime\venv\Scripts\python.exe" (
    "%PY_CMD%" -m venv runtime\venv
)
if not exist "runtime\venv\Scripts\python.exe" (
    echo [LOI] Khong tao duoc runtime\venv!
    pause
    exit /b 1
)

"runtime\venv\Scripts\python.exe" -m pip install --upgrade pip
"runtime\venv\Scripts\python.exe" -m pip install -r requirements.txt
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
    echo   - Dang cai FFmpeg qua winget...
    winget install -e --id Gyan.FFmpeg --accept-package-agreements --accept-source-agreements
)
where deno >nul 2>&1
if errorlevel 1 (
    if not exist "bin\deno.exe" (
        echo   - Dang cai Deno qua winget...
        winget install -e --id DenoLand.Deno --accept-package-agreements --accept-source-agreements
    )
)

:: 4. Kiem tra / Cai Node.js & Codex CLI
echo.
echo [4/4] Kiem tra Node.js va Codex CLI (ChatGPT)...
if not exist "C:\Program Files\nodejs\node.exe" (
    where node >nul 2>&1
    if errorlevel 1 (
        echo   - Dang cai Node.js LTS qua winget...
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
pause
exit /b 0
