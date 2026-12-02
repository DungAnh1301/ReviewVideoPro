@echo off
chcp 65001 >nul
title ReviewVideo Pro - Cai Dat Tu Dong Cho May Moi
cd /d "%~dp0"

echo ============================================================
echo   REVIEWVIDEO PRO - CAI DAT TU DONG CHO MAY MOI
echo ============================================================
echo.

:: ============================================================
:: BUOC 1: TIM HOAC CAI DAT PYTHON 3.12
:: ============================================================
set "PY_CMD="

if exist "%LOCALAPPDATA%\Programs\Python\Python313\python.exe" set "PY_CMD=%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
if not defined PY_CMD if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PY_CMD=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not defined PY_CMD if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" set "PY_CMD=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
if not defined PY_CMD if exist "C:\Program Files\Python313\python.exe" set "PY_CMD=C:\Program Files\Python313\python.exe"
if not defined PY_CMD if exist "C:\Program Files\Python312\python.exe" set "PY_CMD=C:\Program Files\Python312\python.exe"
if not defined PY_CMD if exist "C:\Program Files\Python311\python.exe" set "PY_CMD=C:\Program Files\Python311\python.exe"

if defined PY_CMD goto :have_python

py -3 -c "import sys; print(sys.executable)" > "%TEMP%\rvp_py.txt" 2>nul
if exist "%TEMP%\rvp_py.txt" set /p PY_CMD=<"%TEMP%\rvp_py.txt"
if exist "%TEMP%\rvp_py.txt" del "%TEMP%\rvp_py.txt" >nul 2>&1
if defined PY_CMD if exist "%PY_CMD%" goto :have_python
set "PY_CMD="

echo [1/4] May chua co Python 3 - dang tu dong cai Python 3.12...
where winget >nul 2>&1
if errorlevel 1 goto :download_python_direct

echo   - Dang cai Python 3.12 qua winget...
winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PY_CMD=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not defined PY_CMD if exist "C:\Program Files\Python312\python.exe" set "PY_CMD=C:\Program Files\Python312\python.exe"
if defined PY_CMD goto :have_python

:download_python_direct
echo   - Dang tai bo cai Python 3.12 truc tiep tu python.org...
powershell -NoProfile -ExecutionPolicy Bypass -Command "Invoke-WebRequest -Uri 'https://www.python.org/ftp/python/3.12.8/python-3.12.8-amd64.exe' -OutFile '%TEMP%\py312_setup.exe'"
if not exist "%TEMP%\py312_setup.exe" goto :python_failed

echo   - Dang cai dat Python 3.12, vui long cho 30-60 giay...
"%TEMP%\py312_setup.exe" /quiet InstallAllUsers=0 PrependPath=1 Include_test=0
del "%TEMP%\py312_setup.exe" >nul 2>&1

if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PY_CMD=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not defined PY_CMD if exist "C:\Program Files\Python312\python.exe" set "PY_CMD=C:\Program Files\Python312\python.exe"
if defined PY_CMD goto :have_python

:python_failed
echo.
echo [LOI] Khong tu cai duoc Python 3.12!
echo Hay tai tay tai: https://www.python.org/downloads/
echo Nho tich o "Add python.exe to PATH" roi chay lai file nay.
pause
exit /b 1

:have_python
echo [1/4] Da tim thay Python: "%PY_CMD%"

:: ============================================================
:: BUOC 2: TAO VENV VA CAI THU VIEN PYTHON
:: ============================================================
echo.
echo [2/4] Dang tao moi truong runtime\venv va cai thu vien - mat 1-3 phut lan dau...
if exist "runtime\venv\Scripts\python.exe" goto :have_venv

"%PY_CMD%" -m venv runtime\venv
if exist "runtime\venv\Scripts\python.exe" goto :have_venv

echo [LOI] Khong tao duoc runtime\venv!
pause
exit /b 1

:have_venv
"runtime\venv\Scripts\python.exe" -m pip install --upgrade pip
"runtime\venv\Scripts\python.exe" -m pip install -r requirements.txt
if not errorlevel 1 goto :step3_tools

echo.
echo [LOI] Cai thu vien Python that bai! Kiem tra mang Internet roi chay lai.
pause
exit /b 1

:: ============================================================
:: BUOC 3: KIEM TRA / CAI FFMPEG VA DENO
:: ============================================================
:step3_tools
echo.
echo [3/4] Kiem tra FFmpeg va Deno...
where ffmpeg >nul 2>&1
if not errorlevel 1 goto :check_deno

echo   - Dang cai FFmpeg qua winget...
winget install -e --id Gyan.FFmpeg --accept-package-agreements --accept-source-agreements

:check_deno
where deno >nul 2>&1
if not errorlevel 1 goto :step4_node
if exist "bin\deno.exe" goto :step4_node

echo   - Dang cai Deno qua winget...
winget install -e --id DenoLand.Deno --accept-package-agreements --accept-source-agreements

:: ============================================================
:: BUOC 4: KIEM TRA / CAI NODE.JS VA CODEX CLI
:: ============================================================
:step4_node
echo.
echo [4/4] Kiem tra Node.js va Codex CLI...
if exist "C:\Program Files\nodejs\node.exe" goto :check_codex
where node >nul 2>&1
if not errorlevel 1 goto :check_codex

echo   - Dang cai Node.js LTS qua winget...
winget install -e --id OpenJS.NodeJS.LTS --accept-package-agreements --accept-source-agreements

:check_codex
set "PATH=C:\Program Files\nodejs;%APPDATA%\npm;%PATH%"
where codex >nul 2>&1
if not errorlevel 1 goto :done_install
if not exist "C:\Program Files\nodejs\npm.cmd" goto :done_install

echo   - Dang cai Codex CLI...
call "C:\Program Files\nodejs\npm.cmd" install -g @openai/codex

:: ============================================================
:: HOAN TAT
:: ============================================================
:done_install
echo.
echo ============================================================
echo   CAI DAT HOAN TAT! DANG MO REVIEWVIDEO PRO...
echo ============================================================
start "" "%~dp0ReviewVideoPro.exe"
pause
exit /b 0
