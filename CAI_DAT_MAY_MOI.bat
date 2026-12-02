@echo off
chcp 65001 >nul
title ReviewVideo Pro - Cai Dat Tu Dong Cho May Moi
cd /d "%~dp0"

echo ============================================================
echo   REVIEWVIDEO PRO - CAI DAT TU DONG CHO MAY MOI
echo ============================================================
echo.

:: ============================================================
:: BUOC 1: QUET TOAN BO WINDOWS TIM PYTHON 3 CO SAN
:: ============================================================
echo [1/4] Dang quet toan bo Windows tim Python 3 co san...
call :scan_python
if defined PY_CMD goto :have_python

echo   - Khong tim thay Python 3 tren may. Dang tu dong cai Python 3.12...
where winget >nul 2>&1
if errorlevel 1 goto :download_python_direct

echo   - Dang cai Python 3.12 qua winget...
winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
call :scan_python
if defined PY_CMD goto :have_python

:download_python_direct
echo   - Dang tai bo cai Python 3.12 truc tiep tu python.org...
powershell -NoProfile -ExecutionPolicy Bypass -Command "Invoke-WebRequest -Uri 'https://www.python.org/ftp/python/3.12.8/python-3.12.8-amd64.exe' -OutFile '%TEMP%\py312_setup.exe'"
if not exist "%TEMP%\py312_setup.exe" goto :python_failed

echo   - Dang cai dat Python 3.12, vui long cho 30-60 giay...
"%TEMP%\py312_setup.exe" /quiet InstallAllUsers=0 PrependPath=1 Include_test=0
del "%TEMP%\py312_setup.exe" >nul 2>&1
call :scan_python
if defined PY_CMD goto :have_python

:python_failed
echo.
echo [LOI] Khong tu tim thay hoac cai duoc Python 3.12!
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
echo [2/4] Dang kiem tra moi truong runtime\venv va thu vien...
if exist "runtime\venv\Scripts\python.exe" goto :have_venv

echo   - Dang tao moi truong runtime\venv...
"%PY_CMD%" -m venv runtime\venv
if exist "runtime\venv\Scripts\python.exe" goto :have_venv

echo [LOI] Khong tao duoc runtime\venv!
pause
exit /b 1

:have_venv
echo   - Dang kiem tra / cai cac thu vien thieu trong requirements.txt...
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
if not errorlevel 1 goto :ffmpeg_ok

echo   - Chua co FFmpeg, dang cai qua winget...
winget install -e --id Gyan.FFmpeg --accept-package-agreements --accept-source-agreements
goto :check_deno

:ffmpeg_ok
echo   - FFmpeg da co san, bo qua.

:check_deno
where deno >nul 2>&1
if not errorlevel 1 goto :deno_ok
if exist "bin\deno.exe" goto :deno_ok

echo   - Chua co Deno, dang cai qua winget...
winget install -e --id DenoLand.Deno --accept-package-agreements --accept-source-agreements
goto :step4_node

:deno_ok
echo   - Deno da co san, bo qua.

:: ============================================================
:: BUOC 4: KIEM TRA / CAI NODE.JS VA CODEX CLI
:: ============================================================
:step4_node
echo.
echo [4/4] Kiem tra Node.js va Codex CLI...
if exist "C:\Program Files\nodejs\node.exe" goto :node_ok
where node >nul 2>&1
if not errorlevel 1 goto :node_ok

echo   - Chua co Node.js, dang cai Node.js LTS qua winget...
winget install -e --id OpenJS.NodeJS.LTS --accept-package-agreements --accept-source-agreements
goto :check_codex

:node_ok
echo   - Node.js da co san, bo qua.

:check_codex
set "PATH=C:\Program Files\nodejs;%APPDATA%\npm;%PATH%"
where codex >nul 2>&1
if not errorlevel 1 goto :codex_ok
if not exist "C:\Program Files\nodejs\npm.cmd" goto :done_install

echo   - Chua co Codex CLI, dang cai...
call "C:\Program Files\nodejs\npm.cmd" install -g @openai/codex
goto :done_install

:codex_ok
echo   - Codex CLI da co san, bo qua.

:: ============================================================
:: HOAN TAT
:: ============================================================
:done_install
set "PATH=%LOCALAPPDATA%\Microsoft\WinGet\Links;%USERPROFILE%\.deno\bin;C:\Program Files\nodejs;%APPDATA%\npm;%PATH%"
echo.
echo ============================================================
echo   CAI DAT HOAN TAT! DANG MO REVIEWVIDEO PRO...
echo ============================================================
start "" "%~dp0ReviewVideoPro.exe"
pause
exit /b 0

:: ============================================================
:: HAM QUET TOAN BO WINDOWS TIM PYTHON 3 THAT (REGISTRY + PATH + THU MUC)
:: ============================================================
:scan_python
set "PY_CMD="
if exist "%TEMP%\rvp_py.txt" del "%TEMP%\rvp_py.txt" >nul 2>&1
powershell -NoProfile -ExecutionPolicy Bypass -Command "$cands = New-Object System.Collections.Generic.List[string]; foreach ($rk in @('HKCU:\Software\Python\PythonCore','HKLM:\Software\Python\PythonCore','HKLM:\SOFTWARE\WOW6432Node\Python\PythonCore')) { if (Test-Path $rk) { Get-ChildItem $rk -ErrorAction SilentlyContinue | ForEach-Object { $ip = Join-Path $_.PSPath 'InstallPath'; if (Test-Path $ip) { $p = Get-ItemProperty $ip -ErrorAction SilentlyContinue; if ($p.ExecutablePath) { $cands.Add([string]$p.ExecutablePath) } elseif ($p.'(default)') { $cands.Add((Join-Path ([string]$p.'(default)') 'python.exe')) } } } } }; try { $pyOut = & py -0p 2>$null; foreach ($ln in $pyOut) { if ($ln -match '([A-Za-z]:\\[^\r\n]+python\.exe)') { $cands.Add($Matches[1].Trim()) } } } catch {}; try { $wOut = & where.exe python 2>$null; foreach ($ln in $wOut) { if ($ln -and ($ln -notlike '*\WindowsApps\*')) { $cands.Add($ln.Trim()) } } } catch {}; foreach ($pat in @($env:LOCALAPPDATA+'\Programs\Python\Python*\python.exe', $env:LOCALAPPDATA+'\Python\*\python.exe', $env:LOCALAPPDATA+'\Python\*\*\python.exe', 'C:\Program Files\Python*\python.exe', 'C:\Python*\python.exe', 'D:\Python*\python.exe', $env:USERPROFILE+'\miniconda3\python.exe', $env:USERPROFILE+'\anaconda3\python.exe', 'C:\ProgramData\miniconda3\python.exe', 'C:\ProgramData\anaconda3\python.exe', $env:LOCALAPPDATA+'\Microsoft\WindowsApps\python3.1*.exe')) { Get-Item $pat -ErrorAction SilentlyContinue | ForEach-Object { $cands.Add($_.FullName) } }; $valid = @(); foreach ($c in ($cands | Select-Object -Unique)) { if ($c -and (Test-Path $c)) { try { $v = (& $c -c 'import sys; print(sys.version_info[0], sys.version_info[1])' 2>$null) | Select-Object -First 1; if ($v -match '^3\s+(\d+)$') { $minor = [int]$Matches[1]; $score = if ($minor -eq 12) { 100 } elseif ($minor -eq 11) { 90 } elseif ($minor -eq 13) { 80 } elseif ($minor -eq 10) { 70 } else { $minor }; $valid += [pscustomobject]@{ Path=$c; Score=$score } } } catch {} } }; $best = $valid | Sort-Object Score -Descending | Select-Object -First 1; if ($best) { [System.IO.File]::WriteAllText($env:TEMP + '\rvp_py.txt', $best.Path, [System.Text.UTF8Encoding]::new($false)) }"
if exist "%TEMP%\rvp_py.txt" set /p PY_CMD=<"%TEMP%\rvp_py.txt"
if exist "%TEMP%\rvp_py.txt" del "%TEMP%\rvp_py.txt" >nul 2>&1
if defined PY_CMD if not exist "%PY_CMD%" set "PY_CMD="
exit /b 0
