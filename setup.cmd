@echo off
setlocal
cd /d "%~dp0" || exit /b 1
chcp 65001 >nul
set "PYTHONUTF8=1"
set "CHECK=import sys; sys.exit(sys.version_info[:2] != (3,12) or sys.maxsize < 2**32)"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -I -c "%CHECK%" >nul 2>&1
    if not errorlevel 1 goto existing
)
py -3.12 -I -c "%CHECK%" >nul 2>&1
if not errorlevel 1 goto launcher
set "PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if exist "%PY%" (
    "%PY%" -I -c "%CHECK%" >nul 2>&1
    if not errorlevel 1 goto found
)
for /f "delims=" %%P in ('where.exe python.exe 2^>nul ^| findstr.exe /i /v /c:"WindowsApps"') do (
    "%%P" -I -c "%CHECK%" >nul 2>&1
    if not errorlevel 1 (
        set "PY=%%P"
        goto found
    )
)
echo Python 3.12 64비트를 찾지 못했습니다. INSTALL.md의 2단계를 확인하세요.
echo https://www.python.org/downloads/release/python-31210/
pause
exit /b 1
:existing
set "PY=.venv\Scripts\python.exe"
:found
"%PY%" -B -X utf8 install\setup_windows.py
goto done
:launcher
py -3.12 -B -X utf8 install\setup_windows.py
:done
set "RESULT=%errorlevel%"
pause
exit /b %RESULT%
