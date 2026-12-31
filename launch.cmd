@echo off
cd /d "%~dp0"
if exist "%~dp0.venv\Scripts\pythonw.exe" (
  start "" "%~dp0.venv\Scripts\pythonw.exe" -B -X utf8 "%~dp0lens.py"
  exit /b
)
if not exist "%~dp0runtime\pythonw.exe" (
  echo Please see INSTALL.md and set up .venv first.
  pause
  exit /b 1
)
start "" "%~dp0runtime\pythonw.exe" -B -X utf8 "%~dp0lens.py"
