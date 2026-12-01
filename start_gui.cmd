@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Please follow README.md to create .venv and install requirements.txt.
  exit /b 1
)
".venv\Scripts\python.exe" "%~dp0ui_tester.py"
exit /b %errorlevel%
