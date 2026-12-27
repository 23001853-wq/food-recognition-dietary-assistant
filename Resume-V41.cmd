@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%CD%\src"
set "PYTHONUTF8=1"
".venv-311\Scripts\python.exe" scripts\automatic_v41.py
if errorlevel 1 pause
endlocal

