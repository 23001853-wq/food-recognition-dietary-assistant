@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%CD%\src"
set "PYTHONUTF8=1"
set "OMP_NUM_THREADS=3"
".venv-311\Scripts\python.exe" "scripts\run_web_v43.py"
if errorlevel 1 pause
endlocal
