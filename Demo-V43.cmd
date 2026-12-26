@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%CD%\src"
set "STREAMLIT_BROWSER_GATHER_USAGE_STATS=false"
set "OMP_NUM_THREADS=3"
set "MKL_NUM_THREADS=3"
set "PYTHONUTF8=1"
".venv-311\Scripts\python.exe" -m streamlit run "scripts\demo_v43.py" --server.address=127.0.0.1 --server.port=8515 --server.headless=false
if errorlevel 1 pause
endlocal
