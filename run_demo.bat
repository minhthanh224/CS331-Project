@echo off
setlocal
cd /d "%~dp0"
echo Starting WSSS Web Demo at http://127.0.0.1:5000 ...
python demo\app.py --host 127.0.0.1 --port 5000 %*
if errorlevel 1 (
  echo.
  echo Server exited with an error.
  pause
)
