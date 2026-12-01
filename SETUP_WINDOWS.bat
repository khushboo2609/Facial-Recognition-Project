@echo off
title FacialIQ Setup
cd /d "%~dp0"
echo.
echo === FacialIQ setup (run once) ===
where python >nul 2>nul
if errorlevel 1 (
  echo Python was not found. Install Python 3.11 from https://www.python.org/downloads/
  echo and tick "Add python.exe to PATH" during the install. Then run this again.
  pause
  exit /b 1
)
if not exist arcface_env (
  echo Creating the Python environment...
  python -m venv arcface_env
)
call arcface_env\Scripts\activate.bat
python -m pip install --upgrade pip
if exist requirements.lock.txt (
  echo Installing the exact package versions from requirements.lock.txt ...
  pip install -r requirements.lock.txt
) else (
  echo Installing packages from requirements.txt ...
  pip install -r requirements.txt
)
where npm >nul 2>nul
if errorlevel 1 (
  echo Node.js was not found. Install Node.js 20 LTS from https://nodejs.org and run this again.
) else (
  echo Installing the web page packages...
  pushd frontend
  call npm install
  popd
)
echo.
echo === Checking this computer ===
python tools\check_setup.py
echo.
echo When it says READY: double-click START_BACKEND.bat, then START_FRONTEND.bat,
echo and open http://localhost:5173 in the browser.
pause
