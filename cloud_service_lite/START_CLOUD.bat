@echo off
cd /d "%~dp0"
if not exist cloud.env (
  echo Create cloud.env first: copy cloud.env.example cloud.env and set ADMIN_TOKEN.
  pause
  exit /b 1
)
echo FacialIQ cloud (lite) on http://localhost:8080  -  close this window to stop it
"%~dp0..\12_arcface_insightface\arcface_env\Scripts\python.exe" -m uvicorn main:app --host 0.0.0.0 --port 8080
pause
