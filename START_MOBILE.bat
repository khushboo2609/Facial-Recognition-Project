@echo off
title FacialIQ phone and tablet site
cd /d "%~dp0"
if not exist arcface_env\Scripts\python.exe (
  echo Cannot find arcface_env\Scripts\python.exe in this folder.
  pause
  exit /b 1
)
arcface_env\Scripts\python.exe tools\mobile_site.py %*
pause
