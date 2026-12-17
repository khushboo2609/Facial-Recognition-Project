@echo off
title FacialIQ test branch B (next to your real branch)
cd /d "%~dp0"
if not exist arcface_env\Scripts\python.exe (
  echo Cannot find arcface_env\Scripts\python.exe in this folder.
  pause
  exit /b 1
)
echo Start your cloud and your real branch the normal way first.
echo This starts only Test Branch B, with its own database and photos folder.
arcface_env\Scripts\python.exe tools\two_branches.py --real-plus-b
pause
