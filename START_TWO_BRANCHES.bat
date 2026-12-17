@echo off
title FacialIQ two-branch test
cd /d "%~dp0"
if not exist arcface_env\Scripts\python.exe (
  echo Cannot find arcface_env\Scripts\python.exe in this folder.
  pause
  exit /b 1
)
echo Starting a test cloud and two branches (A and B). Your real data is not touched.
arcface_env\Scripts\python.exe tools\two_branches.py
pause
