@echo off
title FacialIQ Backend
cd /d "%~dp0"
call arcface_env\Scripts\activate.bat
python -m uvicorn app.main:app --reload
