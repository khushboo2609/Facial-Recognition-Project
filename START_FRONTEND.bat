@echo off
title FacialIQ Web Page
cd /d "%~dp0frontend"
if not exist node_modules (
  echo Installing web page packages, this takes a minute...
  call npm install
)
call npm run dev
