@echo off
chcp 65001 >nul
title ProductDownloader By Anis
color 0A

cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment .venv was not found in %cd%
    echo Please run Setup.bat first, or create it with: python -m venv .venv
    pause
    exit /b 1
)

".venv\Scripts\python.exe" main.py

echo.
echo ==================================================
pause