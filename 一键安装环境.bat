@echo off
title CareerSync Setup
chcp 936 >nul

echo ======================================================
echo   CareerSync - One-Click Environment Setup
echo ======================================================
echo.
echo [1/3] Checking Python...
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python not found! Install Python first.
    pause
    exit
)

echo [2/3] Installing dependencies...
echo (using Tsinghua mirror for speed in China)
echo.
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

if %errorlevel% equ 0 (
    echo.
    echo [3/4] Training local matching model (first time, ~few minutes)...
    python train.py
    echo.
    echo ======================================================
    echo   DONE - Environment ready!
    echo ======================================================
) else (
    echo.
    echo [ERROR] Installation failed. Check network or contact admin.
)

echo.
pause