@echo off
title CareerSync Launcher
chcp 936 >nul
cd /d "%~dp0"

echo [1/2] Checking dependencies...
python -c "import sklearn, numpy" >nul 2>&1
if %errorlevel% neq 0 (
    echo Installing sklearn, numpy...
    python -m pip install scikit-learn numpy
)

if not exist "models\best_model.pth" (
    echo [2/2] First run, training local model...
    python train.py
) else (
    echo [2/2] Local model ready.
)

echo.
echo Launching CareerSync...
streamlit run app.py
pause