@echo off
REM ── EAR Momentum — Setup Script ──────────────────────────────
REM Creates a virtual environment and installs dependencies.
REM Run this once before using the project.

echo ============================================
echo   EAR Momentum — Environment Setup
echo ============================================

echo.
echo [1/3] Creating virtual environment...
python -m venv .venv
if errorlevel 1 (
    echo ERROR: Failed to create venv. Make sure Python 3.10+ is installed.
    pause
    exit /b 1
)

echo.
echo [2/3] Activating virtual environment...
call .venv\Scripts\activate.bat

echo.
echo [3/3] Installing dependencies...
pip install -r requirements.txt

echo.
echo ============================================
echo   Setup complete!
echo.
echo   To run the backtest:
echo     .venv\Scripts\activate.bat
echo     python main.py --tickers AAPL,MSFT,GOOGL,AMZN,META --start 2020-01-01 --end 2024-12-31
echo.
echo   For full S^&P 500 run:
echo     python main.py
echo ============================================
pause
