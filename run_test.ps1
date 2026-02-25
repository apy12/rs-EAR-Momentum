# ── EAR Momentum — Full Setup + Test Script ──────────────────
# Run this from PowerShell:
#   cd "c:\Users\88692\Desktop\DeskWorkSpace\anti-gravity\rs-EAR Momentum"
#   .\run_test.ps1

$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "============================================" -ForegroundColor Cyan
Write-Host "  EAR Momentum — Setup & Full Test"          -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan

# ── 1. Create venv if not exists ──
$venvPath = Join-Path $ProjectDir ".venv"
if (-not (Test-Path $venvPath)) {
    Write-Host "`n[1/4] Creating virtual environment..." -ForegroundColor Yellow
    python -m venv $venvPath
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERROR: Failed to create venv. Make sure Python 3.10+ is installed." -ForegroundColor Red
        exit 1
    }
} else {
    Write-Host "`n[1/4] Virtual environment already exists." -ForegroundColor Green
}

# ── 2. Activate venv ──
Write-Host "[2/4] Activating virtual environment..." -ForegroundColor Yellow
$activateScript = Join-Path $venvPath "Scripts\Activate.ps1"
. $activateScript

# ── 3. Install dependencies ──
Write-Host "[3/4] Installing dependencies..." -ForegroundColor Yellow
pip install -r (Join-Path $ProjectDir "requirements.txt")
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Failed to install dependencies." -ForegroundColor Red
    exit 1
}

# ── 4. Run smoke test ──
Write-Host "`n[4/4] Running smoke test (5 stocks x 5 years)..." -ForegroundColor Yellow
Write-Host "============================================" -ForegroundColor Cyan
python (Join-Path $ProjectDir "main.py") --tickers AAPL,MSFT,GOOGL,AMZN,META --start 2020-01-01 --end 2024-12-31

Write-Host "`n============================================" -ForegroundColor Cyan
Write-Host "  Test complete!"                              -ForegroundColor Green
Write-Host "  Check output/ folder for results."           -ForegroundColor Green
Write-Host "============================================" -ForegroundColor Cyan
