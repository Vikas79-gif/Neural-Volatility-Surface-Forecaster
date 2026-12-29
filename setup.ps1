# Quick setup script for Neural-Volatility-Surface-Forecaster (Windows)
# Creates a Python 3.11 venv and installs the core runtime dependencies.

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

$py = "C:\Program Files\Python311\python.exe"
if (-not (Test-Path $py)) {
    $py = (Get-Command python3.11 -ErrorAction SilentlyContinue).Source
}
if (-not $py) {
    throw "Python 3.11 not found. Install it from https://www.python.org/downloads/ or point $py to your python.exe"
}

& $py -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip --quiet
& .\.venv\Scripts\python.exe -m pip install `
    numpy pandas scipy scikit-learn torch yfinance `
    plotly streamlit fastapi uvicorn sqlalchemy pydantic `
    pyyaml joblib pyarrow tqdm statsmodels py_vollib httpx pytest

Write-Host ""
Write-Host "Setup complete. Activate with:  .venv\Scripts\Activate.ps1"
Write-Host "Initialize:                     python main.py"
