# Start DocQA: the API also serves the web UI, so one server is all you need.
# Waits until it is ready, then opens the app in your browser.
# Run from the project root:  powershell -ExecutionPolicy Bypass -File scripts\start.ps1
# Add -Streamlit to also start the older Streamlit UI on port 8501.
param([switch]$Streamlit)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "No .venv found. Run scripts\setup.ps1 first." }

function Test-Url([string]$Url) {
    try { Invoke-WebRequest $Url -UseBasicParsing -TimeoutSec 3 | Out-Null; return $true } catch { return $false }
}

if (Test-Url "http://localhost:8000/health") {
    Write-Host "DocQA is already running on port 8000."
} else {
    Start-Process -FilePath $py -WorkingDirectory $root -ArgumentList "-m", "uvicorn", "api.main:app", "--port", "8000"
}
if ($Streamlit -and -not (Test-Url "http://localhost:8501")) {
    # --server.headless skips Streamlit's first-run email prompt, which would otherwise block the window.
    Start-Process -FilePath $py -WorkingDirectory $root -ArgumentList "-m", "streamlit", "run", "ui\streamlit_app.py",
        "--server.port", "8501", "--server.headless", "true", "--browser.gatherUsageStats", "false"
}

Write-Host "Starting... this takes about 30 seconds while the AI models load."
$deadline = (Get-Date).AddMinutes(5)
while (-not ((Test-Url "http://localhost:8000/health") -and (-not $Streamlit -or (Test-Url "http://localhost:8501")))) {
    if ((Get-Date) -gt $deadline) {
        Write-Host "Still not ready after 5 minutes. Check the server window for errors." -ForegroundColor Red
        exit 1
    }
    Start-Sleep -Seconds 2
}

Write-Host "Ready!" -ForegroundColor Green
Write-Host "App:      http://localhost:8000"
Write-Host "API docs: http://localhost:8000/docs"
if ($Streamlit) { Write-Host "Streamlit UI: http://localhost:8501" }
Write-Host "Close the server window to stop the app."
Start-Process "http://localhost:8000"
