# Start the API (port 8000) and the Streamlit UI (port 8501), each in its own window,
# wait until both are ready, then open the UI in your browser.
# Run from the project root:  powershell -ExecutionPolicy Bypass -File scripts\start.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "No .venv found. Run scripts\setup.ps1 first." }

function Test-Url([string]$Url) {
    try { Invoke-WebRequest $Url -UseBasicParsing -TimeoutSec 3 | Out-Null; return $true } catch { return $false }
}

if (Test-Url "http://localhost:8000/health") {
    Write-Host "API already running on port 8000."
} else {
    Start-Process -FilePath $py -WorkingDirectory $root -ArgumentList "-m", "uvicorn", "api.main:app", "--port", "8000"
}
if (Test-Url "http://localhost:8501") {
    Write-Host "UI already running on port 8501."
} else {
    # --server.headless skips Streamlit's first-run email prompt, which would otherwise block the window.
    Start-Process -FilePath $py -WorkingDirectory $root -ArgumentList "-m", "streamlit", "run", "ui\streamlit_app.py",
        "--server.port", "8501", "--server.headless", "true", "--browser.gatherUsageStats", "false"
}

Write-Host "Starting... the first start can take a couple of minutes while the AI models load."
$deadline = (Get-Date).AddMinutes(5)
while (-not ((Test-Url "http://localhost:8000/health") -and (Test-Url "http://localhost:8501"))) {
    if ((Get-Date) -gt $deadline) {
        Write-Host "Still not ready after 5 minutes. Check the two server windows for errors." -ForegroundColor Red
        exit 1
    }
    Start-Sleep -Seconds 3
}

Write-Host "Ready!" -ForegroundColor Green
Write-Host "UI:  http://localhost:8501"
Write-Host "API: http://localhost:8000/docs"
Write-Host "Close the two server windows to stop the app."
Start-Process "http://localhost:8501"
