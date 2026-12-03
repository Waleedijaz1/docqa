# Start the API (port 8000) and the Streamlit UI (port 8501), each in its own window.
# Run from the project root:  powershell -ExecutionPolicy Bypass -File scripts\start.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "No .venv found. Run scripts\setup.ps1 first." }

Start-Process -FilePath $py -WorkingDirectory $root -ArgumentList "-m", "uvicorn", "api.main:app", "--port", "8000"
Start-Process -FilePath $py -WorkingDirectory $root -ArgumentList "-m", "streamlit", "run", "ui\streamlit_app.py", "--server.port", "8501", "--browser.gatherUsageStats", "false"

Write-Host "API: http://localhost:8000/docs"
Write-Host "UI:  http://localhost:8501  (opens in your browser once ready)"
Write-Host "Close the two server windows to stop the app."
