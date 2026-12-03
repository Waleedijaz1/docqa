# One-time setup on Windows: creates .venv, installs dependencies, builds the index.
# Run from the project root:  powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Creating virtual environment in .venv ..."
    python -m venv .venv
}
$py = ".venv\Scripts\python.exe"

& $py -m pip install --upgrade pip
& $py -m pip install torch --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r requirements.txt

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env - add your ANTHROPIC_API_KEY to it."
}

if (-not (Test-Path "data\pdfs\01_leave_policy.pdf")) { & $py scripts\build_corpus.py }
& $py -m docqa.ingest --strategy all

Write-Host "`nSetup complete. Start the app with:  powershell -ExecutionPolicy Bypass -File scripts\start.ps1"
