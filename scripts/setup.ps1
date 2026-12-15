# One-time setup on Windows: creates .venv, installs dependencies, builds the index.
# Run from the project root:  powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

# Windows PowerShell does not stop on a failing external program, so check every step.
function Invoke-Step([string]$Label, [scriptblock]$Command) {
    Write-Host "`n==> $Label" -ForegroundColor Cyan
    & $Command
    if ($LASTEXITCODE -ne 0) {
        Write-Host "`nSetup failed during: $Label (exit code $LASTEXITCODE)" -ForegroundColor Red
        Write-Host "If the error mentions 'No such file or directory' while installing torch, the folder path is too long for Windows."
        Write-Host "Move the project to a short path such as C:\docqa and run this script again."
        exit 1
    }
}

$fullPath = (Get-Location).Path
if ($fullPath.Length -gt 60) {
    Write-Host "Warning: this folder's path is $($fullPath.Length) characters long. PyTorch installs very deep files," -ForegroundColor Yellow
    Write-Host "and Windows may fail on long paths. If setup fails, move the project to a short path such as C:\docqa." -ForegroundColor Yellow
}

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Invoke-Step "Creating virtual environment (.venv)" { python -m venv .venv }
}
$py = ".venv\Scripts\python.exe"

Invoke-Step "Upgrading pip" { & $py -m pip install --upgrade pip }
Invoke-Step "Installing PyTorch (CPU)" { & $py -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu }
Invoke-Step "Installing requirements" { & $py -m pip install -r requirements.txt }

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env (optional: add your ANTHROPIC_API_KEY for Claude-written answers)."
}
# A random admin key protects PDF uploads. It is stored only in your local .env (never committed).
if (-not (Select-String -Path ".env" -Pattern "^DOCQA_ADMIN_API_KEY=." -Quiet)) {
    $bytes = New-Object byte[] 24
    [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
    $key = [Convert]::ToBase64String($bytes).Replace("+", "-").Replace("/", "_").TrimEnd("=")
    $lines = @(Get-Content ".env" | Where-Object { $_ -notmatch "^DOCQA_ADMIN_API_KEY=" }) + "DOCQA_ADMIN_API_KEY=$key"
    [System.IO.File]::WriteAllLines((Resolve-Path ".env"), $lines)
    Write-Host "Generated an admin key for PDF uploads (DOCQA_ADMIN_API_KEY in .env)."
}

if (-not (Test-Path "data\pdfs\01_leave_policy.pdf")) {
    Invoke-Step "Building sample PDFs" { & $py scripts\build_corpus.py }
}
Invoke-Step "Building the search index" { & $py -m docqa.ingest --strategy all }

Write-Host "`nSetup complete. Start the app with:  powershell -ExecutionPolicy Bypass -File scripts\start.ps1" -ForegroundColor Green
