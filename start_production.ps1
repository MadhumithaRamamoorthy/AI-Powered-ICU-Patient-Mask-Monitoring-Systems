$ErrorActionPreference = "Stop"
Write-Host "Building production frontend bundle..."
$env:Path = "C:\Program Files\nodejs;" + $env:Path
Push-Location (Join-Path $PSScriptRoot "frontend")
& "C:\Program Files\nodejs\npm.cmd" run build
if ($LASTEXITCODE -ne 0) { Pop-Location; exit $LASTEXITCODE }
Pop-Location

Write-Host "Starting single-origin ICU GUARD AI production server on http://127.0.0.1:8000 ..."
Set-Location (Join-Path $PSScriptRoot "backend")
& ".\.venv\Scripts\python.exe" -m uvicorn main:app --host 0.0.0.0 --port 8000
