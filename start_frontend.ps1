$ErrorActionPreference = "Stop"
$env:Path = "C:\Program Files\nodejs;" + $env:Path
Set-Location (Join-Path $PSScriptRoot "frontend")
& "C:\Program Files\nodejs\npm.cmd" run dev
