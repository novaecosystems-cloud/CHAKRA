# 1-Click Launcher for Test Subject 1 Bloomberg-Style Risk Terminal
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"

$exe = Join-Path $PSScriptRoot "target\release\test_subject_1.exe"
if (-not (Test-Path $exe)) {
    Write-Host "Building pure-Rust release engine..." -ForegroundColor Cyan
    cargo build --release
}

Write-Host "Starting Test Subject 1 Terminal at http://127.0.0.1:8765 ..." -ForegroundColor Green
Start-Process "http://127.0.0.1:8765"
python (Join-Path $PSScriptRoot "web\server.py")
