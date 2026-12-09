# One-command launcher for ChronoSelf (React UI served via FastAPI + SQLite + PyTorch)
$ErrorActionPreference = "Stop"

$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    Write-Error "Virtual environment not found at $py. Run: python -m venv .venv"
}

$localNodeDir = Join-Path $PSScriptRoot ".tools\node"
if (Test-Path (Join-Path $localNodeDir "node.exe")) {
    $env:PATH = "$localNodeDir;$env:PATH"
}

$nodeCmd = Get-Command node -ErrorAction SilentlyContinue
if ($nodeCmd) {
    Push-Location (Join-Path $PSScriptRoot "frontend")
    try {
        if (-not (Test-Path "node_modules")) {
            Write-Host "Installing frontend dependencies..." -ForegroundColor Yellow
            npm.cmd install
        }
        Write-Host "Building React dashboard bundle (esbuild-wasm)..." -ForegroundColor Yellow
        npm.cmd run build
    } finally {
        Pop-Location
    }
}

Write-Host "Launching ChronoSelf (React UI: http://127.0.0.1:8000/app/ | API Docs: http://127.0.0.1:8000/docs)" -ForegroundColor Green
Start-Process "http://127.0.0.1:8000/app/"
& $py -m uvicorn chronoself.api.main:app --app-dir src --host 127.0.0.1 --port 8000
