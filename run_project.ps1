# One-command launcher for ChronoSelf (React UI served via FastAPI + SQLite + PyTorch)
$ErrorActionPreference = "Stop"

$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    $sysPy = Get-Command python -ErrorAction SilentlyContinue
    if (-not $sysPy) { $sysPy = Get-Command py -ErrorAction SilentlyContinue }
    if (-not $sysPy) {
        Write-Error "Python 3.11+ not found in PATH. Install Python 3.11+ and retry."
    }
    Write-Host "Creating virtual environment (.venv) and installing ChronoSelf dependencies..." -ForegroundColor Yellow
    & $sysPy.Source -m venv (Join-Path $PSScriptRoot ".venv")
    & $py -m pip install --upgrade pip
    & $py -m pip install -e $PSScriptRoot
}

$localNodeDir = Join-Path $PSScriptRoot ".tools\node"
if (Test-Path (Join-Path $localNodeDir "node.exe")) {
    $env:PATH = "$localNodeDir;$env:PATH"
}

$distHtml = Join-Path $PSScriptRoot "frontend\dist\index.html"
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
} elseif (-not (Test-Path $distHtml)) {
    Write-Warning "Node.js not found and frontend/dist/index.html missing; API docs will still run at /docs."
} else {
    Write-Host "Using prebuilt frontend bundle in frontend/dist/ (Node.js optional)." -ForegroundColor Cyan
}

Write-Host "Launching ChronoSelf (Local UI: http://127.0.0.1:8000/app/ | Network: http://0.0.0.0:8000/app/ | API Docs: http://127.0.0.1:8000/docs)" -ForegroundColor Green
Start-Process "http://127.0.0.1:8000/app/"
& $py -m uvicorn chronoself.api.main:app --app-dir src --host 0.0.0.0 --port 8000
