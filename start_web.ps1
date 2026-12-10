param([int]$Port = 8001)
$ErrorActionPreference = 'Stop'
$demoPython = Join-Path $env:USERPROFILE 'cv-demo-venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $demoPython)) {
    throw 'Missing cv-demo-venv. Follow web_demo/README.md to install the environment.'
}
Push-Location -LiteralPath $PSScriptRoot
try {
    Write-Host "Face ID Lab: http://127.0.0.1:$Port"
    Write-Host 'Keep this terminal open. Press Ctrl+C to stop.'
    & $demoPython -B -X utf8 -m uvicorn web_demo.app:app --host 127.0.0.1 --port $Port
} finally {
    Pop-Location
}
