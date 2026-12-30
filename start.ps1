# Launch comp-use on Windows using defaults from config.toml.
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    throw "Core venv not found at $Py. Run .\install.ps1 first."
}
$env:PYTHONUTF8 = "1"
& $Py (Join-Path $Root "scripts\launcher.py") @args
exit $LASTEXITCODE
