# One-command installer for comp-use on Windows (.venv + CPU STT + Rust binaries).
param(
    [switch]$SkipStt,
    [switch]$SkipHud,
    [switch]$SkipRust
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "[install] 1/3 Setting up core Python environment (.venv)..."
if (-not (Test-Path (Join-Path $Root ".venv\Scripts\python.exe"))) {
    uv venv (Join-Path $Root ".venv") --python 3.12
}
uv pip install --python (Join-Path $Root ".venv\Scripts\python.exe") "aiohttp>=3.10" "sounddevice>=0.5"

if (-not $SkipRust) {
    Write-Host "[install] 2/3 Building native Rust binaries (windows-bridge, comp-use-hud)..."
    $env:RUSTFLAGS = "-D warnings"
    cargo build --release --manifest-path (Join-Path $Root "native\Cargo.toml") -p windows-bridge
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    if (-not $SkipHud) {
        cargo build --release --manifest-path (Join-Path $Root "native\Cargo.toml") -p comp-use-hud
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}

if (-not $SkipStt) {
    Write-Host "[install] 3/3 Setting up CPU-only STT environment (stt/.venv)..."
    $SttPy = Join-Path $Root "stt\.venv\Scripts\python.exe"
    if (-not (Test-Path $SttPy)) {
        uv venv (Join-Path $Root "stt\.venv") --python 3.12
    }
    uv pip install --python $SttPy --index-url https://download.pytorch.org/whl/cpu "torch>=2.6,<2.10" "torchaudio>=2.6,<2.10"
    uv pip install --python $SttPy -r (Join-Path $Root "stt\requirements.txt")
}

Write-Host "[install] Done! Inspect settings with '.\start.ps1 --show-config' and launch with '.\start.ps1'."
