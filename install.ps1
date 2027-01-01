# One-command installer for comp-use on Windows (.venv + Rust binaries + optional CPU extras).
param(
    [switch]$WithGigaam,
    [switch]$WithSemantic,
    [switch]$SkipStt,
    [switch]$SkipHud,
    [switch]$SkipRust
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "[install] 1/3 Setting up core Python environment (.venv)..."
$CorePkgs = @("aiohttp>=3.10", "sounddevice>=0.5")
if ($WithSemantic) {
    $CorePkgs += @("onnxruntime>=1.20", "tokenizers>=0.20,<1.0", "numpy>=1.26")
}
if (-not (Test-Path (Join-Path $Root ".venv\Scripts\python.exe"))) {
    uv venv (Join-Path $Root ".venv") --python 3.12
}
uv pip install --python (Join-Path $Root ".venv\Scripts\python.exe") @CorePkgs

if (-not $SkipRust) {
    Write-Host "[install] 2/3 Building native Rust binaries (windows-bridge, tinyasr-worker, comp-use-hud)..."
    $env:RUSTFLAGS = "-D warnings"
    cargo build --release --manifest-path (Join-Path $Root "native\Cargo.toml") -p windows-bridge
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    cargo build --release --manifest-path (Join-Path $Root "native\Cargo.toml") -p tinyasr-worker
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    if (-not $SkipHud) {
        cargo build --release --manifest-path (Join-Path $Root "native\Cargo.toml") -p comp-use-hud
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}

if ($WithGigaam -and -not $SkipStt) {
    Write-Host "[install] 3/3 Setting up legacy CPU-only GigaAM-v4 STT environment (stt/.venv)..."
    $SttPy = Join-Path $Root "stt\.venv\Scripts\python.exe"
    if (-not (Test-Path $SttPy)) {
        uv venv (Join-Path $Root "stt\.venv") --python 3.12
    }
    uv pip install --python $SttPy --index-url https://download.pytorch.org/whl/cpu "torch>=2.6,<2.10" "torchaudio>=2.6,<2.10"
    uv pip install --python $SttPy -r (Join-Path $Root "stt\requirements.txt")
} else {
    Write-Host "[install] 3/3 Skipping legacy GigaAM-v4 STT (use -WithGigaam to install)."
}

if (-not (Test-Path (Join-Path $Root "stt\models\tinyasr\en-ru-uk.tzf"))) {
    Write-Host "[install] Hint: place en-ru-uk.tzf, silero_vad.onnx, and optional tinylid.bin in stt\models\tinyasr\ for TinyASR STT."
}
if ($WithGigaam -and -not (Test-Path (Join-Path $Root "stt\models\gigaam-v4-320ms"))) {
    Write-Host "[install] Hint: place GigaAM-v4 ONNX weights in stt\models\gigaam-v4-320ms\ for GigaAM STT."
}
if ($WithSemantic -and -not (Test-Path (Join-Path $Root "stt\models\semantic-router\model_int8.onnx"))) {
    Write-Host "[install] Hint: place model_int8.onnx + tokenizer.json in stt\models\semantic-router\ (or train via stt\train\train_router.py)."
}

Write-Host "[install] Done! Inspect settings with '.\start.ps1 --show-config' and launch with '.\start.ps1'."
