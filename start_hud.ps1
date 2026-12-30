# Launch the standalone Windows HUD overlay (comp-use-hud.exe).
param(
    [int]$Port = 8765,
    [string]$Monitor = "",
    [string]$Anchor = "bottom-right",
    [int]$Size = 0,
    [switch]$Build
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$HudBin = Join-Path $Root "native\target\release\comp-use-hud.exe"
if ($Build -or -not (Test-Path $HudBin)) {
    $env:RUSTFLAGS = "-D warnings"
    cargo build --release --manifest-path (Join-Path $Root "native\Cargo.toml") -p comp-use-hud
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
$ArgsList = @("--ws", "ws://127.0.0.1:$Port/ws", "--anchor", $Anchor)
if ($Monitor) { $ArgsList += @("--monitor", $Monitor) }
if ($Size -gt 0) { $ArgsList += @("--size", "$Size") }
& $HudBin @ArgsList
exit $LASTEXITCODE
