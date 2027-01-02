#!/usr/bin/env python3
"""Unified quality gate for comp-use."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path

from scripts.arch_guard import check_repo

ROOT = Path(__file__).resolve().parent
PYPROJECT = ROOT / "pyproject.toml"
OWNED_DIRS = ("src", "scripts", "tests")


@dataclass(frozen=True, slots=True)
class GateResult:
    name: str
    status: str  # PASS | FAIL | SKIP
    seconds: float
    detail: str = ""


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _glob_owned(subdir: str, pattern: str) -> list[Path]:
    base = ROOT / subdir
    return (
        sorted(p for p in base.rglob(pattern) if "__pycache__" not in p.parts)
        if base.is_dir()
        else []
    )


def discover_files() -> tuple[list[Path], list[Path], list[Path]]:
    py = [p for p in (ROOT / "check.py", ROOT / "stt" / "worker.py") if p.is_file()]
    for folder in OWNED_DIRS:
        py.extend(
            p for p in _glob_owned(folder, "*.py") if rel(p) != "scripts/bench_basalt_vram.py"
        )
    sh = [
        p
        for p in (
            ROOT / "install.sh",
            ROOT / "start.sh",
            ROOT / "start_hud.sh",
            ROOT / "basalt" / "apply_patches.sh",
        )
        if p.is_file()
    ]
    sh.extend(_glob_owned("scripts", "*.sh"))
    cfg = [p for p in (PYPROJECT, ROOT / "basalt" / "basalt_config.json") if p.is_file()]
    for pat in ("*.json", "*.toml"):
        cfg.extend(p for p in sorted(ROOT.glob(pat)) if p.is_file())
        cfg.extend([*_glob_owned("src", pat), *_glob_owned("config", pat)])
    return sorted(dict.fromkeys(py)), sorted(dict.fromkeys(sh)), sorted(dict.fromkeys(cfg))


def run_cmd(cmd: list[str], cwd: Path = ROOT, env: dict[str, str] | None = None) -> tuple[int, str]:
    proc = subprocess.run(cmd, cwd=cwd, env=env, text=True, capture_output=True)
    return proc.returncode, (proc.stdout + proc.stderr).strip()


def make_result(name: str, started: float, ok: bool, detail: str = "") -> GateResult:
    return GateResult(name, "PASS" if ok else "FAIL", time.perf_counter() - started, detail)


def _venv_bin(venv_root: Path, name: str) -> Path:
    if os.name == "nt":
        return venv_root / "Scripts" / f"{name}.exe"
    return venv_root / "bin" / name


def find_default_python() -> Path | None:
    venv_py = _venv_bin(ROOT / ".venv", "python")
    return venv_py if venv_py.is_file() else None


def _resolve_tool_cmd(binary: str, uvx_pkg: str | None = None) -> list[str] | None:
    venv_bin = _venv_bin(ROOT / ".venv", binary)
    if venv_bin.is_file():
        return [str(venv_bin)]
    sys_bin = shutil.which(binary)
    if sys_bin:
        return [sys_bin]
    uvx_bin = shutil.which("uvx")
    if uvx_bin:
        return [uvx_bin, "--from", uvx_pkg, binary] if uvx_pkg else [uvx_bin, binary]
    return None


def _ruff_gate(name: str, subcmd: list[str], py_files: list[Path]) -> GateResult:
    t0 = time.perf_counter()
    tool = _resolve_tool_cmd("ruff")
    if tool is None:
        return GateResult(name, "SKIP", 0.0, "ruff / uvx not found")
    code, out = run_cmd([*tool, *subcmd, "--config", str(PYPROJECT), *map(str, py_files)])
    return make_result(name, t0, code == 0, out)


def gate_basedpyright(py_files: list[Path]) -> GateResult:
    t0 = time.perf_counter()
    tool = _resolve_tool_cmd("basedpyright")
    if tool is None:
        return GateResult("basedpyright", "SKIP", 0.0, "basedpyright / uvx not found")
    stt_worker, stt_py = ROOT / "stt" / "worker.py", _venv_bin(ROOT / "stt" / ".venv", "python")
    main_files = [p for p in py_files if p != stt_worker]
    targets: list[tuple[Path | None, list[Path]]] = []
    if main_files:
        targets.append((find_default_python(), main_files))
    if stt_worker in py_files and stt_py.is_file():
        targets.append((stt_py, [stt_worker]))
    errors: list[str] = []
    for py_path, files in targets:
        cmd = [*tool, "-p", str(PYPROJECT)]
        cmd.extend(["--pythonpath", str(py_path)] if py_path else [])
        code, out = run_cmd([*cmd, *map(str, files)])
        errors.extend([out] if code != 0 else [])
    return make_result("basedpyright", t0, not errors, "\n".join(errors))


def gate_vulture(py_files: list[Path]) -> GateResult:
    t0 = time.perf_counter()
    tool = _resolve_tool_cmd("vulture")
    if tool is None:
        return GateResult("vulture", "SKIP", 0.0, "vulture / uvx not found")
    args = ["--min-confidence", "80", "--ignore-names", "visit_*,test_*,setUp,tearDown"]
    code, out = run_cmd([*tool, *args, *map(str, py_files)])
    return make_result("vulture", t0, code == 0, out)


def gate_shell(sh_files: list[Path]) -> GateResult:
    t0 = time.perf_counter()
    if os.name == "nt":
        return GateResult("shellcheck", "SKIP", 0.0, "shellcheck/bash skipped on Windows")
    if not sh_files:
        return GateResult("shellcheck", "SKIP", 0.0, "no shell scripts")
    errors: list[str] = []
    for path in sh_files:
        code, out = run_cmd(["bash", "-n", str(path)])
        errors.extend([f"{rel(path)} (bash -n): {out}"] if code != 0 else [])
    tool = _resolve_tool_cmd("shellcheck", uvx_pkg="shellcheck-py")
    if tool is None:
        return make_result("shellcheck", t0, not errors, "\n".join(errors))
    cmd = [*tool, "-S", "warning", *map(str, sh_files)]
    code, out = run_cmd(cmd)
    if code != 0:
        errors.append(out)
    return make_result("shellcheck", t0, not errors, "\n".join(errors))


def gate_ast_and_arch(py_files: list[Path]) -> GateResult:
    t0 = time.perf_counter()
    errors, warnings = check_repo(ROOT, py_files)
    return make_result(
        "ast & arch", t0, not errors, "\n".join([*errors, *(f"WARN {w}" for w in warnings)])
    )


def gate_configs(config_files: list[Path]) -> GateResult:
    t0 = time.perf_counter()
    errors: list[str] = []
    for path in config_files:
        try:
            raw = path.read_text(encoding="utf-8")
            (tomllib.loads if path.suffix == ".toml" else json.loads)(raw)
        except (OSError, ValueError) as exc:
            errors.append(f"{rel(path)}: {exc}")
    return make_result("configs", t0, not errors, "\n".join(errors))


def gate_unit_tests() -> GateResult:
    t0 = time.perf_counter()
    root_tests = ROOT / "tests"
    if not (root_tests.is_dir() and any(root_tests.rglob("test_*.py"))):
        return GateResult("unit tests", "SKIP", time.perf_counter() - t0, "no test suites found")
    py = str(find_default_python() or sys.executable)
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    cmd = [py, "-m", "unittest", "discover", "-s", str(root_tests), "-t", str(ROOT), "-v"]
    code, out = run_cmd(cmd, env=env)
    return make_result("unit tests", t0, code == 0, "" if code == 0 else out)


def _resolve_cargo() -> tuple[Path, dict[str, str]] | None:
    sys_cargo = shutil.which("cargo")
    if sys_cargo:
        return Path(sys_cargo), {**os.environ, "RUSTFLAGS": "-D warnings"}
    user_cargo = Path.home() / ".cargo" / "bin" / "cargo"
    if user_cargo.is_file():
        path = f"{user_cargo.parent}{os.pathsep}{os.environ.get('PATH', '')}"
        return user_cargo, {**os.environ, "PATH": path, "RUSTFLAGS": "-D warnings"}
    return None


def _run_cargo_test(name: str, manifest: Path) -> GateResult:
    t0 = time.perf_counter()
    if not manifest.is_file():
        return GateResult(name, "SKIP", 0.0, f"missing {rel(manifest)}")
    resolved = _resolve_cargo()
    if resolved is None:
        return GateResult(name, "SKIP", 0.0, "cargo not found")
    cargo, base_env = resolved
    env = {**base_env, "CARGO_TARGET_DIR": str(manifest.parent / "target")}
    code, out = run_cmd([str(cargo), "test", "--manifest-path", str(manifest)], env=env)
    return make_result(name, t0, code == 0, out)


def gate_rust_core() -> GateResult:
    workspace = ROOT / "native" / "Cargo.toml"
    if not workspace.is_file():
        return GateResult("rust bridge-core", "SKIP", 0.0, "no workspace")
    return _run_cargo_pkg("bridge-core", workspace)


def gate_rust() -> GateResult:
    workspace = ROOT / "native" / "Cargo.toml"
    if workspace.is_file():
        pkg = "windows-bridge" if os.name == "nt" else "wayland-bridge"
        manifest = ROOT / "native" / pkg / "Cargo.toml"
        if not manifest.is_file():
            return GateResult(pkg, "SKIP", 0.0, f"missing {rel(manifest)}")
        return _run_cargo_pkg(pkg, workspace)
    if os.name == "nt":
        return GateResult("rust bridge", "SKIP", 0.0, "wayland-bridge is Linux-only")
    return _run_cargo_test("rust bridge", ROOT / "native" / "wayland-bridge" / "Cargo.toml")


def _run_cargo_pkg(pkg: str, workspace: Path) -> GateResult:
    t0 = time.perf_counter()
    resolved = _resolve_cargo()
    if resolved is None:
        return GateResult(f"rust {pkg}", "SKIP", 0.0, "cargo not found")
    cargo, base_env = resolved
    env = {**base_env, "CARGO_TARGET_DIR": str(workspace.parent / "target")}
    code, out = run_cmd([str(cargo), "test", "--manifest-path", str(workspace), "-p", pkg], env=env)
    return make_result(f"rust {pkg}", t0, code == 0, out)


def gate_rust_tinyasr() -> GateResult:
    workspace = ROOT / "native" / "Cargo.toml"
    if workspace.is_file() and (ROOT / "native" / "tinyasr-worker" / "Cargo.toml").is_file():
        return _run_cargo_pkg("tinyasr-worker", workspace)
    return GateResult("rust tinyasr", "SKIP", 0.0, "no tinyasr-worker")


def gate_rust_hud() -> GateResult:
    workspace = ROOT / "native" / "Cargo.toml"
    if workspace.is_file():
        return _run_cargo_pkg("comp-use-hud", workspace)
    return _run_cargo_test("rust hud", ROOT / "native" / "hud-overlay" / "Cargo.toml")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run all comp-use quality gates.")
    parser.add_argument("--fix", action="store_true", help="Auto-fix ruff lint/format first.")
    parser.add_argument("--fast", action="store_true", help="Accepted for CLI compatibility.")
    args = parser.parse_args()
    py_files, sh_files, cfg_files = discover_files()
    if args.fix and py_files:
        ruff_cmd = _resolve_tool_cmd("ruff")
        if ruff_cmd is not None:
            for sub in (["check", "--fix"], ["format"]):
                run_cmd([*ruff_cmd, *sub, "--config", str(PYPROJECT), *map(str, py_files)])
    results = [
        _ruff_gate("ruff lint", ["check"], py_files),
        _ruff_gate("ruff format", ["format", "--check"], py_files),
        gate_basedpyright(py_files),
        gate_vulture(py_files),
        gate_shell(sh_files),
        gate_ast_and_arch(py_files),
        gate_configs(cfg_files),
        gate_unit_tests(),
        gate_rust_core(),
        gate_rust(),
        gate_rust_tinyasr(),
        gate_rust_hud(),
    ]
    print("\n=== Quality Gate Summary ===")
    for item in results:
        print(f"[{item.status:4}] {item.name:14} ({item.seconds:.2f}s)")
        if item.detail and (item.status == "FAIL" or item.detail.startswith("WARN")):
            print(item.detail)
    return 1 if any(r.status == "FAIL" for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
