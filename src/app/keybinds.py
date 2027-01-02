"""Stdlib-only OS-aware loader and formatter for `keybinds.toml` (Layer 3)."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_KEYBINDS_PATH = REPO_ROOT / "keybinds.toml"
LOCAL_KEYBINDS_PATH = REPO_ROOT / "keybinds.local.toml"


def local_keybinds_path(base_path: Path) -> Path:
    """Return the companion `*.local.toml` path for a base keybinds file."""
    if base_path.stem.endswith(".local"):
        return base_path
    return base_path.with_name(f"{base_path.stem}.local{base_path.suffix}")


def _read_toml_file(path: Path) -> dict[str, Any]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _extract_section(data: dict[str, Any], name: str, source: Path) -> dict[str, str]:
    if name not in data:
        return {}
    raw = data[name]
    if not isinstance(raw, dict):
        raise ValueError(f"{source}: [{name}] must be a table")
    parsed: dict[str, str] = {}
    for key, val in raw.items():
        if not isinstance(key, str) or not isinstance(val, str):
            raise ValueError(f"{source}: [{name}].{key!r} must be a string")
        combo = key.strip()
        if combo:
            parsed[combo] = val.strip()
    return parsed


def _merge_sections(docs: list[tuple[Path, dict[str, Any]]], section: str) -> dict[str, str]:
    merged: dict[str, str] = {}
    for source, data in docs:
        merged.update(_extract_section(data, section, source))
    return merged


def load_os_keybinds(
    os_id: str,
    path: Path | None = DEFAULT_KEYBINDS_PATH,
    *,
    local_path: Path | None = None,
    require_base: bool = False,
) -> str:
    """Load `[common]` + `[<os_id>]` shortcuts from `keybinds.toml` + local override."""
    if path is None:
        return ""
    base = path.resolve()
    if require_base and not base.is_file():
        raise FileNotFoundError(f"keybinds file not found: {base}")
    local = local_path.resolve() if local_path is not None else local_keybinds_path(base)
    candidates = [base] if local == base else [base, local]
    docs = [(p, _read_toml_file(p)) for p in candidates if p.is_file()]
    if not docs:
        return ""
    merged = _merge_sections(docs, "common")
    os_key = os_id.strip().lower()
    if os_key and os_key != "common":
        merged.update(_merge_sections(docs, os_key))
    return "; ".join(f"{combo} {desc}" for combo, desc in merged.items() if desc)


def resolve_desktop_keybinds(
    os_id: str,
    *,
    keybinds_file: Path | None,
    inline_keybinds: str = "",
    explicit_file: bool = False,
) -> str:
    """Combine OS-specific file keybinds with optional inline `[desktop].keybinds`."""
    extra = inline_keybinds.strip()
    if keybinds_file is None:
        return extra
    require = explicit_file or (keybinds_file.resolve() != DEFAULT_KEYBINDS_PATH.resolve())
    from_file = load_os_keybinds(os_id, keybinds_file, require_base=require)
    if from_file and extra:
        return f"{from_file}; {extra}"
    return from_file or extra


__all__ = [
    "DEFAULT_KEYBINDS_PATH",
    "LOCAL_KEYBINDS_PATH",
    "load_os_keybinds",
    "local_keybinds_path",
    "resolve_desktop_keybinds",
]
