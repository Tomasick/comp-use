"""Configuration schema and parser for `[stt.semantic]` (Layer 1)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_SEMANTIC_REL_DIR = Path("stt") / "models" / "semantic-router"


def _resolve_path(raw: str, base: Path) -> Path:
    path = Path(raw).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


@dataclass(frozen=True, slots=True)
class SemanticRouterConfig:
    """Settings for the optional CPU INT8 ONNX dual-head semantic STT router."""

    enabled: bool = True
    model_dir: Path = DEFAULT_SEMANTIC_REL_DIR
    threads: int = 2
    split_threshold: float = 0.65
    route_min_conf: float = 0.55
    correct_min_conf: float = 0.72
    new_goal_min_conf: float = 0.68
    min_open_words: int = 2
    goal_idle_reset_s: float = 300.0


def default_semantic_config(base: Path) -> SemanticRouterConfig:
    """Build default `SemanticRouterConfig` anchored at `base`."""
    return SemanticRouterConfig(model_dir=base / DEFAULT_SEMANTIC_REL_DIR)


def parse_semantic_config(table: dict[str, Any], base: Path) -> SemanticRouterConfig:
    """Parse the `[stt.semantic]` TOML table relative to `base`."""
    raw_dir = str(table.get("model_dir", str(DEFAULT_SEMANTIC_REL_DIR))).strip()
    model_dir = _resolve_path(raw_dir or str(DEFAULT_SEMANTIC_REL_DIR), base)
    return SemanticRouterConfig(
        enabled=bool(table.get("enabled", True)),
        model_dir=model_dir,
        threads=max(1, int(table.get("threads", 2))),
        split_threshold=float(table.get("split_threshold", 0.65)),
        route_min_conf=float(table.get("route_min_conf", 0.55)),
        correct_min_conf=float(table.get("correct_min_conf", 0.72)),
        new_goal_min_conf=float(table.get("new_goal_min_conf", 0.68)),
        min_open_words=max(1, int(table.get("min_open_words", 2))),
        goal_idle_reset_s=max(0.0, float(table.get("goal_idle_reset_s", 300.0))),
    )


def format_semantic_config(cfg: SemanticRouterConfig) -> str:
    """Format `[stt.semantic]` settings for `--show-config`."""
    return (
        f"  [stt.semantic] enabled={cfg.enabled} model_dir={cfg.model_dir} "
        f"threads={cfg.threads} split_threshold={cfg.split_threshold} "
        f"route_min_conf={cfg.route_min_conf} correct_min_conf={cfg.correct_min_conf} "
        f"new_goal_min_conf={cfg.new_goal_min_conf} min_open_words={cfg.min_open_words} "
        f"goal_idle_reset_s={cfg.goal_idle_reset_s}"
    )
