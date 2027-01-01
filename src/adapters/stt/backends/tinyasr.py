"""Pluggable TinyASR (Zipformer + tinylid + neural EOU) STT backend plugin (Layer 1)."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from adapters.stt.base import (
    AudioSourceFactory,
    SttBackendPlugin,
    SttCommonConfig,
    opt_str,
    parse_str_tuple,
    resolve_path,
)
from adapters.stt.runner import SubprocessSttWorker


def default_tinyasr_bin(base: Path, *, platform: str | None = None) -> Path:
    """Return the default native TinyASR worker binary path for the target OS."""
    plat = platform if platform is not None else sys.platform
    exe = "tinyasr-worker.exe" if plat == "win32" else "tinyasr-worker"
    return base / "native" / "target" / "release" / exe


@dataclass(frozen=True, slots=True)
class TinyASROptions:
    """Backend-specific options for the native Rust `tinyasr-worker` binary."""

    worker_bin: Path
    model_dir: Path
    lang: str = "auto"
    langs: tuple[str, ...] = ("ru", "en")
    lid_model: Path | None = None
    lid_window_ms: int = 480
    lid_min_prob: float = 0.55
    threads: int = 4
    beam: int = 4
    low_cpu: bool = False
    eou: bool = True
    eou_max_silence_ms: int = 850
    hotwords: tuple[str, ...] = ()
    context_score: float = 0.0


class TinyASRBackendSpec:
    """Builds CLI arguments and validates files for `native/tinyasr-worker`."""

    name = "tinyasr"

    def __init__(self, options: TinyASROptions) -> None:
        self.options = options

    def validate_paths(self) -> None:
        opt = self.options
        if not opt.worker_bin.exists():
            raise FileNotFoundError(f"TinyASR worker binary not found: {opt.worker_bin}")
        if not opt.model_dir.exists():
            raise FileNotFoundError(f"TinyASR model dir not found: {opt.model_dir}")
        if opt.lid_model is not None and not opt.lid_model.exists():
            raise FileNotFoundError(f"TinyLID model file not found: {opt.lid_model}")

    def build_command(self, common: SttCommonConfig) -> list[str]:
        opt = self.options
        cmd = [str(opt.worker_bin), "--model-dir", str(opt.model_dir), "--lang", opt.lang]
        if opt.langs:
            cmd.extend(["--langs", ",".join(opt.langs)])
        if opt.lid_model is not None:
            cmd.extend(["--lid-model", str(opt.lid_model)])
        flags = (
            ("--lid-window-ms", opt.lid_window_ms),
            ("--lid-min-prob", opt.lid_min_prob),
            ("--threads", opt.threads),
            ("--beam", opt.beam),
            ("--eou-max-silence-ms", opt.eou_max_silence_ms),
            ("--vad-threshold", common.vad_threshold),
            ("--onset-ms", common.onset_ms),
            ("--silence-ms", common.silence_ms),
            ("--preroll-ms", common.preroll_ms),
            ("--chunk-ms", common.chunk_ms),
        )
        cmd.extend(str(x) for pair in flags for x in pair)
        if opt.low_cpu:
            cmd.append("--low-cpu")
        if not opt.eou:
            cmd.append("--no-eou")
        for phrase in opt.hotwords:
            cmd.extend(["--hotword", phrase])
        if opt.context_score > 0.0:
            cmd.extend(["--context-score", str(opt.context_score)])
        return cmd

    def extra_env(self) -> dict[str, str]:
        return {}


def build_tinyasr_worker(
    common: SttCommonConfig,
    options: TinyASROptions,
    audio_source_factory: AudioSourceFactory | None = None,
) -> SubprocessSttWorker:
    """Create a `SubprocessSttWorker` configured for TinyASR."""
    return SubprocessSttWorker(
        TinyASRBackendSpec(options),
        common,
        audio_source_factory=audio_source_factory,
    )


def default_tinyasr_options(base: Path) -> TinyASROptions:
    """Build default `TinyASROptions` anchored at `base`."""
    return TinyASROptions(
        worker_bin=default_tinyasr_bin(base),
        model_dir=base / "stt" / "models" / "tinyasr",
    )


def parse_tinyasr_config(
    table: dict[str, Any], stt_root: dict[str, Any], base: Path
) -> TinyASROptions:
    """Parse `[stt.tinyasr]` with backward-compatible fallback to flat `[stt]` keys."""
    raw_bin = str(table.get("bin", stt_root.get("bin", "auto"))).strip()
    worker_bin = (
        default_tinyasr_bin(base)
        if not raw_bin or raw_bin.lower() == "auto"
        else resolve_path(raw_bin, base)
    )
    backend = str(stt_root.get("backend", "tinyasr")).strip().lower()
    raw_model = table.get("model_dir")
    if raw_model is None and backend == "tinyasr" and "model_dir" in stt_root:
        raw_model = stt_root["model_dir"]
    model_dir = resolve_path(str(raw_model or "stt/models/tinyasr"), base)
    raw_lid = opt_str(table.get("lid_model"))
    raw_langs = parse_str_tuple(table.get("langs"), "[stt.tinyasr].langs")
    return TinyASROptions(
        worker_bin=worker_bin,
        model_dir=model_dir,
        lang=str(table.get("lang", stt_root.get("lang", "auto"))).strip().lower() or "auto",
        langs=tuple(s.lower() for s in raw_langs) or ("ru", "en"),
        lid_model=resolve_path(raw_lid, base) if raw_lid is not None else None,
        lid_window_ms=int(table.get("lid_window_ms", 480)),
        lid_min_prob=float(table.get("lid_min_prob", 0.55)),
        threads=int(table.get("threads", 4)),
        beam=int(table.get("beam", 4)),
        low_cpu=bool(table.get("low_cpu", False)),
        eou=bool(table.get("eou", True)),
        eou_max_silence_ms=int(table.get("eou_max_silence_ms", 850)),
        hotwords=parse_str_tuple(table.get("hotwords"), "[stt.tinyasr].hotwords"),
        context_score=float(table.get("context_score", 0.0)),
    )


def format_tinyasr_config(opts: TinyASROptions) -> str:
    """Format `[stt.tinyasr]` settings for `--show-config`."""
    return (
        f"  [stt.tinyasr] bin={opts.worker_bin} model_dir={opts.model_dir} "
        f"lang={opts.lang} langs={list(opts.langs)} lid_window_ms={opts.lid_window_ms} "
        f"lid_min_prob={opts.lid_min_prob} threads={opts.threads} beam={opts.beam} "
        f"low_cpu={opts.low_cpu} eou={opts.eou} eou_max_silence_ms={opts.eou_max_silence_ms} "
        f"hotwords={list(opts.hotwords)}"
    )


def register_tinyasr_cli_args(parser: argparse.ArgumentParser, opts: TinyASROptions) -> None:
    """Register TinyASR-specific CLI flags."""
    parser.add_argument("--stt-bin", type=Path, default=opts.worker_bin)
    parser.add_argument("--stt-tinyasr-model-dir", type=Path, default=opts.model_dir)
    parser.add_argument("--stt-lang", default=opts.lang)
    parser.add_argument("--stt-langs", default=",".join(opts.langs))
    parser.add_argument("--stt-threads", type=int, default=opts.threads)
    parser.add_argument("--stt-beam", type=int, default=opts.beam)
    parser.add_argument("--stt-no-eou", dest="stt_eou", action="store_false", default=opts.eou)
    parser.add_argument("--stt-low-cpu", action="store_true", default=opts.low_cpu)


def tinyasr_options_from_cli(base_opts: TinyASROptions, args: argparse.Namespace) -> TinyASROptions:
    """Build `TinyASROptions` from parsed CLI arguments."""
    langs = tuple(s.strip().lower() for s in str(args.stt_langs).split(",") if s.strip())
    return TinyASROptions(
        worker_bin=args.stt_bin,
        model_dir=args.stt_tinyasr_model_dir,
        lang=args.stt_lang,
        langs=langs or ("ru", "en"),
        lid_model=base_opts.lid_model,
        lid_window_ms=base_opts.lid_window_ms,
        lid_min_prob=base_opts.lid_min_prob,
        threads=args.stt_threads,
        beam=args.stt_beam,
        low_cpu=args.stt_low_cpu,
        eou=args.stt_eou,
        eou_max_silence_ms=base_opts.eou_max_silence_ms,
        hotwords=base_opts.hotwords,
        context_score=base_opts.context_score,
    )


TINYASR_PLUGIN = SttBackendPlugin(
    name="tinyasr",
    factory=build_tinyasr_worker,
    default_options=default_tinyasr_options,
    parse_config=parse_tinyasr_config,
    format_config=format_tinyasr_config,
    register_cli_args=register_tinyasr_cli_args,
    options_from_cli=tinyasr_options_from_cli,
)
