"""CPU-only streaming STT worker: Silero VAD reverse-gate + GigaAM-v4 dual-head ONNX.

Reads raw 16 kHz mono signed 16-bit LE PCM from stdin and emits NDJSON lines on stdout:
  {"type":"ready"}
  {"type":"partial","raw":"...","e2e":"...","ts":1.23}
  {"type":"voice_end","raw":"...","e2e":"...","ts":1.71}
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
warnings.filterwarnings("ignore")

import numpy as np
import torch
from gigaam.onnx_utils import OnnxGigaAMStreaming, load_onnx
from silero_vad import load_silero_vad

SAMPLE_RATE = 16000
FRAME_SAMPLES = 512  # 32 ms at 16 kHz (required by Silero VAD)
FRAME_BYTES = FRAME_SAMPLES * 2


def frame_level(frame: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(frame * frame)))
    return round(min(1.0, rms * 4.5), 3)


def mono_ns() -> int:
    return time.monotonic_ns()


def emit(payload: dict[str, Any]) -> None:
    try:
        sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    except BrokenPipeError:
        sys.exit(0)


def find_prefix(model_dir: Path) -> str:
    manifests = sorted(model_dir.glob("*manifest*.json"))
    if manifests:
        return manifests[0].name.removesuffix("_manifest.json").removesuffix(".manifest.json")
    encoders = sorted(model_dir.glob("*_encoder.onnx"))
    if encoders:
        return encoders[0].name.removesuffix("_encoder.onnx")
    raise FileNotFoundError(f"no GigaAM ONNX manifest or encoder found in {model_dir}")


def extract_heads(result: object) -> tuple[str, str]:
    if not isinstance(result, dict):
        return "", ""
    raw = result.get("raw")
    e2e = result.get("e2e")
    raw_text = raw.text if raw is not None and hasattr(raw, "text") else ""
    e2e_text = e2e.text if e2e is not None and hasattr(e2e, "text") else ""
    return raw_text, e2e_text


class StreamingPipeline:
    """Reverse Silero VAD gate feeding GigaAM-v4 dual-head streaming ONNX."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        model_dir = Path(args.model_dir)
        prefix = find_prefix(model_dir)
        self.sessions, self.cfg = load_onnx(str(model_dir), prefix)
        self.vad: Any = load_silero_vad(onnx=True)  # silero_vad stubs mis-type onnx=True wrapper
        self.runner = self._new_runner()

        self.onset_frames = max(1, round(args.onset_ms / 32))
        self.silence_frames = max(1, round(args.silence_ms / 32))
        self.preroll_frames = max(1, round(args.preroll_ms / 32))
        self.chunk_frames = max(1, round(args.chunk_ms / 32))

        self.preroll: collections.deque[np.ndarray] = collections.deque(maxlen=self.preroll_frames)
        self.pending: list[np.ndarray] = []
        self.active = False
        self.speech_streak = 0
        self.silence_streak = 0
        self.total_samples = 0
        self.raw_acc = ""
        self.e2e_acc = ""
        self._level_tick = 0
        self._level_nonzero = False

    def _new_runner(self) -> OnnxGigaAMStreaming:
        return OnnxGigaAMStreaming(self.cfg, self.sessions, future_context_ms=self.args.future_ms)

    def _reset_utterance(self) -> None:
        self.pending.clear()
        self.preroll.clear()
        self.active = False
        self.speech_streak = 0
        self.silence_streak = 0
        self.raw_acc = ""
        self.e2e_acc = ""
        self.vad.reset_states()
        reset = getattr(self.runner, "reset", None)
        if callable(reset):
            reset()
        else:
            self.runner = self._new_runner()

    def _ts(self) -> float:
        return round(self.total_samples / SAMPLE_RATE, 3)

    def _append_heads(self, result: object) -> bool:
        raw_delta, e2e_delta = extract_heads(result)
        changed = False
        if raw_delta:
            self.raw_acc += raw_delta
            changed = True
        if e2e_delta:
            self.e2e_acc += e2e_delta
            changed = True
        return changed

    def _feed_pending(self) -> None:
        if not self.pending:
            return
        packet = torch.from_numpy(np.concatenate(self.pending))
        self.pending.clear()
        t0 = mono_ns()
        partial = self.runner.transcribe_partial(packet)
        infer_ms = round((mono_ns() - t0) / 1e6, 2)
        if self._append_heads(partial):
            emit(
                {
                    "type": "partial",
                    "raw": self.raw_acc.strip(),
                    "e2e": self.e2e_acc.strip(),
                    "ts": self._ts(),
                    "mono_ns": mono_ns(),
                    "infer_ms": infer_ms,
                }
            )

    def _finish_utterance(self) -> None:
        if not self.active:
            return
        self._feed_pending()
        t0 = mono_ns()
        tail = self.runner.flush()
        infer_ms = round((mono_ns() - t0) / 1e6, 2)
        self._append_heads(tail)
        emit(
            {
                "type": "voice_end",
                "raw": self.raw_acc.strip(),
                "e2e": self.e2e_acc.strip(),
                "ts": self._ts(),
                "mono_ns": mono_ns(),
                "infer_ms": infer_ms,
            }
        )
        self._reset_utterance()

    def _emit_level(self, frame: np.ndarray, prob: float) -> None:
        self._level_tick += 1
        if self._level_tick % 2 != 0:
            return
        level = frame_level(frame)
        if self.active or level > 0.01:
            self._level_nonzero = True
            emit({"type": "level", "rms": level, "vad": round(prob, 3)})
        elif self._level_nonzero:
            self._level_nonzero = False
            emit({"type": "level", "rms": 0.0, "vad": 0.0})

    def process_frame(self, frame: np.ndarray) -> None:
        self.total_samples += len(frame)
        prob = float(self.vad(torch.from_numpy(frame), SAMPLE_RATE).item())
        is_speech = prob >= self.args.vad_threshold
        self._emit_level(frame, prob)

        if not self.active:
            self.preroll.append(frame)
            self.speech_streak = self.speech_streak + 1 if is_speech else 0
            if self.speech_streak >= self.onset_frames:
                self.active = True
                self.silence_streak = 0
                emit({"type": "voice_start", "ts": self._ts(), "mono_ns": mono_ns()})
                self.pending.extend(self.preroll)
                self.preroll.clear()
                self._feed_pending()
            return

        self.pending.append(frame)
        if is_speech:
            self.silence_streak = 0
        else:
            self.silence_streak += 1

        if len(self.pending) >= self.chunk_frames:
            self._feed_pending()

        if self.silence_streak >= self.silence_frames:
            self._finish_utterance()

    def close(self) -> None:
        self._finish_utterance()


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU GigaAM-v4 + Silero VAD streaming worker")
    parser.add_argument("--model-dir", default="models/gigaam-v4-320ms")
    parser.add_argument("--future-ms", type=int, default=320)
    parser.add_argument("--vad-threshold", type=float, default=0.5)
    parser.add_argument("--onset-ms", type=int, default=96)
    parser.add_argument("--silence-ms", type=int, default=480)
    parser.add_argument("--preroll-ms", type=int, default=192)
    parser.add_argument("--chunk-ms", type=int, default=96)
    args = parser.parse_args()

    reconf = getattr(sys.stdout, "reconfigure", None)
    if callable(reconf):
        reconf(encoding="utf-8")
    pipeline = StreamingPipeline(args)
    emit({"type": "ready"})

    stream = sys.stdin.buffer
    buf = bytearray()
    try:
        while True:
            chunk = stream.read(FRAME_BYTES)
            if not chunk:
                break
            buf.extend(chunk)
            while len(buf) >= FRAME_BYTES:
                raw = bytes(buf[:FRAME_BYTES])
                del buf[:FRAME_BYTES]
                frame = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                pipeline.process_frame(frame)
        pipeline.close()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
