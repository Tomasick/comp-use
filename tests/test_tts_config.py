"""CPU unit tests for `[tts]` config, CLI overrides, WAV/ovref cache, and `ov_ffi` ABI."""

from __future__ import annotations

import ctypes
import math
import struct
import tempfile
import unittest
import wave
from pathlib import Path

from adapters.tts.config import default_tts_config, parse_tts_config, validate_tts_config
from adapters.tts.ov_ffi import (
    OV_ABI_VERSION,
    OvInitParams,
    OvTtsParams,
    load_omnivoice_lib,
    prepare_pcm_s16le,
    read_ovref_cache,
    read_wav_mono_24k,
    write_ovref_cache,
)
from app.cli_args import build_harness_config, parse_cli_args, resolve_tts_config
from app.config import load_app_config
from core.prompt import build_system_prompt
from core.types import LetterboxSpec


class TtsConfigTests(unittest.TestCase):
    def test_parse_and_validate_tts_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = parse_tts_config(
                {
                    "enabled": True,
                    "backend": "omnivoice",
                    "num_step": 16,
                    "ref_audio": "voices/sample.wav",
                    "ref_text": "Привет мир",
                },
                root,
            )
            self.assertTrue(cfg.enabled)
            self.assertEqual(cfg.num_step, 16)
            self.assertEqual(cfg.ref_audio, (root / "voices" / "sample.wav").resolve())
            self.assertEqual(
                parse_tts_config({"lib_path": "auto"}, root).lib_path,
                default_tts_config(root).lib_path,
            )
            with self.assertRaises(ValueError):
                validate_tts_config(parse_tts_config({"num_step": 1}, root))
            with self.assertRaises(ValueError):
                validate_tts_config(parse_tts_config({"speed": 3.0}, root))
            with self.assertRaises(ValueError):
                parse_tts_config({"backend": "invalid"}, root)
            st_cfg = parse_tts_config(
                {
                    "backend": "supertonic",
                    "num_step": 5,
                    "speed": 1.1,
                    "style_path": "voices/custom.json",
                },
                root,
            )
            self.assertEqual(st_cfg.backend, "supertonic")
            self.assertEqual(st_cfg.num_step, 5)
            self.assertAlmostEqual(st_cfg.speed, 1.1)
            self.assertEqual(st_cfg.style_path, (root / "voices" / "custom.json").resolve())

    def test_public_default_disabled_and_no_tts_flag(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        pub = load_app_config(repo_root / "config.toml")
        self.assertFalse(pub.tts.enabled)
        args_off = parse_cli_args(["chat", "--no-tts"])
        self.assertFalse(resolve_tts_config(args_off).enabled)
        self.assertFalse(build_harness_config(args_off).tts_spoken_style)

    def test_cli_overrides_and_prompt_hint(self) -> None:
        args = parse_cli_args(
            ["chat", "--tts", "--tts-steps", "16", "--tts-backend", "openai_http"]
        )
        tts_cfg = resolve_tts_config(args)
        self.assertTrue(tts_cfg.enabled)
        self.assertEqual(tts_cfg.num_step, 16)
        self.assertEqual(tts_cfg.backend, "openai_http")
        hcfg = build_harness_config(args)
        self.assertTrue(hcfg.tts_spoken_style)

        box = LetterboxSpec(1536, 864, 1536, 864, 0, 0, 1.0)
        base_prompt = build_system_prompt(box, tts_spoken_style=False)
        tts_prompt = build_system_prompt(box, tts_spoken_style=True)
        self.assertNotIn("Spoken reply style", base_prompt)
        self.assertIn("Spoken reply style", tts_prompt)

    def test_wav_decode_and_ovref_cache_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "ref.wav"
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                frames = [
                    round(10000 * math.sin(2 * math.pi * 440 * i / 16000)) for i in range(16000)
                ]
                wf.writeframes(struct.pack(f"<{len(frames)}h", *frames))
            samples, duration_s = read_wav_mono_24k(wav_path)
            self.assertAlmostEqual(duration_s, 1.0, places=2)
            self.assertEqual(len(samples), 24000)

            cache_path = wav_path.with_suffix(".ovref")
            self.assertIsNone(read_ovref_cache(cache_path, wav_path, "tok.gguf"))
            write_ovref_cache(cache_path, wav_path, "tok.gguf", b"\x01\x00\x00\x00" * 8, 8)
            loaded = read_ovref_cache(cache_path, wav_path, "tok.gguf")
            self.assertEqual(loaded, (b"\x01\x00\x00\x00" * 8, 8))
            self.assertIsNone(read_ovref_cache(cache_path, wav_path, "other.gguf"))

    def test_prepare_pcm_s16le_normalizes_and_micro_fades(self) -> None:
        samples = [0.1] * 2400
        pcm = prepare_pcm_s16le(samples, sample_rate=24000)
        unpacked = struct.unpack(f"<{len(samples)}h", pcm)
        self.assertEqual(unpacked[0], 0)
        self.assertEqual(unpacked[-1], 0)
        self.assertAlmostEqual(unpacked[1200], round(0.4 * 32767), delta=2)

    def test_libomnivoice_abi_if_built(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        cfg = default_tts_config(repo_root)
        if not cfg.lib_path.is_file():
            self.skipTest("libomnivoice.so not built")
        lib = load_omnivoice_lib(cfg.lib_path)
        ver = lib.ov_version()
        self.assertTrue(ver)
        iparams = OvInitParams()
        lib.ov_init_default_params(ctypes.byref(iparams))
        self.assertEqual(iparams.abi_version, OV_ABI_VERSION)
        params = OvTtsParams()
        lib.ov_tts_default_params(ctypes.byref(params))
        self.assertEqual(params.abi_version, OV_ABI_VERSION)
        self.assertEqual(params.mg_num_step, 32)


if __name__ == "__main__":
    unittest.main()
