"""Unit tests for cross-platform audio sources (`src/adapters/audio/`)."""

from __future__ import annotations

import os
import threading
import time
import unittest
from pathlib import Path
from typing import Any, cast

from adapters.audio import (
    FRAME_SAMPLES,
    SAMPLE_RATE,
    SubprocessAudioSource,
    WindowsWasapiAudioSource,
    create_audio_source,
)
from adapters.stt import GigaAMOptions, SttCommonConfig, SubprocessSttWorker, create_stt_worker


class _FakeWasapiSettings:
    def __init__(self, *, auto_convert: bool = False) -> None:
        self.auto_convert = auto_convert


class _FakeRawInputStream:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.started = False
        self.stopped = False
        self.closed = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        self.closed = True


class _FakeSoundDevice:
    WasapiSettings = _FakeWasapiSettings

    def __init__(self, host_name: str = "Windows WASAPI") -> None:
        self._host_name = host_name
        self.last_stream: _FakeRawInputStream | None = None

    def query_devices(self, device: Any = None, kind: str | None = None) -> dict[str, Any]:
        del device, kind
        return {"hostapi": 0, "name": "Microphone"}

    def query_hostapis(self) -> list[dict[str, Any]]:
        return [{"name": self._host_name}]

    def RawInputStream(self, **kwargs: Any) -> _FakeRawInputStream:  # mirrors sounddevice API
        self.last_stream = _FakeRawInputStream(**kwargs)
        return self.last_stream


class AudioSourcesTest(unittest.TestCase):
    def test_factory_selects_ffmpeg_windows_wasapi_or_parec(self) -> None:
        file_src = create_audio_source(Path("sample.wav"), None, platform="win32")
        self.assertIsInstance(file_src, SubprocessAudioSource)
        assert isinstance(file_src, SubprocessAudioSource)
        self.assertEqual(file_src.cmd[0], "ffmpeg")

        win_src = create_audio_source(None, "2", platform="win32")
        self.assertIsInstance(win_src, WindowsWasapiAudioSource)

        lin_src = create_audio_source(None, "mic0", platform="linux")
        self.assertIsInstance(lin_src, SubprocessAudioSource)
        assert isinstance(lin_src, SubprocessAudioSource)
        self.assertEqual(lin_src.cmd[0], "parec")
        self.assertIn("mic0", lin_src.cmd)

    def test_windows_wasapi_enables_auto_convert_and_streams_pcm(self) -> None:
        fake_sd = _FakeSoundDevice("Windows WASAPI")
        src = WindowsWasapiAudioSource(device="1", sd_module=fake_sd)
        src.start()
        assert fake_sd.last_stream is not None
        kw = fake_sd.last_stream.kwargs
        self.assertEqual(kw["samplerate"], SAMPLE_RATE)
        self.assertEqual(kw["blocksize"], FRAME_SAMPLES)
        self.assertEqual(kw["dtype"], "int16")
        self.assertEqual(kw["device"], 1)
        self.assertIsInstance(kw["extra_settings"], _FakeWasapiSettings)
        self.assertTrue(kw["extra_settings"].auto_convert)

        payload = b"\x01\x02" * 512
        kw["callback"](memoryview(payload), 512, None, None)
        self.assertEqual(src.read(), payload)
        src.stop()
        self.assertTrue(fake_sd.last_stream.stopped)
        self.assertTrue(fake_sd.last_stream.closed)

    def test_wait_ready_works_cross_platform_with_pipe(self) -> None:
        r_fd, w_fd = os.pipe()
        worker = create_stt_worker(
            "gigaam",
            SttCommonConfig(startup_timeout_s=1.0),
            GigaAMOptions(Path("py"), Path("s.py"), Path("m")),
        )
        assert isinstance(worker, SubprocessSttWorker)

        class _FakeProc:
            stdin = None
            stderr = None
            stdout = os.fdopen(r_fd, "rb", buffering=0)

            def poll(self) -> int:
                return 0

        fake = _FakeProc()
        worker.worker_proc = cast(Any, fake)

        def _writer() -> None:
            time.sleep(0.05)
            os.write(w_fd, b'{"type":"ready"}\n')
            os.close(w_fd)

        t = threading.Thread(target=_writer, daemon=True)
        t.start()
        try:
            self.assertTrue(worker._wait_ready())
        finally:
            t.join(timeout=1.0)
            worker.stop()
            fake.stdout.close()


if __name__ == "__main__":
    unittest.main()
