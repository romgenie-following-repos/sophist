"""WASAPI capture via PyAudioWPatch.

One class, two modes: `kind="loopback"` enumerates and opens system-audio
loopback devices (what the user hears); `kind="input"` enumerates and opens
regular input devices (microphones). PortAudio's `input=True` path drives
both — the only real difference is which subset of devices we surface to
the user.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import AsyncIterator
from typing import Any, Literal

import numpy as np
import structlog
from scipy.signal import resample_poly

from .base import AudioCapture, AudioDevice, AudioFrame

logger = structlog.get_logger(__name__)


def _resample_ratio(src: int, dst: int) -> tuple[int, int]:
    g = math.gcd(src, dst)
    return dst // g, src // g


class WasapiCapture(AudioCapture):
    def __init__(
        self,
        sample_rate: int = 16000,
        kind: Literal["loopback", "input"] = "loopback",
    ) -> None:
        self._sample_rate = sample_rate
        self._kind = kind
        try:
            import pyaudiowpatch as paw  # noqa: F811
        except ImportError:
            raise RuntimeError(
                "pyaudiowpatch not found. Run: uv sync"
            ) from None
        self._paw = paw
        self._pa: Any = paw.PyAudio()
        self._stream: Any | None = None
        self._queue: asyncio.Queue[AudioFrame | None] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._start_time: float = 0.0

    async def list_devices(self) -> list[AudioDevice]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._list_devices_sync)

    def _list_devices_sync(self) -> list[AudioDevice]:
        if self._kind == "loopback":
            return self._list_loopback_devices_sync()
        return self._list_input_devices_sync()

    def _list_loopback_devices_sync(self) -> list[AudioDevice]:
        try:
            default_info = self._pa.get_default_wasapi_loopback()
            default_idx = default_info["index"]
        except OSError:
            default_idx = -1

        devices: list[AudioDevice] = []
        try:
            for info in self._pa.get_loopback_device_info_generator():
                devices.append(
                    AudioDevice(
                        index=info["index"],
                        name=info["name"],
                        is_loopback=True,
                        is_default=(info["index"] == default_idx),
                        sample_rate=int(info["defaultSampleRate"]),
                        channels=info["maxInputChannels"],
                    )
                )
        except StopIteration:
            pass

        if not devices:
            raise RuntimeError(
                "No WASAPI loopback device found. Make sure you're running "
                "Windows 10+ and that an audio output device is enabled."
            )
        return devices

    def _list_input_devices_sync(self) -> list[AudioDevice]:
        try:
            default_info = self._pa.get_default_input_device_info()
            default_idx = default_info["index"]
        except OSError:
            default_idx = -1

        devices: list[AudioDevice] = []
        for i in range(self._pa.get_device_count()):
            info = self._pa.get_device_info_by_index(i)
            if info.get("maxInputChannels", 0) <= 0:
                continue
            # Skip loopback duplicates — pyaudiowpatch synthesizes a loopback
            # entry for every output device and tags it isLoopbackDevice=True.
            # Those belong to the loopback enumeration, not the mic one.
            if info.get("isLoopbackDevice", False):
                continue
            devices.append(
                AudioDevice(
                    index=info["index"],
                    name=info["name"],
                    is_loopback=False,
                    is_default=(info["index"] == default_idx),
                    sample_rate=int(info["defaultSampleRate"]),
                    channels=info["maxInputChannels"],
                )
            )
        if not devices:
            raise RuntimeError(
                "No WASAPI input device found. Make sure your microphone is "
                "plugged in and enabled in Windows sound settings."
            )
        return devices

    async def start(self, device_index: int | None) -> None:
        if self._stream is not None:
            raise RuntimeError("Capture already started. Call stop() first.")

        self._loop = asyncio.get_running_loop()
        self._queue = asyncio.Queue(maxsize=4096)

        if device_index is None:
            if self._kind == "loopback":
                try:
                    device_info = self._pa.get_default_wasapi_loopback()
                except OSError:
                    raise RuntimeError(
                        "No default WASAPI loopback device. Pick one explicitly "
                        "from the device list."
                    ) from None
            else:
                try:
                    device_info = self._pa.get_default_input_device_info()
                except OSError:
                    raise RuntimeError(
                        "No default WASAPI input device. Pick a microphone "
                        "explicitly from the device list."
                    ) from None
        else:
            device_info = self._pa.get_device_info_by_index(device_index)

        native_rate = int(device_info["defaultSampleRate"])
        native_channels = device_info["maxInputChannels"]
        device_name = device_info["name"]

        up, down = _resample_ratio(native_rate, self._sample_rate)

        self._start_time = time.monotonic()
        loop = self._loop
        queue = self._queue
        start_time = self._start_time
        target_rate = self._sample_rate
        paw = self._paw

        def _safe_enqueue(f: AudioFrame) -> None:
            """Enqueue a frame; silently drop if the consumer can't keep up."""
            try:
                queue.put_nowait(f)
            except asyncio.QueueFull:
                pass

        def _callback(
            in_data: bytes | None,
            frame_count: int,
            time_info: dict[str, float],
            status: int,
        ) -> tuple[None, int]:
            if in_data is None:
                return None, paw.paContinue

            samples = np.frombuffer(in_data, dtype=np.float32)
            if native_channels > 1:
                samples = samples.reshape(-1, native_channels).mean(axis=1)

            if native_rate != target_rate:
                samples = resample_poly(samples, up, down).astype(np.float32)

            frame = AudioFrame(
                pcm=samples.tobytes(),
                sample_rate=target_rate,
                channels=1,
                timestamp_seconds=time.monotonic() - start_time,
            )
            try:
                loop.call_soon_threadsafe(_safe_enqueue, frame)
            except RuntimeError:
                pass  # Event loop closed
            return None, paw.paContinue

        frames_per_buffer = int(native_rate * 0.020)

        self._stream = self._pa.open(
            format=paw.paFloat32,
            channels=native_channels,
            rate=native_rate,
            input=True,
            input_device_index=device_info["index"],
            frames_per_buffer=frames_per_buffer,
            stream_callback=_callback,
        )

        logger.info(
            "capture.started",
            kind=self._kind,
            device=device_name,
            native_rate=native_rate,
            native_channels=native_channels,
            output_rate=self._sample_rate,
        )

    async def stop(self) -> None:
        if self._stream is None:
            return
        self._stream.stop_stream()
        self._stream.close()
        self._stream = None
        if self._queue is not None:
            try:
                self._queue.put_nowait(None)
            except asyncio.QueueFull:
                pass
        logger.info("capture.stopped", kind=self._kind)

    async def frames(self) -> AsyncIterator[AudioFrame]:  # type: ignore[override]
        if self._queue is None:
            raise RuntimeError("Call start() before iterating frames().")
        while True:
            frame = await self._queue.get()
            if frame is None:
                break
            yield frame


# Deprecated alias kept for compat with existing imports. Remove in v0.2.
WasapiLoopbackCapture = WasapiCapture
