"""WASAPI loopback audio capture on Windows.

This is the only supported capture path. Sophist runs on Windows. Period.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AudioFrame:
    """A small chunk of 16kHz mono float32 PCM audio."""

    pcm: bytes              # raw PCM bytes (float32 little-endian)
    sample_rate: int        # 16000 — normalized by the capture layer
    channels: int           # 1 — normalized by the capture layer
    timestamp_seconds: float  # monotonic seconds since capture start


@dataclass(frozen=True, slots=True)
class AudioDevice:
    index: int
    name: str
    is_loopback: bool
    is_default: bool
    sample_rate: int
    channels: int


class AudioCapture:
    """Interface implemented by capture/windows.py.

    Use `from .windows import WasapiLoopbackCapture` directly. There is no
    factory and no platform selection. This is a Windows app.
    """

    async def list_devices(self) -> list[AudioDevice]:
        raise NotImplementedError

    async def start(self, device_index: int | None) -> None:
        raise NotImplementedError

    async def stop(self) -> None:
        raise NotImplementedError

    def frames(self) -> AsyncIterator[AudioFrame]:
        raise NotImplementedError
