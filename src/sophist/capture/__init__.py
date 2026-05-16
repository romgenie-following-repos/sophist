"""WASAPI loopback audio capture (Windows-only)."""

from .base import AudioCapture, AudioDevice, AudioFrame
from .vad import VadSegmenter
from .windows import WasapiLoopbackCapture

__all__ = ["AudioCapture", "AudioDevice", "AudioFrame", "VadSegmenter", "WasapiLoopbackCapture"]
