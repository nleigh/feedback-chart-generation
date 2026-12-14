"""Audio streamer alias for backwards compatibility."""

from __future__ import annotations

from src.dsp.audio_input import AudioInputStreamer, get_default_streamer

__all__ = ["AudioInputStreamer", "get_default_streamer"]
