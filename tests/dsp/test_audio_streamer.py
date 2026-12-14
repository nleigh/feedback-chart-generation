"""Tests for src/dsp/audio_streamer.py alias."""

from __future__ import annotations

from src.dsp.audio_streamer import AudioInputStreamer, get_default_streamer


class TestAudioStreamerAlias:
    """Test suite verifying audio_streamer module alias behavior."""

    def test_imports(self) -> None:
        """Verify symbols exported by audio_streamer alias."""
        streamer = get_default_streamer()
        assert isinstance(streamer, AudioInputStreamer)
