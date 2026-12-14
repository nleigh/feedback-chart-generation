"""Tests for src/dsp/audio_input.py."""

from __future__ import annotations

import numpy as np
import pytest

from src.dsp.audio_input import AudioInputStreamer, get_default_streamer


class TestAudioInputStreamer:
    """Test suite for AudioInputStreamer class."""

    def test_initialization_defaults(self) -> None:
        """Test default parameter initialization and ring buffer configuration."""
        streamer = AudioInputStreamer()
        assert streamer.sample_rate == 44100
        assert streamer.block_size == 512
        assert streamer.channels == 1
        assert not streamer.is_active()
        assert streamer.get_buffer_level() == 0

    def test_latency_calculation(self) -> None:
        """Test sub-20ms latency calculation."""
        streamer = AudioInputStreamer(sample_rate=44100, block_size=512)
        latency = streamer.get_latency_ms()
        assert latency < 20.0
        assert pytest.approx(latency, rel=1e-2) == 11.61

        streamer_48k = AudioInputStreamer(sample_rate=48000, block_size=512)
        assert streamer_48k.get_latency_ms() < 20.0

    def test_stream_lifecycle(self) -> None:
        """Test starting and stopping stream activity."""
        streamer = AudioInputStreamer()
        streamer.start_stream()
        assert streamer.is_active()

        dummy_block = np.zeros(512, dtype=np.float32)
        streamer.write_audio_block(dummy_block)
        assert streamer.get_buffer_level() == 1

        streamer.stop_stream()
        assert not streamer.is_active()
        assert streamer.get_buffer_level() == 0

    def test_read_write_buffer(self) -> None:
        """Test pushing and popping audio blocks from ring buffer."""
        streamer = AudioInputStreamer(block_size=256)
        block_in = np.random.randn(256).astype(np.float32)

        streamer.write_audio_block(block_in)
        block_out = streamer.read_audio_block(timeout=0.01)

        assert block_out is not None
        assert np.array_equal(block_in, block_out)

    def test_invalid_block_type_raises_error(self) -> None:
        """Test ValueError when passing invalid data type to write_audio_block."""
        streamer = AudioInputStreamer()
        with pytest.raises(
            ValueError, match="Input audio block must be a numpy ndarray"
        ):
            streamer.write_audio_block([1, 2, 3])  # type: ignore[arg-type]

    def test_write_audio_block_channel_mismatch_raises_value_error(self) -> None:
        """Test ValueError when passing a 2D block with mismatched channel count."""
        streamer = AudioInputStreamer(block_size=512, channels=1)
        mismatched_2d_block = np.zeros((512, 2), dtype=np.float32)
        with pytest.raises(ValueError, match="Expected channel count 1, got 2"):
            streamer.write_audio_block(mismatched_2d_block)

        valid_2d_block = np.zeros((512, 1), dtype=np.float32)
        streamer.write_audio_block(valid_2d_block)
        assert streamer.get_buffer_level() == 1

    def test_synthetic_tone_generation(self) -> None:
        """Test synthetic sine wave audio block generation."""
        streamer = AudioInputStreamer(sample_rate=44100)
        tone = streamer.generate_synthetic_tone(frequency=440.0, duration_seconds=0.5)

        assert isinstance(tone, np.ndarray)
        assert tone.dtype == np.float32
        assert len(tone) == int(44100 * 0.5)

    def test_get_default_streamer_factory(self) -> None:
        """Test factory function get_default_streamer."""
        streamer = get_default_streamer(sample_rate=48000, block_size=256)
        assert streamer.sample_rate == 48000
        assert streamer.block_size == 256

    def test_real_audio_callback_latency_benchmark(self) -> None:
        """Benchmark real-time audio callback execution and verify latency < 20ms."""
        import time

        for rate in (44100, 48000):
            streamer = AudioInputStreamer(sample_rate=rate, block_size=512)
            streamer.start_stream()

            callback_durations: list[float] = []
            num_blocks = 50
            dummy_pcm = np.random.randn(512).astype(np.float32)

            for _ in range(num_blocks):
                t_start = time.perf_counter()
                streamer.write_audio_block(dummy_pcm)
                block = streamer.read_audio_block(timeout=0.01)
                t_elapsed_ms = (time.perf_counter() - t_start) * 1000.0
                callback_durations.append(t_elapsed_ms)
                assert block is not None

            streamer.stop_stream()

            mean_cb_time = sum(callback_durations) / len(callback_durations)
            buffer_latency_ms = streamer.get_latency_ms()
            total_latency_estimate_ms = buffer_latency_ms + mean_cb_time

            assert buffer_latency_ms < 20.0
            assert mean_cb_time < 5.0
            assert total_latency_estimate_ms < 20.0

    def test_buffer_overflow_drops_oldest_block(self) -> None:
        """Test queue overflow dropping behavior when capacity is exceeded."""
        streamer = AudioInputStreamer(block_size=128, buffer_capacity_blocks=2)
        streamer.start_stream()

        block1 = np.ones(128, dtype=np.float32) * 1.0
        block2 = np.ones(128, dtype=np.float32) * 2.0
        block3 = np.ones(128, dtype=np.float32) * 3.0

        streamer.write_audio_block(block1)
        streamer.write_audio_block(block2)
        assert streamer.get_buffer_level() == 2
        assert streamer.dropped_blocks_count == 0

        streamer.write_audio_block(block3)
        assert streamer.dropped_blocks_count == 1
        assert streamer.get_buffer_level() == 2

        first_read = streamer.read_audio_block(timeout=0.01)
        second_read = streamer.read_audio_block(timeout=0.01)
        assert first_read is not None and np.allclose(first_read, 2.0)
        assert second_read is not None and np.allclose(second_read, 3.0)

    def test_read_empty_buffer_timeout_returns_none(self) -> None:
        """Test reading from an empty buffer times out and returns None."""
        streamer = AudioInputStreamer(block_size=256)
        result = streamer.read_audio_block(timeout=0.001)
        assert result is None

    def test_invalid_block_shape_raises_value_error(self) -> None:
        """Test ValueError when block has wrong shape or dimension."""
        streamer = AudioInputStreamer(block_size=512)
        wrong_size = np.zeros(256, dtype=np.float32)
        with pytest.raises(ValueError, match="Expected block size 512, got 256"):
            streamer.write_audio_block(wrong_size)

        wrong_ndim = np.zeros((512, 1, 1), dtype=np.float32)
        with pytest.raises(ValueError, match="must be 1D or 2D array"):
            streamer.write_audio_block(wrong_ndim)
