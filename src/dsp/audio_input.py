"""Low-latency audio input streamer for capturing PCM audio frames."""

from __future__ import annotations

import queue
import time

import numpy as np


class AudioInputStreamer:
    """Manages low-latency real-time PCM audio input streams and ring buffers.

    Attributes:
        sample_rate: Audio sampling frequency in Hz (default 44100).
        block_size: Number of PCM samples per frame block (default 512).
        channels: Number of audio input channels (default 1).
        buffer_capacity_blocks: Maximum blocks allowed in queue before dropping.
    """

    def __init__(
        self,
        sample_rate: int = 44100,
        block_size: int = 512,
        channels: int = 1,
        buffer_capacity_blocks: int = 64,
    ) -> None:
        """Initialize the AudioInputStreamer instance."""
        self.sample_rate: int = sample_rate
        self.block_size: int = block_size
        self.channels: int = channels
        self.capacity: int = buffer_capacity_blocks
        self._buffer: queue.Queue[np.ndarray] = queue.Queue(
            maxsize=buffer_capacity_blocks
        )
        self._is_active: bool = False
        self._start_time: float = 0.0
        self.dropped_blocks_count: int = 0

    def start_stream(self) -> None:
        """Start capturing audio frames into the ring buffer."""
        self._is_active = True
        self._start_time = time.time()

    def stop_stream(self) -> None:
        """Stop audio streaming and clear buffered frames."""
        self._is_active = False
        while True:
            try:
                self._buffer.get_nowait()
            except queue.Empty:
                break

    def is_active(self) -> bool:
        """Check whether the audio streamer is actively running.

        Returns:
            True if streaming is active, False otherwise.
        """
        return self._is_active

    def write_audio_block(self, block: np.ndarray) -> None:
        """Push a raw PCM audio block into the internal ring buffer.

        Args:
            block: 1D or 2D floating point audio numpy array.

        Raises:
            ValueError: If input audio dimensions or data types are invalid.
        """
        if not isinstance(block, np.ndarray):
            raise ValueError("Input audio block must be a numpy ndarray")

        if block.ndim not in (1, 2):
            raise ValueError(
                f"Input audio block must be 1D or 2D array, got shape {block.shape}"
            )
        if block.shape[0] != self.block_size:
            raise ValueError(
                f"Expected block size {self.block_size}, got {block.shape[0]}"
            )
        if block.ndim == 2 and block.shape[1] != self.channels:
            raise ValueError(
                f"Expected channel count {self.channels}, got {block.shape[1]}"
            )

        block_float32 = block.astype(np.float32)
        try:
            self._buffer.put_nowait(block_float32)
        except queue.Full:
            self.dropped_blocks_count += 1
            try:
                self._buffer.get_nowait()
            except queue.Empty:
                pass
            try:
                self._buffer.put_nowait(block_float32)
            except queue.Full:
                pass

    def read_audio_block(self, timeout: float = 0.05) -> np.ndarray | None:
        """Pop the next available PCM audio block from the ring buffer.

        Args:
            timeout: Maximum wait duration in seconds.

        Returns:
            Audio block as numpy array float32, or None if buffer empty.
        """
        try:
            return self._buffer.get(timeout=timeout)
        except queue.Empty:
            return None

    def get_latency_ms(self) -> float:
        """Calculate single block latency in milliseconds.

        Returns:
            Latency in milliseconds (< 20ms for standard configurations).
        """
        return (self.block_size / self.sample_rate) * 1000.0

    def get_buffer_level(self) -> int:
        """Get the current count of buffered audio blocks.

        Returns:
            Number of queued audio blocks.
        """
        return self._buffer.qsize()

    def generate_synthetic_tone(
        self,
        frequency: float = 440.0,
        duration_seconds: float = 1.0,
        amplitude: float = 0.5,
    ) -> np.ndarray:
        """Generate synthetic PCM audio sine wave block for testing.

        Args:
            frequency: Target sine frequency in Hz.
            duration_seconds: Total duration of generated buffer.
            amplitude: Signal gain (0.0 to 1.0).

        Returns:
            Generated float32 numpy array.
        """
        total_samples = int(self.sample_rate * duration_seconds)
        t = np.linspace(0.0, duration_seconds, total_samples, endpoint=False)
        tone = amplitude * np.sin(2.0 * np.pi * frequency * t)
        return tone.astype(np.float32)


def get_default_streamer(
    sample_rate: int = 44100,
    block_size: int = 512,
) -> AudioInputStreamer:
    """Factory function to instantiate default audio input streamer.

    Args:
        sample_rate: Sampling frequency in Hz.
        block_size: PCM block size.

    Returns:
        Configured AudioInputStreamer instance.
    """
    return AudioInputStreamer(sample_rate=sample_rate, block_size=block_size)
