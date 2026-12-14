from __future__ import annotations

import torch

from src.agents.multimodal_qa import (
    MIN_QA_WINDOW_SEC,
    iter_qa_windows,
    window_audio_rms,
)


class TestIterQaWindows:
    def test_standard_tiling(self) -> None:
        windows = iter_qa_windows(80.0)
        assert windows[0] == (0.0, 10.0)
        assert windows[-1] == (72.0, 80.0)
        assert len(windows) == 10

    def test_trailing_sliver_absorbed(self) -> None:
        windows = iter_qa_windows(312.01)
        assert len(windows) == 39
        assert windows[-1] == (304.0, 312.01)
        for start, end in windows[:-1]:
            assert end - start >= MIN_QA_WINDOW_SEC

    def test_short_audio_single_window(self) -> None:
        assert iter_qa_windows(5.0) == [(0.0, 5.0)]

    def test_subsecond_audio_still_processed(self) -> None:
        assert iter_qa_windows(0.5) == [(0.0, 0.5)]

    def test_empty_audio_no_windows(self) -> None:
        assert iter_qa_windows(0.0) == []


class TestWindowAudioRms:
    def test_silence_is_zero(self) -> None:
        audio = torch.zeros(1, 22050)
        assert window_audio_rms(audio, 22050, 0.0, 1.0) == 0.0

    def test_tone_level(self) -> None:
        tone = 0.5 * torch.sin(2 * torch.pi * 440 * torch.arange(22050) / 22050)
        audio = tone.unsqueeze(0)
        rms = window_audio_rms(audio, 22050, 0.0, 1.0)
        assert abs(rms - 0.5 / (2**0.5)) < 0.01

    def test_empty_slice_is_zero(self) -> None:
        audio = torch.zeros(1, 22050)
        assert window_audio_rms(audio, 22050, 5.0, 5.0) == 0.0

    def test_slice_selects_window(self) -> None:
        audio = torch.zeros(1, 22050 * 2)
        audio[:, 22050:] = 0.4
        assert window_audio_rms(audio, 22050, 0.0, 1.0) == 0.0
        assert window_audio_rms(audio, 22050, 1.0, 2.0) > 0.1
