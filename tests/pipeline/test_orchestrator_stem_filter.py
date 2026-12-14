from __future__ import annotations

import numpy as np
import soundfile as sf

from src.pipeline.orchestrator import _filter_audible_stems


def _write_wav(path: str, amplitude: float) -> None:
    data = amplitude * np.ones((22050, 2), dtype=np.float32)
    sf.write(path, data, 22050)


class TestFilterAudibleStems:
    def test_silent_stem_dropped(self, tmp_path) -> None:
        loud = str(tmp_path / "guitar.wav")
        quiet = str(tmp_path / "other.wav")
        _write_wav(loud, 0.2)
        _write_wav(quiet, 0.0)
        kept, skipped = _filter_audible_stems({"guitar": loud, "other": quiet})
        assert kept == {"guitar": loud}
        assert skipped == ["other"]

    def test_missing_files_kept(self) -> None:
        stems = {"guitar": "guitar.wav", "vocals": "vocals.wav"}
        kept, skipped = _filter_audible_stems(stems)
        assert kept == stems
        assert skipped == []

    def test_never_returns_empty(self, tmp_path) -> None:
        quiet = str(tmp_path / "other.wav")
        _write_wav(quiet, 0.0)
        kept, skipped = _filter_audible_stems({"other": quiet})
        assert kept == {"other": quiet}
        assert skipped == []
