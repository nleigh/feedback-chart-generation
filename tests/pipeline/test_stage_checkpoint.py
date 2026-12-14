from __future__ import annotations

from pathlib import Path

import pytest

from src.pipeline.stage_checkpoint import (
    STAGES,
    clear_from,
    completed_stages,
    persist_file,
    read_stages,
    record_stage,
)


class TestStageCheckpoint:
    def test_record_and_read_roundtrip(self, tmp_path: Path) -> None:
        record_stage(tmp_path, "demucs", files={"guitar": "/tmp/g.wav"})
        stages = read_stages(tmp_path)
        assert stages["demucs"]["status"] == "done"
        assert stages["demucs"]["files"] == {"guitar": "/tmp/g.wav"}
        assert completed_stages(tmp_path) == ["demucs"]

    def test_completed_stages_follow_pipeline_order(self, tmp_path: Path) -> None:
        record_stage(tmp_path, "qa")
        record_stage(tmp_path, "demucs")
        assert completed_stages(tmp_path) == ["demucs", "qa"]

    def test_unknown_stage_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="Unknown stage"):
            record_stage(tmp_path, "nope")
        with pytest.raises(ValueError, match="Unknown stage"):
            clear_from(tmp_path, "nope")

    def test_clear_from_drops_stage_and_later(self, tmp_path: Path) -> None:
        for stage in ("demucs", "crnn", "qa"):
            record_stage(tmp_path, stage)
        dropped = clear_from(tmp_path, "crnn")
        assert dropped == ["crnn", "qa"]
        assert completed_stages(tmp_path) == ["demucs"]

    def test_read_missing_or_corrupt_returns_empty(self, tmp_path: Path) -> None:
        assert read_stages(tmp_path) == {}
        (tmp_path / "stages.json").write_text("not json", encoding="utf-8")
        assert read_stages(tmp_path) == {}

    def test_persist_file_copies_into_job_dir(self, tmp_path: Path) -> None:
        src = tmp_path / "guitar.wav"
        src.write_bytes(b"audio")
        persisted = persist_file(tmp_path / "job", src)
        assert Path(persisted).is_file()
        assert Path(persisted).read_bytes() == b"audio"

    def test_persist_file_missing_source(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            persist_file(tmp_path, tmp_path / "missing.wav")

    def test_can_replay_qa_when_demucs_and_crnn_done(self, tmp_path: Path) -> None:
        record_stage(tmp_path, "demucs", files={"guitar": "stems/guitar.wav"})
        record_stage(tmp_path, "crnn", meta={"note_count": 12})
        done = completed_stages(tmp_path)
        assert "demucs" in done and "crnn" in done
        assert STAGES.index("qa") > STAGES.index("crnn")
