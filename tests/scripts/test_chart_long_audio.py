from __future__ import annotations

import json
from pathlib import Path
import subprocess
from unittest.mock import patch

from tests.studio.test_chart_studio import _create_sample_feedpak

import numpy as np
import pytest
import soundfile as sf

import scripts.chart_long_audio as chart_long_audio_mod
from src.audio.long_audio_splitter import find_ffmpeg


def _make_wav(path: Path, duration_sec: float = 14.0, sr: int = 22050) -> Path:
    t = np.linspace(
        0.0, duration_sec, int(duration_sec * sr), endpoint=False, dtype=np.float32
    )
    wave = 0.2 * np.sin(2.0 * np.pi * 220.0 * t)
    stereo = np.stack([wave, wave], axis=-1)
    sf.write(str(path), stereo, sr, subtype="PCM_16")
    return path


@pytest.mark.usefixtures("isolated_recipe_assets")
class TestChartLongAudioCLI:
    @pytest.mark.parametrize("removed", [False, True])
    def test_reject_changed_recipe_before_marking_complete(
        self, tmp_path: Path, removed: bool
    ) -> None:
        """An output cannot be reused if a model changed during transcription."""
        source = _make_wav(tmp_path / "source.wav", duration_sec=2.0)
        work = tmp_path / "work"
        model = tmp_path / "weights"
        model.write_bytes(b"first")
        real_run = subprocess.run

        def chart(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            if "src.pipeline.chart_song_cli" not in cmd:
                return real_run(cmd, **kwargs)
            part = Path(cmd[cmd.index("--work-dir") + 1])
            package = part / "example.feedpak"
            _create_sample_feedpak(package)
            (part / "chart_report.json").write_text(
                json.dumps({"feedpak": str(package)}), encoding="utf-8"
            )
            if removed:
                model.unlink()
            else:
                model.write_bytes(b"other")
            return subprocess.CompletedProcess(cmd, 0, stdout="")

        with (
            patch.object(chart_long_audio_mod.subprocess, "run", side_effect=chart),
            pytest.raises(RuntimeError, match="inputs changed"),
        ):
            chart_long_audio_mod.chart_long_audio(
                source, title="Example", work_dir=work, recipe_inputs=(model,)
            )
        manifest = json.loads((work / "long_audio_manifest.json").read_bytes())
        assert manifest["parts"][0]["status"] == "failed"
        assert manifest["parts"][0]["feedpak"] is None

    def test_musicxml_only_parts_are_verified_and_resumed(self, tmp_path: Path) -> None:
        source = _make_wav(tmp_path / "set.wav", duration_sec=2.0)
        work_dir = tmp_path / "work"
        calls = []
        run = subprocess.run

        def chart(cmd, **kwargs):
            if "src.pipeline.chart_song_cli" not in cmd:
                return run(cmd, **kwargs)
            calls.append(cmd)
            part = Path(cmd[cmd.index("--work-dir") + 1])
            artifact = part / "lead_tab.musicxml"
            artifact.write_text("<score-partwise/>", encoding="utf-8")
            (part / "chart_report.json").write_text(
                json.dumps({"feedpak": None, "musicxml": str(artifact), "notes": 1}),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(cmd, 0, stdout="ok")

        with patch.object(chart_long_audio_mod.subprocess, "run", side_effect=chart):
            first = chart_long_audio_mod.chart_long_audio(
                source, work_dir=work_dir, title="Set", exporters=("musicxml",)
            )
            assert first["parts"][0]["status"] == "completed"
            assert first["parts"][0]["feedpak"] is None
            second = chart_long_audio_mod.chart_long_audio(
                source, work_dir=work_dir, title="Set", exporters=("musicxml",)
            )
            assert second["parts"][0]["status"] == "resumed"

        assert len(calls) == 1
        manifest = work_dir / "long_audio_manifest.json"
        assert chart_long_audio_mod.verify_manifest_complete(manifest) == (True, [])
        artifact = Path(second["parts"][0]["artifacts"]["musicxml"]["path"])
        artifact.write_text("tampered", encoding="utf-8")
        ok, issues = chart_long_audio_mod.verify_manifest_complete(manifest)
        assert not ok and "SHA-256 mismatch" in issues[0]

    def test_plan_only_does_not_create_work_dir_or_segments(
        self, tmp_path: Path
    ) -> None:
        src = _make_wav(tmp_path / "concert.wav", duration_sec=14.0)
        work_dir = tmp_path / "work"
        result = chart_long_audio_mod.chart_long_audio(
            src,
            work_dir=work_dir,
            title="Concert",
            artist="Band",
            split_threshold_sec=10.0,
            min_segment_sec=5.0,
            target_segment_sec=7.0,
            max_segment_sec=9.0,
            split_mode="fixed",
            plan_only=True,
        )
        assert len(result["parts"]) == 2
        assert all(p["status"] == "planned" for p in result["parts"])
        assert not work_dir.exists()

    def test_split_only_exports_segments_and_manifest(self, tmp_path: Path) -> None:
        try:
            find_ffmpeg()
        except FileNotFoundError:
            pytest.skip("ffmpeg not installed")

        src = _make_wav(tmp_path / "set.wav", duration_sec=14.0)
        work_dir = tmp_path / "work"
        result = chart_long_audio_mod.chart_long_audio(
            src,
            work_dir=work_dir,
            title="Live Set",
            artist="Band",
            split_threshold_sec=10.0,
            min_segment_sec=5.0,
            target_segment_sec=7.0,
            max_segment_sec=9.0,
            split_mode="fixed",
            split_only=True,
        )
        assert len(result["parts"]) == 2
        assert all(p["status"] == "exported" for p in result["parts"])
        assert (work_dir / "long_audio_manifest.json").is_file()
        for part in result["parts"]:
            assert Path(part["segment_wav"]).is_file()

    def test_batch_charting_resumes_completed_parts_and_supports_parts_filter(
        self, tmp_path: Path
    ) -> None:
        try:
            find_ffmpeg()
        except FileNotFoundError:
            pytest.skip("ffmpeg not installed")

        src = _make_wav(tmp_path / "epic.wav", duration_sec=14.0)
        work_dir = tmp_path / "work"
        out_dir = tmp_path / "output"
        calls: list[list[str]] = []

        real_run = subprocess.run

        def _fake_chart_subprocess(
            cmd: list[str], **kwargs: object
        ) -> subprocess.CompletedProcess[str]:
            if "src.pipeline.chart_song_cli" not in cmd:
                return real_run(cmd, **kwargs)  # type: ignore[arg-type]
            calls.append(cmd)
            part_wd = Path(cmd[cmd.index("--work-dir") + 1])
            part_title = cmd[cmd.index("--title") + 1]
            out_root = Path(cmd[cmd.index("--output-dir") + 1])
            out_root.mkdir(parents=True, exist_ok=True)
            fake_pak = out_root / f"{part_title}.feedpak"
            _create_sample_feedpak(fake_pak)
            (part_wd / "chart_report.json").write_text(
                json.dumps({"feedpak": str(fake_pak), "notes": 42}),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

        with patch.object(
            chart_long_audio_mod.subprocess, "run", side_effect=_fake_chart_subprocess
        ):
            first = chart_long_audio_mod.chart_long_audio(
                src,
                work_dir=work_dir,
                output_dir=out_dir,
                title="Epic",
                artist="Artist",
                split_threshold_sec=10.0,
                min_segment_sec=5.0,
                target_segment_sec=7.0,
                max_segment_sec=9.0,
                split_mode="fixed",
                parts_spec="1",
            )
            assert len(calls) == 1
            assert first["summary"]["completed_parts"] == 1
            assert first["parts"][0]["status"] == "completed"
            assert first["parts"][1]["status"] == "skipped"

            second = chart_long_audio_mod.chart_long_audio(
                src,
                work_dir=work_dir,
                output_dir=out_dir,
                title="Epic",
                artist="Artist",
                split_threshold_sec=10.0,
                min_segment_sec=5.0,
                target_segment_sec=7.0,
                max_segment_sec=9.0,
                split_mode="fixed",
                resume=True,
            )
            assert len(calls) == 2
            assert second["parts"][0]["status"] == "resumed"
            assert second["parts"][1]["status"] == "completed"

            compact = chart_long_audio_mod.chart_long_audio(
                src,
                work_dir=work_dir,
                output_dir=out_dir,
                title="Epic",
                artist="Artist",
                split_threshold_sec=10.0,
                min_segment_sec=5.0,
                target_segment_sec=7.0,
                max_segment_sec=9.0,
                split_mode="fixed",
                parts_spec="1",
                compact_grips=True,
            )
            assert len(calls) == 3
            assert "--compact-grips" in calls[-1]
            assert compact["parts"][0]["status"] == "completed"
            assert second["summary"]["completed_parts"] == 2
            assert second["summary"]["failed_parts"] == 0

            natural_cmd = chart_long_audio_mod.build_chart_song_command(
                src,
                part_work_dir=work_dir / "p1",
                title="Epic",
                artist="Artist",
                natural_chords=True,
            )
            assert "--natural-chords" in natural_cmd

    def test_resume_rejects_changed_source_segment_and_artifact(self, tmp_path):
        source = _make_wav(tmp_path / "synthetic.wav")
        work = tmp_path / "work"
        real_run = subprocess.run
        calls = []
        make_report = True

        def chart(cmd, **kwargs):
            if "src.pipeline.chart_song_cli" not in cmd:
                return real_run(cmd, **kwargs)
            calls.append(cmd)
            part = Path(cmd[cmd.index("--work-dir") + 1])
            if make_report:
                artifact = part / "part.feedpak"
                _create_sample_feedpak(artifact)
                (part / "chart_report.json").write_text(
                    json.dumps({"feedpak": str(artifact)}), encoding="utf-8"
                )
            return subprocess.CompletedProcess(cmd, 0, stdout="")

        with patch.object(chart_long_audio_mod.subprocess, "run", side_effect=chart):
            opts = {"work_dir": work, "title": "Synthetic"}
            first = chart_long_audio_mod.chart_long_audio(source, **opts)["parts"][0]
            original_digest = first["segment_sha256"]
            audio, rate = sf.read(source)
            sf.write(source, -audio, rate)
            second = chart_long_audio_mod.chart_long_audio(source, **opts)["parts"][0]
            assert second["segment_sha256"] != original_digest
            assert len(calls) == 2
            Path(second["segment_wav"]).write_bytes(b"replacement")
            third = chart_long_audio_mod.chart_long_audio(source, **opts)["parts"][0]
            assert third["segment_sha256"] == second["segment_sha256"]
            forced = chart_long_audio_mod.chart_long_audio(
                source, overwrite_segments=True, **opts
            )["parts"][0]
            assert forced["segment_sha256"] == third["segment_sha256"]
            assert forced["status"] == "completed"
            Path(forced["feedpak"]).write_bytes(b"replacement")
            make_report = False
            fourth = chart_long_audio_mod.chart_long_audio(source, **opts)["parts"][0]
            assert len(calls) == 5
            assert fourth["status"] == "failed"
            assert not chart_long_audio_mod.verify_manifest_complete(
                work / "long_audio_manifest.json"
            )[0]

    def test_stop_on_error_raises_while_default_continues_remaining_parts(
        self, tmp_path: Path
    ) -> None:
        try:
            find_ffmpeg()
        except FileNotFoundError:
            pytest.skip("ffmpeg not installed")

        src = _make_wav(tmp_path / "fault.wav", duration_sec=14.0)
        work_dir = tmp_path / "work"

        real_run = subprocess.run

        def _failing_first(
            cmd: list[str], **kwargs: object
        ) -> subprocess.CompletedProcess[str]:
            if "src.pipeline.chart_song_cli" not in cmd:
                return real_run(cmd, **kwargs)  # type: ignore[arg-type]
            part_wd = Path(cmd[cmd.index("--work-dir") + 1])
            if part_wd.name.endswith("01"):
                return subprocess.CompletedProcess(cmd, 2, stdout="boom\n", stderr="")
            fake_pak = tmp_path / "part2.feedpak"
            _create_sample_feedpak(fake_pak)
            (part_wd / "chart_report.json").write_text(
                json.dumps({"feedpak": str(fake_pak), "notes": 10}),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

        with patch.object(
            chart_long_audio_mod.subprocess, "run", side_effect=_failing_first
        ):
            res = chart_long_audio_mod.chart_long_audio(
                src,
                work_dir=work_dir,
                title="Faulty",
                split_threshold_sec=10.0,
                min_segment_sec=5.0,
                target_segment_sec=7.0,
                max_segment_sec=9.0,
                split_mode="fixed",
                stop_on_error=False,
            )
            assert res["parts"][0]["status"] == "failed"
            assert res["parts"][1]["status"] == "completed"
            assert res["summary"]["failed_parts"] == 1
            assert res["summary"]["completed_parts"] == 1

            with pytest.raises(RuntimeError, match="Part 1 failed"):
                chart_long_audio_mod.chart_long_audio(
                    src,
                    work_dir=tmp_path / "work2",
                    title="Faulty",
                    split_threshold_sec=10.0,
                    min_segment_sec=5.0,
                    target_segment_sec=7.0,
                    max_segment_sec=9.0,
                    split_mode="fixed",
                    stop_on_error=True,
                )


def test_timeline_requires_complete_order_and_coverage() -> None:
    """Reject missing seams, truncated audio and oversized segments."""
    first = dict(index=1, total_parts=2, start_sec=0, end_sec=5, duration_sec=5)
    second = dict(index=2, total_parts=2, start_sec=5, end_sec=10, duration_sec=5)
    chart_long_audio_mod._check_timeline([first, second], 10)
    for change in (
        dict(index=1),
        dict(start_sec=6, duration_sec=4),
        dict(end_sec=9, duration_sec=4),
        dict(end_sec=650, duration_sec=645),
    ):
        with pytest.raises(ValueError):
            chart_long_audio_mod._check_timeline([first, {**second, **change}], 10)
