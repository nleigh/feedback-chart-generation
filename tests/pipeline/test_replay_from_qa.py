from __future__ import annotations

import json
import hashlib
import zipfile

import yaml
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from tests.package_fixtures import wav_bytes
from src.pipeline.health_check import verify_feedpak_archive

from src.pipeline.orchestrator import replay_from_qa
from src.pipeline.stage_checkpoint import record_stage
from src.pipeline.replay_lineage import capture_lineage


def _make_prior_job(output: Path, auxiliary: bool = False) -> dict[str, Any]:
    guitar_stem = output / "guitar.wav"
    guitar_stem.write_bytes(wav_bytes())
    vocals_stem = output / "vocals.wav"
    vocals_stem.write_bytes(wav_bytes())
    notes = [
        {"t": 0.0, "d": 0.25, "string": 0, "fret": 3, "time": 0.0, "sus": 0.25},
        {"t": 0.5, "d": 0.25, "string": 1, "fret": 5, "time": 0.5, "sus": 0.25},
    ]
    (output / "guitar_notes_pre_qa.json").write_text(json.dumps(notes))
    if auxiliary:
        (output / "piano_notes.json").write_text(
            json.dumps({"notes": [{"t": 0.1, "d": 0.2, "midi": 60}]})
        )
        (output / "lyrics.json").write_text(
            json.dumps({"lyrics": [{"t": 0.1, "d": 0.2, "w": "hello"}]})
        )
        record_stage(output, "whisperx", meta={"original_warning": "retained"})
    context = {
        "title": "Replay Song",
        "artist": "Replay Artist",
        "album": "Replay Album",
        "year": 2024,
        "duration": 1.0,
        "source_kind": "url",
    }
    context["prediction_lineage"] = capture_lineage(
        output,
        {"guitar": str(guitar_stem), "vocals": str(vocals_stem)},
        yaml.safe_dump(
            {
                "arrangements": [{"type": "piano"}, {"type": "vocals"}]
                if auxiliary
                else [],
                "model_provenance": [
                    {
                        "model_name": "GuitarTabCRNN",
                        "model_version": "original",
                        "checkpoint_sha256": "a" * 64,
                        "runtime": "torch-test",
                        "checkpoint_qualification": "unverified",
                    }
                ],
            }
        ),
        {"threshold": 0.5},
    )
    (output / "replay_context.json").write_text(json.dumps(context))
    record_stage(
        output, "demucs", files={"guitar": str(guitar_stem), "vocals": str(vocals_stem)}
    )
    record_stage(output, "crnn", meta={"note_count": 2})
    return {"notes": notes, "context": context}


class TestReplayFromQa:
    @pytest.mark.asyncio
    async def test_replay_skips_gpu_and_packages(self, tmp_path: Path) -> None:
        prior = tmp_path / "prior"
        prior.mkdir()
        made = _make_prior_job(prior)
        new_output = tmp_path / "replayed"

        async def fake_qa(audio_path: str, chart: Any, **kwargs: Any) -> Any:
            assert Path(audio_path).is_file()
            assert audio_path.startswith(str(new_output))
            return [{**note, "fret": note["fret"] + 1} for note in chart]

        events: list[str] = []

        async def callback(event_type: str, data: dict[str, object]) -> None:
            events.append(event_type)

        with patch(
            "src.pipeline.orchestrator.perform_qa_pass",
            new=AsyncMock(side_effect=fake_qa),
        ), patch(
            "src.pipeline.orchestrator._checkpoint_provenance",
            side_effect=AssertionError("Replay must not inspect current checkpoint"),
        ):
            feedpak = await replay_from_qa(
                str(prior),
                str(new_output),
                crnn_checkpoint_path="different-or-deleted-checkpoint.pt",
                progress_callback=callback,
                job_id="r" * 32,
            )

        assert Path(feedpak).is_file()
        with zipfile.ZipFile(feedpak) as archive:
            manifest = yaml.safe_load(archive.read("manifest.yaml"))
        assert manifest["model_provenance"][0]["checkpoint_sha256"] == "a" * 64
        saved_context = json.loads((new_output / "replay_context.json").read_text())
        assert saved_context == made["context"]
        second = await replay_from_qa(
            str(new_output), str(tmp_path / "replayed_again"), gemma_enabled=False
        )
        with zipfile.ZipFile(second) as archive:
            second_manifest = yaml.safe_load(archive.read("manifest.yaml"))
        assert second_manifest["model_provenance"] == manifest["model_provenance"]
        assert verify_feedpak_archive(Path(feedpak)) == []
        assert "replay_start" in events
        assert "qa_window" not in events
        assert "replay_complete" in events
        stages_path = new_output / "stages.json"
        assert stages_path.is_file()
        stages = json.loads(stages_path.read_text())
        assert stages["stages"]["demucs"]["meta"] == {"reused": True}
        assert stages["stages"]["qa"]["meta"]["status"] == "returned"
        qa_meta = stages["stages"]["qa"]["meta"]
        assert qa_meta["post_qa_sha256"] != qa_meta["pre_qa_sha256"]
        assert (
            json.loads((new_output / "guitar_notes_pre_qa.json").read_text())
            == made["notes"]
        )
        assert stages["stages"]["packaging"]["files"]["feedpak"] == feedpak
        assert made["context"]["title"] == "Replay Song"

    @pytest.mark.asyncio
    async def test_replay_requires_demucs_checkpoint(self, tmp_path: Path) -> None:
        prior = tmp_path / "empty"
        prior.mkdir()
        with pytest.raises(ValueError, match="Demucs checkpoint"):
            await replay_from_qa(str(prior), str(tmp_path / "out"))

    @pytest.mark.asyncio
    async def test_replay_requires_pre_qa_notes(self, tmp_path: Path) -> None:
        prior = tmp_path / "prior"
        prior.mkdir()
        stem = prior / "guitar.wav"
        stem.write_bytes(b"x")
        record_stage(prior, "demucs", files={"guitar": str(stem)})
        with pytest.raises(ValueError, match="pre-QA notes"):
            await replay_from_qa(str(prior), str(tmp_path / "out"))

    @pytest.mark.asyncio
    async def test_replay_requires_context(self, tmp_path: Path) -> None:
        prior = tmp_path / "prior"
        prior.mkdir()
        stem = prior / "guitar.wav"
        stem.write_bytes(b"x")
        record_stage(prior, "demucs", files={"guitar": str(stem)})
        (prior / "guitar_notes_pre_qa.json").write_text("[]")
        with pytest.raises(ValueError, match="replay context"):
            await replay_from_qa(str(prior), str(tmp_path / "out"))

    @pytest.mark.asyncio
    async def test_unresolved_provenance_does_not_publish(self, tmp_path: Path) -> None:
        prior = tmp_path / "prior"
        prior.mkdir()
        _make_prior_job(prior)
        context_path = prior / "replay_context.json"
        context = json.loads(context_path.read_text())
        context["prediction_lineage"]["model_provenance"] = []
        context_path.write_text(json.dumps(context))
        output = tmp_path / "output"
        with pytest.raises(ValueError, match="model_provenance"):
            await replay_from_qa(str(prior), str(output), gemma_enabled=False)
        assert list(output.glob("*.feedpak")) == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mutation", ["legacy", "notes", "stem", "policy"])
    async def test_replay_rejects_unbound_inputs_before_qa(
        self, tmp_path: Path, mutation: str
    ) -> None:
        prior = tmp_path / "prior"
        prior.mkdir()
        _make_prior_job(prior)
        context_path = prior / "replay_context.json"
        context = json.loads(context_path.read_text())
        if mutation == "legacy":
            del context["prediction_lineage"]
        elif mutation == "notes":
            (prior / "guitar_notes_pre_qa.json").write_text("[]")
        elif mutation == "stem":
            (prior / "guitar.wav").write_bytes(b"changed")
        else:
            context["prediction_lineage"]["decoder_policy"] = {}
        context_path.write_text(json.dumps(context))
        output = tmp_path / "replay"
        with patch(
            "src.pipeline.orchestrator.perform_qa_pass", new_callable=AsyncMock
        ) as qa:
            with pytest.raises(ValueError):
                await replay_from_qa(str(prior), str(output))
        qa.assert_not_called()
        assert not list(output.glob("*.feedpak"))
        assert not (output / "stems").exists()

    @pytest.mark.asyncio
    async def test_repeated_replay_retains_auxiliary_snapshots(
        self, tmp_path: Path
    ) -> None:
        prior = tmp_path / "prior"
        prior.mkdir()
        made = _make_prior_job(prior, auxiliary=True)
        original = {
            name: (prior / name).read_bytes()
            for name in ("piano_notes.json", "lyrics.json")
        }
        for index in range(2):
            output = tmp_path / f"replay-{index}"
            package = await replay_from_qa(str(prior), str(output), gemma_enabled=False)
            for name, data in original.items():
                assert (output / name).read_bytes() == data
            assert (
                json.loads((output / "replay_context.json").read_text())
                == made["context"]
            )
            with zipfile.ZipFile(package) as archive:
                assert (
                    json.loads(archive.read("arrangements/piano.json"))["notes"][0][
                        "pitch"
                    ]
                    == 60
                )
                assert (
                    json.loads(archive.read("arrangements/vocals.json"))["lyrics"][0][
                        "lyric"
                    ]
                    == "hello"
                )
            assert verify_feedpak_archive(Path(package)) == []
            stages = json.loads((output / "stages.json").read_text())["stages"]
            assert stages["whisperx"]["meta"]["original_warning"] == "retained"
            assert stages["whisperx"]["meta"]["reused"] is True
            prior = output

    @pytest.mark.asyncio
    @pytest.mark.parametrize("name", ["piano_notes.json", "lyrics.json"])
    @pytest.mark.parametrize("mutation", ["changed", "missing", "added"])
    async def test_auxiliary_integrity_failure_precedes_qa(
        self, tmp_path: Path, name: str, mutation: str
    ) -> None:
        prior = tmp_path / "prior"
        prior.mkdir()
        _make_prior_job(prior, auxiliary=mutation != "added")
        if mutation == "missing":
            (prior / name).unlink()
        else:
            (prior / name).write_text("[]")
        with patch(
            "src.pipeline.orchestrator.perform_qa_pass", new_callable=AsyncMock
        ) as qa:
            with pytest.raises(ValueError, match="auxiliary snapshot"):
                await replay_from_qa(str(prior), str(tmp_path / "replay"))
        qa.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "payload", ["invalid json", "null", "{}", '{"notes": [1]}']
    )
    async def test_matching_hash_does_not_hide_invalid_snapshot(
        self, tmp_path: Path, payload: str
    ) -> None:
        prior = tmp_path / "prior"
        prior.mkdir()
        made = _make_prior_job(prior, auxiliary=True)
        snapshot = prior / "piano_notes.json"
        snapshot.write_text(payload)
        made["context"]["prediction_lineage"]["auxiliary_sha256"][snapshot.name] = (
            hashlib.sha256(snapshot.read_bytes()).hexdigest()
        )
        (prior / "replay_context.json").write_text(json.dumps(made["context"]))
        with patch(
            "src.pipeline.orchestrator.perform_qa_pass", new_callable=AsyncMock
        ) as qa:
            with pytest.raises(ValueError):
                await replay_from_qa(str(prior), str(tmp_path / "replay"))
        qa.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("auxiliary", [False, True])
    async def test_v1_requires_no_unbound_auxiliary_files(
        self, tmp_path: Path, auxiliary: bool
    ) -> None:
        prior = tmp_path / "prior"
        prior.mkdir()
        made = _make_prior_job(prior, auxiliary=auxiliary)
        made["context"]["prediction_lineage"]["version"] = (
            "replay-prediction-lineage-v1"
        )
        del made["context"]["prediction_lineage"]["auxiliary_sha256"]
        (prior / "replay_context.json").write_text(json.dumps(made["context"]))
        if auxiliary:
            with pytest.raises(ValueError, match="auxiliary snapshot"):
                await replay_from_qa(
                    str(prior), str(tmp_path / "replay"), gemma_enabled=False
                )
        else:
            assert Path(
                await replay_from_qa(
                    str(prior), str(tmp_path / "replay"), gemma_enabled=False
                )
            ).is_file()

    @pytest.mark.asyncio
    async def test_unused_old_snapshot_is_not_added_to_replay(
        self, tmp_path: Path
    ) -> None:
        prior = tmp_path / "prior"
        prior.mkdir()
        made = _make_prior_job(prior, auxiliary=True)
        made["context"]["prediction_lineage"]["auxiliary_included"][
            "piano_notes.json"
        ] = False
        (prior / "replay_context.json").write_text(json.dumps(made["context"]))
        output = tmp_path / "replay"
        package = await replay_from_qa(str(prior), str(output), gemma_enabled=False)
        with zipfile.ZipFile(package) as archive:
            assert "arrangements/piano.json" not in archive.namelist()
            assert "arrangements/vocals.json" in archive.namelist()
        assert (output / "piano_notes.json").read_bytes() == (
            prior / "piano_notes.json"
        ).read_bytes()

    @pytest.mark.parametrize("kind", ["piano", "vocals"])
    def test_capture_requires_snapshot_for_included_arrangement(
        self, tmp_path: Path, kind: str
    ) -> None:
        made = _make_prior_job(tmp_path)
        with pytest.raises(
            ValueError, match="Included replay auxiliary snapshot is missing"
        ):
            capture_lineage(
                tmp_path,
                {
                    "guitar": str(tmp_path / "guitar.wav"),
                    "vocals": str(tmp_path / "vocals.wav"),
                },
                yaml.safe_dump(
                    {
                        "arrangements": [{"type": kind}],
                        "model_provenance": made["context"]["prediction_lineage"][
                            "model_provenance"
                        ],
                    }
                ),
                {"threshold": 0.5},
            )

    @pytest.mark.asyncio
    async def test_oversized_auxiliary_file_rejected_before_copy(
        self, tmp_path: Path
    ) -> None:
        prior = tmp_path / "prior"
        prior.mkdir()
        _make_prior_job(prior, auxiliary=True)
        (prior / "piano_notes.json").write_bytes(b"x" * (4 * 1024 * 1024 + 1))
        output = tmp_path / "replay"
        with pytest.raises(ValueError, match="exceeds 4 MiB"):
            await replay_from_qa(str(prior), str(output), gemma_enabled=False)
        assert not (output / "stems").exists()
