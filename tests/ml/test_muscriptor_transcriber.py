"""Unit tests for the MuScriptor wrapper and Phase-A corroboration dispatcher."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pretty_midi
import pytest
import soundfile as sf

from src.utils.hashing import file_sha256
from src.ml.muscriptor_transcriber import (
    MUSCRIPTOR_GUITAR_INSTRUMENTS,
    build_corroboration_rolls,
    build_muscriptor_command,
    fuse_stage1_probs_with_corroboration,
    fuse_stage1_probs_with_midi,
    has_cached_muscriptor_weights,
    is_muscriptor_available,
    parse_muscriptor_midi_notes,
    muscriptor_role_programs,
    resolve_muscriptor_model,
    transcribe_guitar_corroboration,
    transcribe_guitar_with_muscriptor,
)


@pytest.fixture
def named_weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Provide an offline Hugging Face revision for named-model cache tests."""
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(
        "src.ml.muscriptor_transcriber._runner_identity", lambda: {"runner": "fixture"}
    )
    repo = tmp_path / "models--MuScriptor--muscriptor-large"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs/main").write_text("fixture")
    weights = repo / "snapshots/fixture/model.safetensors"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"weights")
    return weights


def test_direct_runner_detects_same_size_module_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.ml.muscriptor_transcriber import _runner_identity

    launcher = tmp_path / "Scripts" / "muscriptor.exe"
    launcher.parent.mkdir()
    launcher.write_bytes(b"runner")
    module = (
        tmp_path / "Lib" / "site-packages" / "muscriptor" / "transcription_model.py"
    )
    module.parent.mkdir(parents=True)
    monkeypatch.setattr(
        "shutil.which", lambda name: str(launcher) if name == "muscriptor" else None
    )
    assert _runner_identity() is None
    module.write_bytes(b"first")
    original = _runner_identity()
    assert original is not None
    module.write_bytes(b"other")
    assert original != _runner_identity()


def test_external_runner_is_bound_to_midi(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.ml import muscriptor_transcriber as wrapper

    launcher = tmp_path / "uvx"
    launcher.write_bytes(b"first")
    checkpoint = tmp_path / "model.safetensors"
    checkpoint.write_bytes(b"fixture")
    monkeypatch.setattr(wrapper.shutil, "which", lambda name: str(launcher))
    monkeypatch.delenv("MUSCRIPTOR_UVX_VERSION", raising=False)
    commands = []

    def generate(cmd: list[str], **kwargs: object) -> MagicMock:
        commands.append(cmd)
        _write_sample_midi(Path(cmd[cmd.index("--output") + 1]))
        return MagicMock(returncode=0, stdout="")

    monkeypatch.setattr(wrapper.subprocess, "run", generate)

    def cached() -> bool:
        _, meta = transcribe_guitar_with_muscriptor(
            np.zeros(1600, dtype=np.float32),
            sample_rate=16000,
            model=str(checkpoint),
            cache_midi=tmp_path / "runner.mid",
        )
        return bool(meta["cached"])

    assert not cached() and not cached()
    monkeypatch.setenv("MUSCRIPTOR_UVX_VERSION", "0.4.0")
    assert not cached() and cached()
    assert "muscriptor==0.4.0" in commands[-1]
    config = checkpoint.with_name("config.json")
    config.write_text('{"version":1}')
    assert not cached() and cached()
    config.write_text('{"version":2}')
    assert not cached()
    launcher.write_bytes(b"other")
    assert not cached()
    monkeypatch.setenv("MUSCRIPTOR_UVX_VERSION", "0.4.1")
    assert not cached()
    monkeypatch.setenv("MUSCRIPTOR_UVX_VERSION", "latest")
    with pytest.raises(ValueError, match="exact"):
        cached()


def _write_sample_midi(path: Path) -> Path:
    pm = pretty_midi.PrettyMIDI()
    guitar = pretty_midi.Instrument(program=29, name="distorted electric guitar")
    guitar.notes.append(pretty_midi.Note(velocity=100, pitch=64, start=0.50, end=0.90))
    guitar.notes.append(pretty_midi.Note(velocity=90, pitch=67, start=1.20, end=1.60))
    guitar.notes.append(pretty_midi.Note(velocity=80, pitch=28, start=1.50, end=1.70))
    pm.instruments.append(guitar)

    clean_guitar = pretty_midi.Instrument(program=26, name="clean electric guitar")
    clean_guitar.notes.append(
        pretty_midi.Note(velocity=95, pitch=64, start=0.52, end=0.80)
    )
    pm.instruments.append(clean_guitar)

    piano = pretty_midi.Instrument(program=0, name="piano")
    piano.notes.append(pretty_midi.Note(velocity=85, pitch=60, start=0.80, end=1.10))
    pm.instruments.append(piano)

    drums = pretty_midi.Instrument(program=0, is_drum=True, name="drums")
    drums.notes.append(pretty_midi.Note(velocity=110, pitch=36, start=0.50, end=0.60))
    pm.instruments.append(drums)

    pm.write(str(path))
    return path


class TestMuscriptorHelpers:
    """Tests for availability checks, CLI construction, and MIDI parsing."""

    def test_duplicate_tempo_preserves_elapsed_ticks(self, tmp_path: Path) -> None:
        import mido

        path = tmp_path / "tempo.mid"
        midi = mido.MidiFile(type=1, ticks_per_beat=480)
        conductor = midi.add_track()
        conductor.append(mido.MetaMessage("set_tempo", time=480, tempo=600000))
        guitar = midi.add_track()
        guitar.append(mido.Message("program_change", program=29))
        guitar.append(mido.MetaMessage("set_tempo", time=480, tempo=600000))
        guitar.append(mido.Message("note_on", note=64, time=240))
        guitar.append(mido.Message("note_off", note=64, time=240))
        midi.save(path)
        notes, _ = parse_muscriptor_midi_notes(path)
        assert len(notes) == 1
        assert notes[0]["t"] == pytest.approx(0.8)
        assert notes[0]["d"] == pytest.approx(0.3)
        guitar[1].tempo = 400000
        midi.save(path)
        with pytest.raises(ValueError, match="Conflicting"):
            parse_muscriptor_midi_notes(path)

    def test_model_selection_preserves_explicit_zero_shot(self, tmp_path: Path) -> None:
        weights = tmp_path / "model.safetensors"
        with patch("src.ml.muscriptor_transcriber.DEFAULT_MUSCRIPTOR_LORA", weights):
            assert resolve_muscriptor_model("auto") == ("large", False)
            with pytest.raises(FileNotFoundError):
                resolve_muscriptor_model("muscriptor_lora")
            weights.write_bytes(b"checkpoint")
            assert resolve_muscriptor_model("auto") == (str(weights), True)
            assert resolve_muscriptor_model("large") == ("large", False)

    @pytest.mark.parametrize(
        ("mode", "expected"),
        [
            ("bypass_centered_or_unison", (29,)),
            ("bypass_mono_or_off", (29,)),
            ("copanned_fused_bypass_stereo", (29,)),
            ("off", (29,)),
            ("unknown", (29,)),
            ("cross_spectral_twin", (26, 29)),
            ("dominant_azimuth_channel", (26, 29)),
        ],
    )
    def test_role_policy(self, mode: str, expected: tuple[int, ...]) -> None:
        assert muscriptor_role_programs(mode) == expected

    def test_role_filter_precedes_deduplication(self, tmp_path: Path) -> None:
        midi = pretty_midi.PrettyMIDI()
        for program, onset in ((26, 0.48), (29, 0.50)):
            inst = pretty_midi.Instrument(program=program)
            inst.notes.append(pretty_midi.Note(100, 64, onset, onset + 0.3))
            midi.instruments.append(inst)
        path = tmp_path / "roles.mid"
        midi.write(str(path))
        notes, _ = parse_muscriptor_midi_notes(path, allowed_programs=(29,))
        assert len(notes) == 1
        assert notes[0]["t"] == pytest.approx(0.5)
        assert notes[0]["program"] == 29

    def test_build_command_prefers_uvx_with_guitar_instruments(
        self, tmp_path: Path
    ) -> None:
        audio = tmp_path / "guitar.wav"
        out_mid = tmp_path / "out.mid"
        with patch("src.ml.muscriptor_transcriber.shutil.which") as mock_which:
            mock_which.side_effect = lambda name: "/bin/uvx" if name == "uvx" else None
            cmd = build_muscriptor_command(audio, out_mid, model="large", beam_size=2)

        assert cmd[:4] == [
            "/bin/uvx",
            "--torch-backend=cu128",
            "muscriptor",
            "transcribe",
        ]
        assert "--detect-tempo" in cmd and "false" in cmd
        assert "--beam-size" in cmd and "2" in cmd
        assert "--instruments" in cmd and MUSCRIPTOR_GUITAR_INSTRUMENTS in cmd

    def test_has_cached_weights_detects_hf_snapshot(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        hub = tmp_path / "hub"
        snap = hub / "models--MuScriptor--muscriptor-large" / "snapshots" / "abc123"
        snap.mkdir(parents=True)
        (snap / "model.safetensors").write_bytes(b"stub")
        monkeypatch.setenv("HF_HUB_CACHE", str(hub))

        assert has_cached_muscriptor_weights("large") is True
        assert has_cached_muscriptor_weights("medium") is False

    def test_is_available_requires_runner_and_cache_or_token(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty_hub"))
        monkeypatch.setenv("HF_HOME", str(tmp_path / "empty_hf"))
        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)

        with patch(
            "src.ml.muscriptor_transcriber.shutil.which", return_value="/bin/uvx"
        ):
            assert is_muscriptor_available("large") is False
            monkeypatch.setenv("HF_TOKEN", "hf_dummy")
            assert is_muscriptor_available("large") is True

    def test_parse_midi_dedups_and_filters_drums_and_pitch_range(
        self, tmp_path: Path
    ) -> None:
        mid = _write_sample_midi(tmp_path / "sample.mid")
        notes_guitar, counts = parse_muscriptor_midi_notes(
            mid, origin_sec=2.0, guitar_programs_only=True
        )
        assert [n["midi"] for n in notes_guitar] == [64, 67]
        assert notes_guitar[0]["t"] == pytest.approx(2.5)
        assert notes_guitar[0]["d"] == pytest.approx(0.4)
        assert notes_guitar[0]["source"] == "muscriptor"
        assert counts["29:distorted electric guitar"] == 3
        assert counts["26:clean electric guitar"] == 1

        notes_all, _ = parse_muscriptor_midi_notes(
            mid, origin_sec=0.0, guitar_programs_only=False
        )
        assert [n["midi"] for n in notes_all] == [64, 60, 67]


class TestMuscriptorTranscriptionAndDispatch:
    """Tests for subprocess transcription and auto fallback corroboration."""

    def test_lora_cache_binds_audio_model_routing_and_origin(
        self, tmp_path: Path, named_weights: Path
    ) -> None:
        weights = tmp_path / "model.safetensors"
        weights.write_bytes(b"checkpoint")
        wav = tmp_path / "lead.wav"
        sf.write(wav, np.zeros(1600), 16000)

        def fake_run(cmd: list[str], **kwargs: object) -> MagicMock:
            del kwargs
            assert cmd[cmd.index("--model") + 1] == str(weights)
            assert cmd[cmd.index("--instruments") + 1] == (
                "clean_electric_guitar,distorted_electric_guitar"
            )
            midi = pretty_midi.PrettyMIDI()
            for program, pitch in ((26, 60), (29, 67)):
                inst = pretty_midi.Instrument(program=program)
                inst.notes.append(pretty_midi.Note(100, pitch, 0.0, 0.05))
                midi.instruments.append(inst)
            midi.write(cmd[cmd.index("--output") + 1])
            return MagicMock(returncode=0, stdout="")

        with (
            patch("src.ml.muscriptor_transcriber.DEFAULT_MUSCRIPTOR_LORA", weights),
            patch("src.ml.muscriptor_transcriber.shutil.which", return_value="uvx"),
            patch(
                "src.ml.muscriptor_transcriber.subprocess.run", side_effect=fake_run
            ) as run,
        ):
            kwargs = dict(
                cache_dir=tmp_path, separator_mode="bypass_centered_or_unison"
            )
            notes, meta = transcribe_guitar_corroboration(wav, **kwargs)
            assert [n["midi"] for n in notes] == [67]
            assert meta["backend"] == "muscriptor_lora"
            selected, _ = parse_muscriptor_midi_notes(meta["midi_path"])
            assert [n["midi"] for n in selected] == [67]
            transcribe_guitar_corroboration(wav, **kwargs)
            assert run.call_count == 1
            notes, _ = transcribe_guitar_corroboration(
                wav, cache_dir=tmp_path, separator_mode="cross_spectral_twin"
            )
            assert [n["midi"] for n in notes] == [60, 67]
            shifted, meta = transcribe_guitar_corroboration(wav, origin_sec=4, **kwargs)
            assert shifted[0]["t"] == 4.0
            selected, _ = parse_muscriptor_midi_notes(meta["midi_path"])
            assert selected[0]["t"] == 0.0
            weights.write_bytes(b"new checkpoint")
            transcribe_guitar_corroboration(wav, **kwargs)
            sf.write(wav, np.zeros(3200), 16000)
            transcribe_guitar_corroboration(wav, **kwargs)
            assert run.call_count == 5

    def test_failed_subprocess_cannot_publish_partial_cache(
        self, tmp_path: Path
    ) -> None:
        wav = tmp_path / "lead.wav"
        sf.write(wav, np.zeros(1600), 16000)
        cache = tmp_path / "cache.mid"

        def fail(cmd: list[str], **kwargs: object) -> MagicMock:
            del kwargs
            _write_sample_midi(Path(cmd[cmd.index("--output") + 1]))
            return MagicMock(returncode=1, stdout="interrupted")

        with (
            patch("src.ml.muscriptor_transcriber.shutil.which", return_value="uvx"),
            patch("src.ml.muscriptor_transcriber.subprocess.run", side_effect=fail),
            pytest.raises(RuntimeError, match="interrupted"),
        ):
            transcribe_guitar_with_muscriptor(wav, cache_midi=cache)
        assert not cache.exists()

    def test_transcribe_uses_phase_safe_mono_and_cache(
        self, tmp_path: Path, named_weights: Path
    ) -> None:
        sr = 16000
        t = np.linspace(0.0, 0.25, sr // 4, dtype=np.float32)
        wave = np.stack(
            [np.sin(2 * np.pi * 440.0 * t), -np.sin(2 * np.pi * 440.0 * t)], axis=-1
        )
        wav_path = tmp_path / "inverted.wav"
        sf.write(str(wav_path), wave, sr)
        cache_mid = tmp_path / "cached.mid"

        def _fake_run(cmd: list[str], **_kwargs: object) -> MagicMock:
            out_idx = cmd.index("--output") + 1
            _write_sample_midi(Path(cmd[out_idx]))
            res = MagicMock()
            res.returncode = 0
            res.stdout = ""
            return res

        with (
            patch(
                "src.ml.muscriptor_transcriber.shutil.which", return_value="/bin/uvx"
            ),
            patch(
                "src.ml.muscriptor_transcriber.subprocess.run", side_effect=_fake_run
            ) as mock_run,
        ):
            notes1, meta1 = transcribe_guitar_with_muscriptor(
                wav_path, cache_midi=cache_mid, guitar_only=True
            )
            notes2, meta2 = transcribe_guitar_with_muscriptor(
                wav_path, cache_midi=cache_mid, guitar_only=True
            )

        assert mock_run.call_count == 1
        assert len(notes1) == 2
        assert meta1["cached"] is False
        assert meta2["cached"] is True
        assert notes2 == notes1

        flac = tmp_path / "rewrapped.flac"
        stereo, rate = sf.read(wav_path, dtype="int16")
        sf.write(flac, stereo, rate, subtype="PCM_16")
        with patch("subprocess.run", side_effect=_fake_run) as invoke:

            def cached(path: Path, phase_safe: bool = True) -> bool:
                return bool(
                    transcribe_guitar_with_muscriptor(
                        path, cache_midi=cache_mid, phase_safe=phase_safe
                    )[1]["cached"]
                )

            assert cached(flac)
            sf.write(flac, stereo[:, ::-1], rate, subtype="PCM_16")
            assert not cached(flac)
            sf.write(flac, stereo, rate // 2, subtype="PCM_16")
            assert not cached(flac)
            sf.write(flac, stereo, rate, subtype="PCM_16")
            assert not cached(flac, False) and cached(flac, False)
            assert not cached(wav_path, False)
            assert invoke.call_count == 4

        with (
            patch("src.ml.muscriptor_transcriber.shutil.which", return_value="uvx"),
            patch(
                "src.ml.muscriptor_transcriber.subprocess.run", side_effect=_fake_run
            ) as rerun,
        ):
            cache_mid.write_bytes(b"x" * cache_mid.stat().st_size)
            transcribe_guitar_with_muscriptor(wav_path, cache_midi=cache_mid)
            named_weights.write_bytes(b"changed")
            transcribe_guitar_with_muscriptor(wav_path, cache_midi=cache_mid)
            sf.write(wav_path, wave * 0.5, sr)
            transcribe_guitar_with_muscriptor(wav_path, cache_midi=cache_mid)
            transcribe_guitar_with_muscriptor(
                wav_path, cache_midi=cache_mid, beam_size=2
            )
            cache_mid.with_suffix(".mid.receipt.json").write_text("{")
            transcribe_guitar_with_muscriptor(
                wav_path, cache_midi=cache_mid, beam_size=2
            )
            assert rerun.call_count == 5

    def test_corroboration_auto_prefers_muscriptor_and_caches_json(
        self, tmp_path: Path, named_weights: Path
    ) -> None:
        wav_path = tmp_path / "lead.wav"
        sf.write(wav_path, np.zeros(441), 44100)
        fake_notes = [{"t": 1.0, "d": 0.3, "midi": 64, "source": "muscriptor"}]
        fake_meta = {"enabled": True, "backend": "muscriptor_large", "note_count": 1}

        def transcribe(*args: object, cache_midi: Path, **kwargs: object):
            _write_sample_midi(cache_midi)
            return fake_notes, dict(
                fake_meta,
                midi_path=str(cache_midi),
                midi_sha256=file_sha256(cache_midi),
            )

        with (
            patch(
                "src.ml.muscriptor_transcriber.is_muscriptor_available",
                return_value=True,
            ),
            patch(
                "src.ml.muscriptor_transcriber.transcribe_guitar_with_muscriptor",
                side_effect=transcribe,
            ) as mock_ms,
        ):
            notes1, meta1 = transcribe_guitar_corroboration(
                wav_path,
                corroborator="auto",
                muscriptor_model="large",
                cache_dir=tmp_path,
            )
            notes2, meta2 = transcribe_guitar_corroboration(
                wav_path,
                corroborator="auto",
                muscriptor_model="large",
                cache_dir=tmp_path,
            )

            assert mock_ms.call_count == 1
            flac = tmp_path / "lead.flac"
            sf.write(flac, np.zeros(441), 44100, subtype="PCM_16")
            replay, hit = transcribe_guitar_corroboration(
                flac, muscriptor_model="large", cache_dir=tmp_path
            )
            assert replay == notes1 and hit["cache_reason"] == "equivalent PCM"
            assert hit["source"]["file_sha256"] == file_sha256(wav_path)
            assert hit["request_file_sha256"] == file_sha256(flac)
            assert hit["request_path"] == str(flac.resolve())
            midi = Path(meta1["midi_path"])
            midi.write_bytes(b"x" * midi.stat().st_size)
            transcribe_guitar_corroboration(
                wav_path, muscriptor_model="large", cache_dir=tmp_path
            )
            assert mock_ms.call_count == 2
            note_cache = next(tmp_path.glob("muscriptor_large_*_notes.json"))
            payload = json.loads(note_cache.read_bytes())
            payload["notes"][0]["midi"] = 65
            note_cache.write_text(json.dumps(payload))
            repaired, _ = transcribe_guitar_corroboration(
                wav_path, muscriptor_model="large", cache_dir=tmp_path
            )
            assert repaired == fake_notes
            assert mock_ms.call_count == 3
            from src.ml import muscriptor_transcriber as wrapper

            read = wrapper._read_notes

            def swap(path: Path, identity: dict[str, Any]) -> Any:
                result = read(path, identity)
                sf.write(flac, np.ones(441), 44100, subtype="PCM_16")
                return result

            with (
                patch.object(wrapper, "_read_notes", side_effect=swap),
                pytest.raises(ValueError, match="changed during cache read"),
            ):
                transcribe_guitar_corroboration(
                    flac, muscriptor_model="large", cache_dir=tmp_path
                )
        assert notes1 == fake_notes
        assert notes2 == fake_notes
        assert meta1["backend"] == "muscriptor_large"
        assert meta2["cached"] is True
        assert len(list(tmp_path.glob("muscriptor_large_*_notes.json"))) == 1

    def test_yourmt3_cache_requires_stable_inputs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from src.ml import muscriptor_transcriber as mt

        audio = tmp_path / "source.wav"
        sf.write(audio, np.zeros(441), 44100)
        weights = tmp_path / "model.ckpt"
        weights.write_bytes(b"one")
        monkeypatch.setattr(mt, "discover_yourmt3_checkpoint", lambda: weights)
        monkeypatch.setattr(mt, "is_yourmt3_available", lambda path: True)
        monkeypatch.setattr(mt, "unload_yourmt3_model", lambda: None)
        monkeypatch.setattr(mt, "yourmt3_runtime", lambda: None)
        monkeypatch.setattr(
            mt,
            "transcribe_guitar_with_yourmt3",
            lambda *a, **kw: ([], {"note_count": 0}),
        )

        def run(origin: float = 0.0) -> bool:
            _, meta = transcribe_guitar_corroboration(
                audio, corroborator="yourmt3", cache_dir=tmp_path, origin_sec=origin
            )
            return bool(meta["cached"])

        assert not run() and not run()
        assert not list(tmp_path.glob("*.json"))
        monkeypatch.setattr(mt, "yourmt3_runtime", lambda: {"device": "cpu"})
        assert not run() and run()
        assert not run(1.0)
        weights.write_bytes(b"two")
        assert not run()
        monkeypatch.setattr(mt, "yourmt3_runtime", lambda: {"device": "cuda"})
        assert not run()
        before = set(tmp_path.glob("*.json"))

        def replace_weights(
            *args: object, **kwargs: object
        ) -> tuple[list[object], dict[str, int]]:
            weights.write_bytes(b"new")
            return [], {"note_count": 0}

        monkeypatch.setattr(mt, "transcribe_guitar_with_yourmt3", replace_weights)
        original_read = mt._read_notes
        with patch.object(mt, "_read_notes") as read:

            def replace_after_read(path: Path, identity: dict[str, object]) -> object:
                result = original_read(path, identity)
                assert result is not None
                weights.write_bytes(b"old")
                return result

            read.side_effect = replace_after_read
            with pytest.raises(ValueError, match="inputs changed"):
                run()
        with pytest.raises(ValueError, match="inputs changed"):
            run(2.0)
        assert set(tmp_path.glob("*.json")) == before

    def test_corroboration_auto_falls_back_to_yourmt3_on_muscriptor_error(
        self, tmp_path: Path
    ) -> None:
        wav_path = tmp_path / "lead.wav"
        sf.write(wav_path, np.zeros(441), 44100)
        ymt_notes = [{"t": 0.5, "d": 0.2, "midi": 60, "source": "yourmt3"}]
        ymt_meta = {"backend": "yourmt3_yptf_moe_nops", "note_count": 1}
        checkpoint = tmp_path / "yourmt3.ckpt"
        checkpoint.write_bytes(b"weights")

        with (
            patch(
                "src.ml.muscriptor_transcriber.DEFAULT_MUSCRIPTOR_LORA",
                tmp_path / "absent.safetensors",
            ),
            patch(
                "src.ml.muscriptor_transcriber.is_muscriptor_available",
                return_value=True,
            ),
            patch(
                "src.ml.muscriptor_transcriber.transcribe_guitar_with_muscriptor",
                side_effect=RuntimeError("403 gated"),
            ),
            patch(
                "src.ml.muscriptor_transcriber.is_yourmt3_available", return_value=True
            ),
            patch(
                "src.ml.muscriptor_transcriber.discover_yourmt3_checkpoint",
                return_value=checkpoint,
            ),
            patch(
                "src.ml.muscriptor_transcriber.transcribe_guitar_with_yourmt3",
                return_value=(ymt_notes, ymt_meta),
            ),
            patch("src.ml.muscriptor_transcriber.unload_yourmt3_model") as mock_unload,
            patch(
                "src.ml.muscriptor_transcriber.yourmt3_runtime",
                return_value={"device": "cpu"},
            ),
        ):
            notes, meta = transcribe_guitar_corroboration(
                wav_path, corroborator="auto", cache_dir=tmp_path
            )
            _, replay = transcribe_guitar_corroboration(
                wav_path, corroborator="auto", cache_dir=tmp_path
            )
            receipt = next(tmp_path.glob("yourmt3_*_notes.json"))
            assert "403 gated" not in receipt.read_text()
            receipt.write_text("{")
            repaired, _ = transcribe_guitar_corroboration(
                wav_path, corroborator="auto", cache_dir=tmp_path
            )
            assert repaired == ymt_notes
            original_stat = wav_path.stat()
            sf.write(wav_path, np.ones(441), 44100)
            os.utime(
                wav_path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns)
            )
            _, changed = transcribe_guitar_corroboration(
                wav_path, corroborator="auto", cache_dir=tmp_path
            )

        assert notes == ymt_notes
        assert meta["backend"] == "yourmt3_yptf_moe_nops"
        assert "403 gated" in meta["muscriptor_fallback_reason"]
        assert replay["cached"] is True
        assert (
            changed["cache_identity"]["audio"]["pcm_sha256"]
            != replay["cache_identity"]["audio"]["pcm_sha256"]
        )
        assert mock_unload.call_count == 3
        assert len(list(tmp_path.glob("yourmt3_*_notes.json"))) == 2

    def test_role_aware_cache_rejects_changed_selected_midi(
        self, tmp_path: Path, named_weights: Path
    ) -> None:
        wav_path = tmp_path / "lead.wav"
        sf.write(wav_path, np.zeros(441), 44100)
        checkpoint = tmp_path / "role-aware.safetensors"
        checkpoint.write_bytes(b"weights")

        def generate(*args: object, cache_midi: Path, **kwargs: object):
            _write_sample_midi(cache_midi)
            return [dict(t=0.2, d=0.3, midi=62)], {
                "midi_sha256": file_sha256(cache_midi)
            }

        with (
            patch("src.ml.muscriptor_transcriber.DEFAULT_MUSCRIPTOR_LORA", checkpoint),
            patch(
                "src.ml.muscriptor_transcriber.is_muscriptor_available",
                return_value=True,
            ),
            patch(
                "src.ml.muscriptor_transcriber.transcribe_guitar_with_muscriptor",
                side_effect=generate,
            ) as transcribe,
        ):
            _, first = transcribe_guitar_corroboration(wav_path, cache_dir=tmp_path)
            _, replay = transcribe_guitar_corroboration(wav_path, cache_dir=tmp_path)
            assert replay["cached"] is True
            selected = Path(first["midi_path"])
            selected.write_bytes(b"changed")
            _, regenerated = transcribe_guitar_corroboration(
                wav_path, cache_dir=tmp_path
            )
            assert regenerated["midi_sha256"] == first["midi_sha256"]
            assert transcribe.call_count == 2

    def test_corroboration_off_returns_empty(self, tmp_path: Path) -> None:
        notes, meta = transcribe_guitar_corroboration(
            tmp_path / "lead.wav", corroborator="off"
        )
        assert notes == []
        assert meta["enabled"] is False
        assert meta["backend"] == "off"


class TestStage1ProbabilityFusion:
    """Tests for Bayesian log-odds fusion between Stage-1 rolls and MuScriptor."""

    def test_fuse_boosts_corroborated_and_damps_uncorroborated_onsets(self) -> None:
        n_frames = 200
        reg_on = np.full((n_frames, 88), 0.01, dtype=np.float32)
        frame = np.full((n_frames, 88), 0.02, dtype=np.float32)
        p_agreed = 64 - 21
        p_bleed = 60 - 21
        p_konly = 67 - 21

        reg_on[50, p_agreed] = 0.16
        frame[50:80, p_agreed] = 0.12
        reg_on[50, p_bleed] = 0.04
        frame[50:80, p_bleed] = 0.02
        reg_on[120, p_konly] = 0.24

        ms_notes = [
            {"t": 0.50, "d": 0.30, "midi": 64},
            {"t": 0.50, "d": 0.30, "midi": 60},
        ]
        on_roll, fr_roll = build_corroboration_rolls(ms_notes, n_frames)
        assert on_roll[50, p_agreed] == pytest.approx(1.0)
        assert fr_roll[60, p_agreed] == pytest.approx(1.0)

        fused = fuse_stage1_probs_with_corroboration(
            {
                "reg_onset_output": reg_on,
                "frame_output": frame,
                "reg_offset_output": np.zeros_like(reg_on),
                "velocity_output": np.zeros_like(reg_on),
            },
            ms_notes,
            boost_logit=0.90,
            damp_logit=0.50,
            min_stage1_onset_for_boost=0.12,
        )
        assert fused["reg_onset_output"][50, p_agreed] > 0.28
        assert fused["frame_output"][60, p_agreed] > 0.20
        assert fused["reg_onset_output"][50, p_bleed] == pytest.approx(0.04, abs=1e-4)
        assert fused["reg_onset_output"][120, p_konly] < 0.18

    def test_fuse_stage1_probs_with_midi_round_trip(self, tmp_path: Path) -> None:
        mid = _write_sample_midi(tmp_path / "ms.mid")
        reg_on = np.full((200, 88), 0.01, dtype=np.float32)
        reg_on[50, 64 - 21] = 0.16
        fused, count = fuse_stage1_probs_with_midi(
            {
                "reg_onset_output": reg_on,
                "frame_output": np.full((200, 88), 0.10, dtype=np.float32),
            },
            mid,
        )
        assert count == 2
        assert fused["reg_onset_output"][50, 64 - 21] > 0.22


def test_interrupted_midi_publication_does_not_authorize_reuse(
    tmp_path: Path, named_weights: Path
) -> None:
    """A MIDI without the final receipt cannot be reused on retry."""
    from src.pipeline.stages.transcription import verified_muscriptor_midi

    midi = tmp_path / "cached.mid"
    audio = np.zeros((1600, 2), dtype=np.float32)

    def run(cmd: list[str], **kwargs: object) -> MagicMock:
        _write_sample_midi(Path(cmd[cmd.index("--output") + 1]))
        return MagicMock(returncode=0, stdout="")

    def transcribe(rate: int = 16000):
        return transcribe_guitar_with_muscriptor(
            audio, sample_rate=rate, cache_midi=midi
        )

    with (
        patch("src.ml.muscriptor_transcriber.shutil.which", return_value="uvx"),
        patch(
            "src.ml.muscriptor_transcriber.subprocess.run", side_effect=run
        ) as runner,
    ):
        with (
            patch(
                "src.ml.muscriptor_transcriber._write_cache",
                side_effect=OSError("interrupted"),
            ),
            pytest.raises(OSError, match="interrupted"),
        ):
            transcribe()
        assert midi.is_file()
        assert not transcribe()[1]["cached"]
        assert transcribe()[1]["cached"]
        assert not transcribe(24000)[1]["cached"]
        audio[0, 0] = 0.5
        _, meta = transcribe(24000)
        assert not meta["cached"]
        assert runner.call_count == 4
        assert verified_muscriptor_midi(meta) == midi
        with pytest.raises(ValueError, match="digest"):
            verified_muscriptor_midi({"midi_path": str(midi)})
        midi.write_bytes(b"x" * midi.stat().st_size)
        with pytest.raises(ValueError, match="changed"):
            verified_muscriptor_midi(meta)
        named_weights.unlink()
        assert not transcribe(24000)[1]["cached"]
        assert not transcribe(24000)[1]["cached"]
