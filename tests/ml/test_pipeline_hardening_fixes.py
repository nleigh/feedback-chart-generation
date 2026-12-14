"""Regression tests for pipeline audio, tuning, VLM QA, Studio, and security hardening."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch
import zipfile

import numpy as np
import pytest
import soundfile as sf

from src.audio.multimodal_stem_fusion import detect_guitar_stem_misrouting
from src.ml.chord_playability import revoice_loop_grips
from src.ml.guitar_acoustics import (
    compute_stereo_cqt_and_flux,
    detect_tuning_and_capo_from_audio,
    phase_safe_stereo_to_mono,
)
from src.ml.tab_note_utils import write_validated_feedpak
from src.ml.vlm_jury_adjudicator import apply_vision_jury_voicing_resolutions
from src.ml.vocal_arrangement import apply_vocal_arrangement
from src.ml.vocal_melody import blend_arrangement_audio
from src.security.safepath import safe_join
from src.studio.chart_studio import (
    StudioExportRequest,
    discover_studio_charts,
    export_studio_feedpak,
)
from src.utils.gpu_lock import CrossProcessGPULock


class TestVocalArrangementMonoStereoAlignment:
    """Verify stereo vocal/backing stems align cleanly with 1-channel isolated Lead audio."""

    def test_apply_vocal_arrangement_accepts_mono_lead_with_stereo_stems(
        self, tmp_path: Path
    ) -> None:
        sr = 8000
        n_samples = sr * 2
        t = np.linspace(0.0, 2.0, n_samples, endpoint=False, dtype=np.float32)
        mono_lead = (0.2 * np.sin(2.0 * np.pi * 220.0 * t))[:, None]
        stereo_vocal = np.stack(
            [
                0.35 * np.sin(2.0 * np.pi * 330.0 * t),
                0.35 * np.sin(2.0 * np.pi * 330.0 * t),
            ],
            axis=1,
        )
        stereo_guitar = np.stack([mono_lead[:, 0], mono_lead[:, 0]], axis=1)
        vocal_wav = tmp_path / "vocals.wav"
        guitar_wav = tmp_path / "guitar.wav"
        sf.write(vocal_wav, stereo_vocal, sr)
        sf.write(guitar_wav, stereo_guitar, sr)

        fake_frames = {
            "t": np.linspace(0.0, 1.98, 100, dtype=np.float64),
            "f0": np.full(100, 329.63, dtype=np.float64),
            "prob": np.full(100, 0.95, dtype=np.float64),
            "rms": np.full(100, 0.25, dtype=np.float64),
            "voiced": np.ones(100, dtype=bool),
        }
        with patch(
            "src.ml.vocal_arrangement.extract_vocal_frames", return_value=fake_frames
        ):
            arranged, blended, report = apply_vocal_arrangement(
                [{"t": 0.2, "d": 0.3, "string": 2, "fret": 2, "midi": 52}],
                mono_lead,
                sr,
                stems={"vocals": str(vocal_wav), "guitar": str(guitar_wav)},
                loop_report={"loop_detected": True, "loop_period_sec": 1.0},
                open_midi=[40, 45, 50, 55, 59, 64],
                mode="vocal",
                work_dir=tmp_path / "work",
            )
        assert blended.shape == mono_lead.shape
        assert isinstance(arranged, list)
        assert report["vocal_source"] == str(vocal_wav)

    def test_blend_arrangement_audio_handles_mono_instrumental_and_stereo_vocals(
        self,
    ) -> None:
        inst = np.zeros((800, 1), dtype=np.float32)
        voc = np.ones((800, 2), dtype=np.float32) * 0.5
        out = blend_arrangement_audio(inst, voc, 800, [(0.1, 0.5)])
        assert out.shape == (800, 1)
        assert float(np.max(out)) > 0.4


class TestGuitarAcousticsAndAntiPhase:
    """Verify D Standard vs Drop D tuning detection, CQT cache, and anti-phase stems."""

    def test_d_standard_not_flipped_to_drop_d_by_single_a2_fifth(self) -> None:
        sr = 22050
        t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
        d2 = 0.45 * np.sin(2.0 * np.pi * 73.416 * t)
        g2 = 0.40 * np.sin(2.0 * np.pi * 97.999 * t)
        audio = (d2 + g2).astype(np.float32)
        notes = (
            [{"midi": 38}] * 5
            + [{"midi": 43}] * 6
            + [{"midi": 45}] * 1
            + [{"midi": 50}] * 8
        )
        res = detect_tuning_and_capo_from_audio(audio, sr, notes=notes)
        assert res["tuning_name"] == "D Standard"
        assert res["open_midi"] == [38, 43, 48, 53, 57, 62]

    def test_antiphase_stereo_guitar_does_not_cancel_or_trigger_false_misrouting(
        self,
    ) -> None:
        sr = 22050
        t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
        left = (0.4 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
        antiphase_guitar = np.stack([left, -left], axis=1)
        quiet_other = np.full_like(antiphase_guitar, 0.01)

        mono = phase_safe_stereo_to_mono(antiphase_guitar)
        assert float(np.sqrt(np.mean(np.square(mono)))) > 0.2

        audit = detect_guitar_stem_misrouting(
            {"guitar": antiphase_guitar, "other": quiet_other},
            sample_rate=sr,
        )
        assert audit.fusion_applied is False
        assert audit.reason == "guitar_stem_healthy"

    def test_stereo_cqt_cache_distinguishes_localized_middle_edits(self) -> None:
        sr = 22050
        base = np.zeros((sr * 4, 2), dtype=np.float32)
        edited = base.copy()
        t = np.linspace(0.0, 0.2, int(sr * 0.2), endpoint=False, dtype=np.float32)
        burst = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        edited[12345 : 12345 + len(t), 0] = burst
        edited[12345 : 12345 + len(t), 1] = burst

        db_base, _, _ = compute_stereo_cqt_and_flux(base, sr)
        db_edit, _, _ = compute_stereo_cqt_and_flux(edited, sr)
        assert not np.allclose(db_base, db_edit)


class TestJuryPlayabilityStudioAndSecurity:
    """Verify pruned technique cleanup, sorted chord grip compaction, Studio export, and safepath."""

    def test_jury_pruning_clears_orphaned_bend_and_slide_fields_and_shifted_indices(
        self,
    ) -> None:
        notes = [
            {
                "t": 1.25,
                "d": 0.4,
                "string": 3,
                "fret": 7,
                "midi": 62,
                "techniques": ["bend"],
                "bend_value": 1.0,
                "bend_points": [{"t": 1.40, "v": 1.0}],
            }
        ]
        resolutions = [
            {
                "flipped": True,
                "task": "task_c",
                "note_idx": 5,
                "t": 1.25,
                "technique": "bend",
                "note_meta": {"t": 1.25, "midi": 62},
                "jury_confirmed": False,
            }
        ]
        updated, applied = apply_vision_jury_voicing_resolutions(notes, resolutions)
        assert applied == 1
        assert "techniques" not in updated[0]
        assert "bend_value" not in updated[0]
        assert "bend_points" not in updated[0]

    def test_revoice_loop_grips_sorts_out_of_order_notes_and_chords(self) -> None:
        from src.formatting.chord_shapes import with_feedback_chords

        arrangement = with_feedback_chords(
            {
                "tuning": [0, 0, 0, 0, 0, 0],
                "capo": 0,
                "notes": [
                    {
                        "time": 2.0,
                        "sus": 0.5,
                        "string": 1,
                        "fret": 3,
                        "layer": "loop_build_rhythm",
                    },
                    {
                        "time": 1.0,
                        "sus": 0.5,
                        "string": 1,
                        "fret": 3,
                        "layer": "loop_build_rhythm",
                    },
                    {
                        "time": 1.0,
                        "sus": 0.5,
                        "string": 2,
                        "fret": 10,
                        "layer": "loop_build_rhythm",
                    },
                    {
                        "time": 2.0,
                        "sus": 0.5,
                        "string": 2,
                        "fret": 10,
                        "layer": "loop_build_rhythm",
                    },
                ],
            }
        )
        arrangement["notes"] = [
            {
                "time": 3.0,
                "sus": 0.5,
                "string": 2,
                "fret": 10,
                "layer": "loop_build_rhythm",
            },
            {
                "time": 1.5,
                "sus": 0.5,
                "string": 4,
                "fret": 1,
                "layer": "loop_build_rhythm",
            },
            {
                "time": 3.0,
                "sus": 0.5,
                "string": 1,
                "fret": 3,
                "layer": "loop_build_rhythm",
            },
        ]
        revoiced, report = revoice_loop_grips(arrangement, scope="loop")
        assert report["after"]["flagged_attacks"] == 0
        assert len(report["edits"]) >= 2
        assert revoiced["qa_audit"]["status"] == "pending_review"

    def test_export_studio_feedpak_preserves_companion_bass_arrangement(
        self, tmp_path: Path
    ) -> None:
        sr = 8000
        audio = np.zeros((sr * 2, 1), dtype=np.float32)
        ogg_path = tmp_path / "full.ogg"
        preview_path = tmp_path / "preview.ogg"
        sf.write(ogg_path, audio, sr, format="OGG", subtype="VORBIS")
        sf.write(preview_path, audio, sr, format="OGG", subtype="VORBIS")

        src_pak = tmp_path / "source.feedpak"
        manifest = {
            "title": "Dual Track",
            "artist": "Studio Artist",
            "album": "Test",
            "duration": 2.0,
            "year": 2026,
            "feedpak_version": "1.2.0",
            "preview": "stems/preview.ogg",
            "stems": [{"id": "full", "file": "stems/full.ogg", "default": True}],
            "arrangements": [
                {
                    "id": "lead",
                    "name": "Lead",
                    "type": "lead",
                    "file": "arrangements/lead.json",
                    "tuning": [0, 0, 0, 0, 0, 0],
                    "capo": 0,
                },
                {
                    "id": "bass",
                    "name": "Bass Guitar",
                    "type": "rhythm",
                    "file": "arrangements/bass.json",
                    "tuning": [-12, -12, -12, -12, -12, -12],
                    "capo": 0,
                },
            ],
        }
        write_validated_feedpak(
            src_pak,
            manifest,
            {
                "arrangements/lead.json": {
                    "name": "Lead",
                    "tuning": [0, 0, 0, 0, 0, 0],
                    "capo": 0,
                    "notes": [
                        {
                            "time": 0.5,
                            "sus": 0.25,
                            "string": 2,
                            "fret": 2,
                            "expectedMidi": 52,
                            "noteName": "E3",
                        }
                    ],
                    "beats": [{"time": 0.5, "measure": 1}],
                },
                "arrangements/bass.json": {
                    "name": "Bass Guitar",
                    "tuning": [-12, -12, -12, -12, -12, -12],
                    "capo": 0,
                    "notes": [
                        {
                            "time": 0.5,
                            "sus": 0.25,
                            "string": 0,
                            "fret": 0,
                            "expectedMidi": 28,
                            "noteName": "E1",
                        }
                    ],
                    "beats": [{"time": 0.5, "measure": 1}],
                },
            },
            stem_files={"stems/full.ogg": ogg_path, "stems/preview.ogg": preview_path},
        )

        req = StudioExportRequest(
            notes=[{"t": 0.5, "d": 0.25, "string": 2, "fret": 4, "midi": 54}],
            beats=[{"time": 0.5, "measure": 1}],
            title="Dual Track",
            artist="Studio Artist",
            arrangement_id="lead",
            arrangement_name="Lead (Edited)",
            output_stem="Dual Track Edited",
        )
        chart_id = discover_studio_charts([tmp_path])[0]["chart_id"]
        out = export_studio_feedpak(
            chart_id,
            req,
            [tmp_path],
            export_dir=tmp_path / "exports",
            feedback_library_dir=None,
        )
        with zipfile.ZipFile(out["output_path"]) as zf:
            assert "arrangements/lead.json" in zf.namelist()
            assert "arrangements/bass.json" in zf.namelist()
            bass_loaded = json.loads(zf.read("arrangements/bass.json").decode("utf-8"))
            assert bass_loaded["name"] == "Bass Guitar"

    @pytest.mark.parametrize("bad_name", ["NUL ", "CON .txt", "LPT1.", "aux .json"])
    def test_safe_join_rejects_trailing_space_or_dot_device_names(
        self, tmp_path: Path, bad_name: str
    ) -> None:
        with pytest.raises(ValueError, match="reserved device name"):
            safe_join(str(tmp_path), bad_name)

    def test_gpu_lock_atomic_link_roundtrip(self, tmp_path: Path) -> None:
        lock_file = tmp_path / ".gpu.lock"
        lock = CrossProcessGPULock("unit-test", lock_path=lock_file)
        info = lock.acquire()
        try:
            assert lock_file.is_file()
            on_disk = json.loads(lock_file.read_text(encoding="utf-8"))
            assert on_disk["token"] == info["token"]
            assert not list(tmp_path.glob(".gpu.lock.*.tmp"))
        finally:
            lock.release()
        assert not lock_file.exists()

    def test_hft_interpolate_roll_time_preserves_onset_impulse_peaks(self) -> None:
        import torch

        from src.ml.stage1_hft import _interpolate_roll_time

        for idx in (1, 7, 19, 31, 61):
            roll = torch.zeros((1, 63, 88), dtype=torch.float32)
            roll[0, idx, 40] = 0.80
            up = _interpolate_roll_time(roll, 101, preserve_peaks=True)
            assert float(up[0, :, 40].max()) >= 0.78

    def test_extract_vocal_melody_handles_empty_wav_without_index_error(
        self, tmp_path: Path
    ) -> None:
        import subprocess
        import sys

        empty_wav = tmp_path / "empty.wav"
        out_npz = tmp_path / "out.npz"
        sf.write(empty_wav, np.zeros((0, 2), dtype=np.float32), 16000)
        worker = Path(__file__).resolve().parents[2] / "scripts/extract_vocal_melody.py"
        subprocess.run(
            [sys.executable, str(worker), str(empty_wav), str(out_npz)],
            check=True,
        )
        with np.load(out_npz, allow_pickle=False) as data:
            for key in ("t", "f0", "prob", "rms", "voiced"):
                assert key in data
                assert len(data[key]) == 0

    def test_acoustic_note_cache_returns_bit_identical_results_and_invalidates(
        self,
    ) -> None:
        from src.ml.lead_tab_refiner import (
            annotate_note_acoustics,
            clear_acoustic_note_cache,
        )

        clear_acoustic_note_cache()
        sr = 22050
        t = np.arange(sr, dtype=np.float32) / sr
        audio_a = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
        audio_b = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
        notes = [{"t": 0.1, "d": 0.3, "string": 5, "fret": 5, "midi": 69}]

        first = annotate_note_acoustics(notes, audio_a, sr)
        second = annotate_note_acoustics(notes, audio_a, sr)
        assert first == second

        third = annotate_note_acoustics(notes, audio_b, sr)
        assert third[0]["h1_db"] != first[0]["h1_db"]

    def test_phase_a_work_dir_identity_invalidates_stale_caches(
        self, tmp_path: Path
    ) -> None:
        from src.pipeline.song_workflow import ensure_phase_a_work_dir_identity

        mix_wav = tmp_path / "mix_44k.wav"
        mix_wav.write_bytes(b"RIFF-A")
        first = ensure_phase_a_work_dir_identity(tmp_path, mix_wav)
        assert first["invalidated"] == []

        (tmp_path / "roformer_stems").mkdir()
        (tmp_path / "roformer_stems" / "stale.wav").write_bytes(b"old")
        (tmp_path / "candidates.json").write_text("[]", encoding="utf-8")

        same = ensure_phase_a_work_dir_identity(tmp_path, mix_wav)
        assert same["invalidated"] == []
        assert (tmp_path / "candidates.json").is_file()

        mix_wav.write_bytes(b"RIFF-B-DIFFERENT")
        changed = ensure_phase_a_work_dir_identity(tmp_path, mix_wav)
        assert set(changed["invalidated"]) == {"roformer_stems", "candidates.json"}
        assert not (tmp_path / "roformer_stems").exists()
        assert not (tmp_path / "candidates.json").exists()

    def test_phase_a_vram_preflight_warns_when_free_vram_low(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import torch

        from src.pipeline.song_workflow import check_phase_a_vram_preflight

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(
            torch.cuda,
            "mem_get_info",
            lambda: (int(6 * 1024**3), int(32 * 1024**3)),
        )
        res = check_phase_a_vram_preflight("http://127.0.0.1:8080/v1")
        assert res["checked"] is True
        assert res["ok"] is False
        assert res["free_gib"] == pytest.approx(6.0)

    def test_musicxml_sparse_measure_divisions_and_roundtrip(
        self, tmp_path: Path
    ) -> None:
        import xml.etree.ElementTree as ET

        from src.ml.chart_arrangement_enhancer import (
            export_musicxml,
            import_and_align_external_tab,
        )

        notes = [
            {"t": 0.75, "d": 0.25, "string": 3, "fret": 7, "midi": 62},
            {"t": 1.50, "d": 0.25, "string": 4, "fret": 8, "midi": 67},
        ]
        xml_str = export_musicxml(notes, beats=[{"time": 0.0, "measure": 1}])
        root = ET.fromstring(xml_str)
        for m_el in root.findall(".//measure"):
            total = 0
            for n_el in m_el.findall("note"):
                assert "timestamp" not in n_el.attrib
                assert "durationSec" not in n_el.attrib
                if n_el.find("chord") is None:
                    total += int(n_el.findtext("duration") or "0")
            assert total == 16

        xml_path = tmp_path / "sparse.musicxml"
        xml_path.write_text(xml_str, encoding="utf-8")
        imported = import_and_align_external_tab(xml_path)
        assert len(imported["notes"]) == 2
        assert imported["notes"][0]["t"] == pytest.approx(0.75, abs=0.01)
        assert imported["notes"][1]["t"] == pytest.approx(1.50, abs=0.01)

    def test_detect_guitar_techniques_emits_multipoint_bend_points_roundtrip(
        self,
    ) -> None:
        from src.ml.lead_tab_refiner import detect_guitar_techniques
        from src.ml.tab_note_utils import finalize_arrangement_notes

        sr = 22050
        dur = 1.0
        n_samp = int(sr * dur)
        t_arr = np.arange(n_samp, dtype=np.float64) / sr
        f0 = 440.0
        semis = np.zeros(n_samp, dtype=np.float64)
        rise = (t_arr >= 0.15) & (t_arr < 0.55)
        hold = (t_arr >= 0.55) & (t_arr < 0.70)
        rel = t_arr >= 0.70
        semis[rise] = 2.0 * (t_arr[rise] - 0.15) / 0.40
        semis[hold] = 2.0
        semis[rel] = np.maximum(0.0, 2.0 * (1.0 - (t_arr[rel] - 0.70) / 0.25))
        inst_freq = f0 * np.power(2.0, semis / 12.0)
        phase = 2.0 * np.pi * np.cumsum(inst_freq) / sr
        audio = (0.35 * np.sin(phase) + 0.12 * np.sin(2.0 * phase)).astype(np.float32)

        notes = [{"t": 0.05, "d": 0.90, "string": 5, "fret": 5, "midi": 69}]
        out, counts = detect_guitar_techniques(notes, audio, sr)
        assert counts["bend"] == 1
        assert "bend" in out[0]["techniques"]
        pts = out[0].get("bend_points") or []
        assert len(pts) >= 3
        assert max(p["v"] for p in pts) >= 1.5
        assert all(a["t"] < b["t"] for a, b in zip(pts, pts[1:]))

        finalized = finalize_arrangement_notes(out, duration=1.0)
        assert finalized[0].get("bend_points")

    def test_cross_process_gpu_lock_coordinates_with_os_lock_and_pid_create_time(
        self, tmp_path: Path
    ) -> None:
        import os

        from src.orchestration.process_lock import ProcessLock
        from src.utils.gpu_lock import (
            CrossProcessGPULock,
            GPULockError,
            get_pid_create_time,
            is_pid_alive,
        )

        lock_file = tmp_path / ".gpu.lock"
        os_lock_file = lock_file.with_suffix(".lock.oslock")
        holder = ProcessLock(os_lock_file)
        assert holder._try_acquire() is True
        try:
            with pytest.raises(GPULockError, match="OS lock active"):
                CrossProcessGPULock("test-contender", lock_path=lock_file).acquire()
        finally:
            holder.release()

        ct = get_pid_create_time(os.getpid())
        if ct is not None:
            assert is_pid_alive(os.getpid(), expected_create_time=ct) is True
            assert is_pid_alive(os.getpid() + 999999, expected_create_time=ct) is False

    def test_multi_tenant_studio_roots_isolate_principals(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from src.api import server

        store = server.JobStore(tmp_path / "jobs")
        dir_a = tmp_path / "out_a"
        dir_b = tmp_path / "out_b"
        dir_a.mkdir()
        dir_b.mkdir()
        pak_a = dir_a / "a.feedpak"
        pak_b = dir_b / "b.feedpak"
        pak_a.write_bytes(b"a")
        pak_b.write_bytes(b"b")
        store.save(
            server.JobState(
                job_id="a" * 32,
                owner_id="alice",
                source_kind="audio",
                source_name="a.wav",
                status=server.JobStatus.COMPLETED,
                stage="completed",
                progress=1.0,
                artifact_path=str(pak_a),
            )
        )
        store.save(
            server.JobState(
                job_id="b" * 32,
                owner_id="bob",
                source_kind="audio",
                source_name="b.wav",
                status=server.JobStatus.COMPLETED,
                stage="completed",
                progress=1.0,
                artifact_path=str(pak_b),
            )
        )
        monkeypatch.setattr(server, "job_store", store)
        monkeypatch.setattr(server, "_is_multi_tenant_studio", lambda: True)
        assert server._studio_roots_for_owner("alice") == [dir_a.resolve()]
        assert server._studio_roots_for_owner("bob") == [dir_b.resolve()]
        assert server._studio_roots_for_owner("charlie") == []

    def test_readiness_models_dir_and_docker_compose_contracts(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from src.api.readiness import resolve_models_dir

        monkeypatch.setenv("RS_MODELS_DIR", str(tmp_path))
        assert resolve_models_dir() == tmp_path
        dockerfile = Path("Dockerfile").read_text(encoding="utf-8")
        assert "feedback-chart-generation" in dockerfile
        assert (
            "COPY pyproject.toml README.md LICENSE THIRD_PARTY_NOTICES.md ./"
            in dockerfile
        )
        compose = Path("docker-compose.yml").read_text(encoding="utf-8")
        assert "NEXT_PUBLIC_API_URL" not in compose
        assert "- MODELS_DIR=/models" in compose

    def test_t_ml_4_acoustic_horizon_decoupled_from_placeholder_duration(self) -> None:
        from src.ml.lead_tab_refiner import (
            annotate_note_acoustics,
            clear_acoustic_note_cache,
        )

        clear_acoustic_note_cache()
        sr = 22050
        t = np.arange(int(0.6 * sr), dtype=np.float32) / sr
        audio = np.zeros_like(t)
        mask = (t >= 0.05) & (t < 0.30)
        tau = t[mask] - 0.05
        # Short broadband pick noise in first 12 ms, clean fundamental after
        pick = np.exp(-tau / 0.004) * 0.15 * np.sin(2.0 * np.pi * 3400.0 * tau)
        tone = 0.30 * np.sin(2.0 * np.pi * 440.0 * tau) + 0.10 * np.sin(
            2.0 * np.pi * 880.0 * tau
        )
        audio[mask] = (pick + tone).astype(np.float32)

        n_short = [
            {"t": 0.05, "d": 0.03, "string": 5, "fret": 5, "midi": 69},
            {"t": 0.35, "d": 0.12, "string": 5, "fret": 5, "midi": 69},
        ]
        n_full = [
            {"t": 0.05, "d": 0.12, "string": 5, "fret": 5, "midi": 69},
            {"t": 0.35, "d": 0.12, "string": 5, "fret": 5, "midi": 69},
        ]
        a_short = annotate_note_acoustics(n_short, audio, sr)
        a_full = annotate_note_acoustics(n_full, audio, sr)
        assert abs(a_short[0]["h1_db"] - a_full[0]["h1_db"]) <= 0.5
        assert abs(a_short[0]["inharmonicity_b"] - a_full[0]["inharmonicity_b"]) <= 1e-5
        assert a_short[0]["d"] == pytest.approx(0.03)

    def test_t_ml_3_pick_flux_preserves_alternating_8th_notes_and_drops_echoes(
        self,
    ) -> None:
        from src.ml.lead_tab_refiner import estimate_delay_tap_sec

        # 8 steady 8th-note picked attacks alternating accented/unaccented (-8 dB)
        picked_8ths = [
            {
                "t": round(i * 0.25, 3),
                "d": 0.12,
                "string": 3,
                "fret": 7,
                "midi": 62,
                "h1_db": -12.0 if i % 2 == 0 else -20.0,
                "rms_db": -12.0 if i % 2 == 0 else -20.0,
                "attack_rise_db": 8.0,
                "flux_ratio": 3.0,
            }
            for i in range(8)
        ]
        assert estimate_delay_tap_sec(picked_8ths) is None

        # 4 dry picked attacks + 4 smeared -8 dB delay echoes at +0.30s
        dry_and_echoes: list[dict[str, object]] = []
        for i in range(4):
            t0 = 0.2 + i * 1.1
            dry_and_echoes.append(
                {
                    "t": t0,
                    "d": 0.15,
                    "string": 3,
                    "fret": 7,
                    "midi": 62,
                    "h1_db": -12.0,
                    "rms_db": -12.0,
                    "attack_rise_db": 8.0,
                    "flux_ratio": 3.0,
                }
            )
            dry_and_echoes.append(
                {
                    "t": t0 + 0.30,
                    "d": 0.15,
                    "string": 3,
                    "fret": 7,
                    "midi": 62,
                    "h1_db": -20.0,
                    "rms_db": -20.0,
                    "attack_rise_db": 1.2,
                    "flux_ratio": 1.1,
                }
            )
        assert estimate_delay_tap_sec(dry_and_echoes) == pytest.approx(0.30, abs=0.015)

    def test_t_ml_5_pass2_blends_audiofret_priors_with_local_box_anchor(self) -> None:
        from src.ml.lead_tab_refiner import viterbi_decode_fretboard

        notes = [
            {
                "t": 0.1,
                "d": 0.2,
                "string": 2,
                "fret": 10,
                "midi": 60,
                "local_box_anchor": 8.0,
                "audiofret_probs": {"3,5": 0.96, "2,10": 0.02, "4,1": 0.02},
            }
        ]
        decoded = viterbi_decode_fretboard(notes)
        assert decoded[0]["string"] == 3
        assert decoded[0]["fret"] == 5

    def test_t_ml_6_pitch_bridge_legato_distinguishes_slur_from_pluck(self) -> None:
        from src.ml.lead_tab_refiner import detect_guitar_techniques

        sr = 22050
        n_samp = int(0.8 * sr)
        t_arr = np.arange(n_samp, dtype=np.float64) / sr

        # Phase-continuous legato slur: A4 (440 Hz) -> B4 (493.88 Hz) at t=0.25s
        freq_slur = np.where(t_arr < 0.25, 440.0, 493.883)
        phase_slur = 2.0 * np.pi * np.cumsum(freq_slur) / sr
        audio_slur = (
            0.30 * np.sin(phase_slur) * ((t_arr >= 0.05) & (t_arr < 0.55))
        ).astype(np.float32)

        # Plucked re-attack: sharp 2.5-8 kHz broadband burst at t=0.25s
        rng = np.random.default_rng(7)
        audio_pluck = audio_slur.copy()
        burst_mask = (t_arr >= 0.246) & (t_arr < 0.264)
        audio_pluck[burst_mask] += (
            0.45 * rng.standard_normal(int(np.sum(burst_mask)))
        ).astype(np.float32)

        notes = [
            {"t": 0.05, "d": 0.03, "string": 5, "fret": 5, "midi": 69},
            {"t": 0.25, "d": 0.03, "string": 5, "fret": 7, "midi": 71},
        ]
        slur_out, slur_counts = detect_guitar_techniques(
            notes, audio_slur, sr, enable_pitch_bridge_legato=True
        )
        pluck_out, pluck_counts = detect_guitar_techniques(
            notes, audio_pluck, sr, enable_pitch_bridge_legato=True
        )
        assert slur_counts["hammer_on"] == 1
        assert "hammer_on" in slur_out[1].get("techniques", [])
        assert pluck_counts["hammer_on"] == 0
        assert "hammer_on" not in pluck_out[1].get("techniques", [])
