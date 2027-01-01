"""Exercise the shared chart generator with a fixed transcription."""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
from pathlib import Path
from unittest.mock import Mock
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pytest
import soundfile as sf

from src.audio.keyboard_listening_receipt import compile_keyboard_listening_receipt
from src.audio.rhythm_listening_receipt import compile_rhythm_listening_receipt
from src.audio.vocal_octave_listening_receipt import compile_vocal_octave_receipt
from src.models.chord_events import flatten_chord_notes
from src.pipeline import song_workflow as workflow
from src.pipeline.stages import (
    arrangements,
    ingest,
    pitch_backends,
    qa_review,
    refinement,
    separation,
    transcription,
)


@pytest.mark.parametrize(
    "capacity",
    [{"ok": False}, {"ok": True, "checked": False, "reason": "probe_failed:offline"}],
)
def test_failed_preflight_releases_gpu_before_transcription(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capacity: dict[str, object]
) -> None:
    """Stop before transcription when GPU capacity is low or unknown."""
    source = tmp_path / "source.wav"
    sf.write(source, np.zeros(44100, dtype=np.float32), 44100)
    lock = Mock()
    probe = Mock(return_value=capacity)
    monkeypatch.setattr(workflow, "CrossProcessGPULock", Mock(return_value=lock))
    monkeypatch.setattr(ingest, "check_phase_a_vram_preflight", probe)
    stages: list[str] = []
    with pytest.raises(RuntimeError, match="accelerator capacity"):
        workflow.chart_song(
            source,
            work_dir=tmp_path / "work",
            title="Fixture",
            artist="Fixture",
            qa_mode="none",
            vlm_base_url="http://localhost:9999",
            progress_callback=stages.append,
        )
    probe.assert_called_once_with(vlm_base_url="http://localhost:9999")
    assert not stages
    lock.acquire.assert_called_once()
    lock.release.assert_called_once()


def test_compact_grips_reaches_feedpak_and_companion_exports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both fingerings use the real export path with the same fixed input notes."""
    if not workflow.FFMPEG_FALLBACK.is_file() and not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    source = tmp_path / "source.wav"
    times = np.arange(44100 * 3) / 44100
    sf.write(source, 0.08 * np.sin(2 * np.pi * 110 * times), 44100)
    fixed = [
        dict(t=0.0, d=0.08, string=1, fret=3, midi=48, layer="loop_build_rhythm"),
        dict(t=0.3, d=0.08, string=2, fret=2, midi=52, layer="loop_build_rhythm"),
        dict(t=0.6, d=0.08, string=3, fret=0, midi=55, layer="loop_build_rhythm"),
        dict(t=1.0, d=0.11, string=0, fret=6, midi=46, techniques=["palm_mute"]),
        dict(t=1.0, d=0.09, string=1, fret=8, midi=53, techniques=["palm_mute"]),
        dict(t=1.0235, d=0.07, string=2, fret=10, midi=60),
        dict(
            t=2.0,
            dur=0.42,
            string=1,
            fret=3,
            midi=48,
            techniques=["bend"],
            bend_points=[{"t": 2.0, "v": 0.0}, {"t": 2.034, "v": 2.0}],
        ),
        dict(t=2.018, d=0.02, string=1, fret=4, midi=49),
        dict(
            t=2.3,
            dur=0.49,
            string=4,
            fret=5,
            midi=64,
            source_midi=52,
            layer="vocal_to_guitar",
        ),
        dict(
            t=2.984,
            d=0.08,
            string=4,
            fret=1,
            midi=60,
            techniques=["bend"],
            bend_value=2.0,
            bend_points=[{"t": 3.01, "v": 1.0}, {"t": 3.03, "v": 2.0}],
        ),
    ]
    monkeypatch.setattr(workflow, "CrossProcessGPULock", Mock())
    monkeypatch.setattr(
        ingest, "check_phase_a_vram_preflight", Mock(return_value={"ok": True})
    )
    monkeypatch.setattr(
        transcription,
        "detect_tuning_and_capo_from_audio",
        lambda _audio, _sample_rate, notes=None: dict(
            open_midi=[40, 45, 50, 55, 59, 64],
            tuning_offsets=[0] * 6,
            tuning_name="E Standard",
        ),
    )
    monkeypatch.setattr(
        pitch_backends, "transcribe_guitar_corroboration", lambda *_, **__: ([], {})
    )
    monkeypatch.setattr(pitch_backends, "_load_tart_jams", lambda _: fixed)
    run = subprocess.run

    def run_transcription(
        command: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess:
        if len(command) > 3 and Path(command[1]).name == "candidates.py":
            output = Path(command[command.index("--output") + 1])
            output.write_text(
                json.dumps({"estimated_bpm": 120, "notes": [[0.0, 0.08, 48, 1.0]]}),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(command, 0)
        if len(command) > 3 and Path(command[1]).name == "tart_transcribe.py":
            assert "--verified-cache" in command
            output = Path(command[3]) / "verified-fixture"
            output.mkdir(parents=True)
            (output / "tart.jams").touch()
            receipt = dict(
                output=str(output),
                identity={"finetuned_stage1": False},
                cache_hit=False,
            )
            return subprocess.CompletedProcess(command, 0, stdout=json.dumps(receipt))
        return run(command, **kwargs)

    monkeypatch.setattr(subprocess, "run", run_transcription)
    monkeypatch.setattr(
        refinement,
        "refine_lead_tab",
        lambda *_, **__: (
            fixed,
            {"output_note_count": len(fixed), "technique_counts": {}},
        ),
    )
    monkeypatch.setattr(qa_review, "render_two_lane_review_sheet", lambda *_, **__: [])
    monkeypatch.setattr(qa_review, "discover_local_vlm_model", lambda *_: None)
    guitar, drums, piano, voice = (
        tmp_path / name
        for name in ("guitar.wav", "drums.wav", "piano.wav", "vocals.wav")
    )
    shutil.copyfile(source, guitar)
    sf.write(drums, np.zeros_like(times), 44100)
    keys_audio = sum(
        amp * np.sin(2 * np.pi * 440 * 2 ** ((pitch - 69) / 12) * times)
        for pitch, amp in ((48, 0.19), (52, 0.13), (55, 0.13))
    )
    sf.write(piano, keys_audio, 44100)
    lower = 440 * 2 ** ((40 - 69) / 12)
    vocal_audio = sum(
        amp * np.sin(2 * np.pi * lower * partial * times)
        for partial, amp in ((1, 0.025), (2, 0.21), (3, 0.06))
    )
    sf.write(voice, vocal_audio, 44100)
    monkeypatch.setattr(
        arrangements,
        "build_beat_grid",
        lambda *_, **__: [
            dict(time=i / 2, measure=1 if i == 0 else 2 if i == 4 else -1)
            for i in range(6)
        ],
    )
    monkeypatch.setattr(
        separation,
        "separate_guitar_stem_with_roformer_if_available",
        lambda *_: (
            guitar,
            {
                "stems_map": {
                    "guitar": str(guitar),
                    "drums": str(drums),
                    "piano": str(piano),
                    "vocals": str(voice),
                }
            },
        ),
    )
    monkeypatch.setattr(
        separation,
        "fuse_misrouted_guitar_stem_files",
        lambda *_, **__: (str(guitar), {}),
    )
    for enabled, moved, mode, separated in [
        (False, (2, 10), "none", False),
        (False, (2, 10), "none", True),
        (True, (3, 5), "frontier", False),
        (True, (3, 5), "frontier", True),
        (True, (3, 5), "local", True),
    ]:
        work = tmp_path / f"{mode}-{separated}"
        work.mkdir(parents=True)
        result = workflow.chart_song(
            source,
            work_dir=work,
            output_dir=work,
            title="Fixture",
            artist="Fixture",
            looper_mode="off",
            use_demucs=separated,
            lead_rhythm_sep="off",
            qa_mode=mode,
            compact_grips=enabled,
        )
        assert result["qa_completion"]["completed"] is False
        timing_path = work / "timing_sync.json"
        if mode == "none":
            assert result["timing_sync"] == {"status": "not_requested"}
            assert not timing_path.exists()
        else:
            timing = json.loads(timing_path.read_bytes())
            assert result["timing_sync"] == timing
            assert timing["feedpak_sha256"] == result["qa_completion"]["feedpak_sha256"]
            assert timing["status"] == "inconclusive"
        vocal_bundle = work / "vocal_octave_listening.zip"
        if separated and mode != "none":
            octave = result["vocal_octave_review"]
            assert octave["counts"] == {"review_lower_octave": 1}
            (warning,) = octave["warnings"]
            assert (
                warning["onset"],
                warning["chart_midi"],
                warning["candidate_source_midi"],
            ) == (2.3, 64, 40)
            assert not octave["qa_completed"]
            assert result["qa_completion"]["vocal_octave_warning_count"] == 1
            assert (
                result["qa_completion"]["vocal_octave_listening_status"]
                == "pending_review"
            )
            with ZipFile(vocal_bundle) as archive:
                report = json.loads(archive.read("report.json"))
                (case,) = report["cases"]
                assert case["warning"] == warning
                assert set(case["guide_source_midi"].values()) == {40, 52}
                assert set(case["clips"].values()) <= set(archive.namelist())
                assert report["packet_id"] == octave["listening"]["packet_id"]
                assert report["qa_completed"] is False
            lower_vote = next(
                key for key, value in case["guide_source_midi"].items() if value == 40
            )
            chart = Path(result["feedpak"])
            submission = {
                "packet_id": report["packet_id"],
                "findings": {"V01": lower_vote},
            }
            receipt = compile_vocal_octave_receipt(
                vocal_bundle, submission, chart, reviewer="fixture"
            )
            assert receipt["listening_complete"] and not receipt["qa_completed"]
            assert receipt["follow_up_cases"] == 1
            assert receipt["cases"][0]["preferred_source_midi"] == 40
            assert receipt["cases"][0]["chart_midi"] == 64
            with pytest.raises(ValueError, match="same vocal octave packet"):
                compile_vocal_octave_receipt(
                    vocal_bundle,
                    submission | {"packet_id": "stale"},
                    chart,
                    reviewer="fixture",
                )
            if mode == "frontier":
                for response, answered in (
                    (None, 0),
                    ("Unclear", 1),
                    ("No preference", 1),
                ):
                    receipt = compile_vocal_octave_receipt(
                        vocal_bundle,
                        submission | {"findings": {"V01": response}},
                        chart,
                        reviewer="fixture",
                    )
                    assert (
                        receipt["reviewed_cases"] == receipt["abstentions"] == answered
                    )
                    assert receipt["follow_up_cases"] == 0
                with pytest.raises(ValueError, match="FeedPak bytes"):
                    compile_vocal_octave_receipt(
                        vocal_bundle,
                        submission,
                        tmp_path / "none-False" / chart.name,
                        reviewer="fixture",
                    )
                tampered = work / "tampered-vocal.zip"
                with ZipFile(vocal_bundle) as original, ZipFile(
                    tampered, "w"
                ) as changed:
                    for filename in original.namelist():
                        data = original.read(filename)
                        if filename == case["clips"]["A"]:
                            data += b"x"
                        changed.writestr(filename, data)
                with pytest.raises(ValueError, match="clip bytes changed"):
                    compile_vocal_octave_receipt(
                        tampered, submission, chart, reviewer="fixture"
                    )
        else:
            assert not vocal_bundle.exists()
        bundle = work / "rhythm_listening.zip"
        if separated and mode != "none":
            with ZipFile(bundle) as archive:
                listening = json.loads(archive.read("report.json"))
                assert listening["listening_cases"]
                assert "index.html" in archive.namelist()
                assert all(
                    name in archive.namelist()
                    for row in listening["listening_cases"]
                    for name in row["clips"].values()
                )
            assert listening["qa_completed"] is False
            assert listening["packet_id"] == result["rhythm_listening"]["packet_id"]
            feedpak = Path(result["feedpak"])
            assert (
                listening["input_sha256"][str(feedpak)]
                == hashlib.sha256(feedpak.read_bytes()).hexdigest()
            )
            responses = {row["review_id"]: None for row in listening["listening_cases"]}
            first = next(
                row
                for row in listening["listening_cases"]
                if row["kind"] == "chart_attack"
            )
            responses[first["review_id"]] = "Percussion only"
            submission = {"packet_id": listening["packet_id"], "findings": responses}
            receipt = compile_rhythm_listening_receipt(
                listening, submission, feedpak, reviewer="fixture reviewer"
            )
            assert receipt["reviewed_cases"] == receipt["follow_up_cases"] == 1
            assert receipt["listening_complete"] is False
            assert receipt["qa_completed"] is False
            case = next(
                row for row in receipt["cases"] if row["id"] == first["review_id"]
            )
            assert case["follow_up"] == "inspect_charted_attack"
            assert case["t"] == first["t"]
            assert case["chart_notes"]
            with pytest.raises(ValueError, match="same listening packet"):
                compile_rhythm_listening_receipt(
                    listening,
                    submission | {"packet_id": "stale"},
                    feedpak,
                    reviewer="fixture",
                )
            with pytest.raises(ValueError, match="FeedPak bytes"):
                compile_rhythm_listening_receipt(
                    listening,
                    submission,
                    tmp_path / "none-False" / feedpak.name,
                    reviewer="fixture",
                )
            responses.update(dict.fromkeys(responses, "Unclear"))
            receipt = compile_rhythm_listening_receipt(
                listening, submission, feedpak, reviewer="fixture reviewer"
            )
            assert receipt["listening_complete"] is True
            assert receipt["qa_completed"] is False
            assert receipt["abstentions"] == receipt["total_cases"]
        else:
            assert not bundle.exists()
            assert result["rhythm_listening"]["status"] == (
                "not_requested" if mode == "none" else "unavailable"
            )
        if mode == "frontier":
            frontier = json.loads(Path(result["frontier_qa_packet"]).read_text())
            assert frontier["timing_sync"] == result["timing_sync"]
            assert frontier["feedpak_sha256"] == result["timing_sync"]["feedpak_sha256"]
            assert frontier["rhythm_listening"] == result["rhythm_listening"]
            assert frontier["vocal_octave_review"] == result["vocal_octave_review"]
            assert frontier["keyboard_chord_preview"] == json.loads(
                json.dumps(result["keyboard_chord_preview"])
            )
        assert result["compact_grips"] is enabled
        assert result["tart_run"]["identity"]["finetuned_stage1"] is False
        assert bool(result["grip_review"]) is enabled
        with ZipFile(result["feedpak"]) as archive:
            lead = json.loads(archive.read("arrangements/lead.json"))
            preview_path = "arrangements/lead_keyboard_chords.json"
            if separated and mode != "none":
                preview = json.loads(archive.read(preview_path))
                assert preview["qa_audit"]["completed"] is False
                assert result["keyboard_chord_preview"]["status"] == "pending_review"
                (decision,) = result["keyboard_chord_preview"]["chords"]
                assert decision["omitted_chart_attacks"] == [
                    {"time": 0.3, "midi": [52]},
                    {"time": 0.6, "midi": [55]},
                ]
                packet = result["keyboard_chord_preview"]["listening"]
                assert packet["status"] == "pending_review"
                with ZipFile(work / packet["file"]) as listening:
                    keyboard = json.loads(listening.read("report.json"))
                    assert keyboard["packet_id"] == packet["packet_id"]
                    assert (
                        keyboard["feedpak_sha256"]
                        == hashlib.sha256(
                            Path(result["feedpak"]).read_bytes()
                        ).hexdigest()
                    )
                    assert not keyboard["qa_completed"]
                    (case,) = keyboard["cases"]
                    assert set(case["guides"]) == {"lead", "lead_keyboard_chords"}
                    page = listening.read("index.html")
                    assert b"lead_keyboard_chords" not in page
                    assert len(case["clips"]) == 4
                    for filename in case["clips"].values():
                        assert filename.encode() in page
                        assert (
                            case["clip_sha256"][filename]
                            == hashlib.sha256(listening.read(filename)).hexdigest()
                        )
                        with listening.open(filename) as clip:
                            audio, rate = sf.read(clip)
                        assert len(audio) == round(1.4 * rate)
                        assert np.max(np.abs(audio)) > 0.01
                assert preview["templates"][preview["chords"][0]["id"]]["name"] == "C"
                keyboard_path = work / packet["file"]
                vote = ("Guide A", "Guide B")[case["guides"].index("lead")]
                submission = {
                    "packet_id": packet["packet_id"],
                    "findings": {case["id"]: vote},
                }
                source_path = Path(result["feedpak"])
                receipt = compile_keyboard_listening_receipt(
                    keyboard_path, submission, source_path, reviewer="fixture reviewer"
                )
                assert receipt["listening_complete"] and not receipt["qa_completed"]
                assert receipt["follow_up_cases"] == 1
                assert receipt["cases"][0]["preferred_arrangement"] == "lead"
                assert (
                    receipt["cases"][0]["omitted_chart_attacks"]
                    == decision["omitted_chart_attacks"]
                )
                with pytest.raises(ValueError, match="same keyboard listening packet"):
                    compile_keyboard_listening_receipt(
                        keyboard_path,
                        submission | {"packet_id": "stale"},
                        source_path,
                        reviewer="fixture",
                    )
                if mode == "frontier":
                    tampered = work / "tampered-keyboard.zip"
                    with ZipFile(keyboard_path) as original, ZipFile(
                        tampered, "w"
                    ) as changed:
                        for filename in original.namelist():
                            data = original.read(filename)
                            changed.writestr(
                                filename,
                                data + b"x"
                                if filename == case["clips"]["Guide A"]
                                else data,
                            )
                    with pytest.raises(ValueError, match="clip bytes changed"):
                        compile_keyboard_listening_receipt(
                            tampered, submission, source_path, reviewer="fixture"
                        )
                assert [
                    n
                    for n in flatten_chord_notes(preview)
                    if n.get("layer") != "loop_build_rhythm"
                ] == flatten_chord_notes(lead)[3:]
            else:
                assert preview_path not in archive.namelist()
                assert not (work / "keyboard_listening.zip").exists()
                assert result["keyboard_chord_preview"]["status"] == (
                    "not_requested" if mode == "none" else "missing_keys_or_guitar_stem"
                )
        notes = flatten_chord_notes(lead)
        positions = [
            (1, 3),
            (2, 2),
            (3, 0),
            (0, 6),
            (1, 8),
            moved,
            (1, 3),
            (1, 4),
            (4, 5),
            (4, 1),
        ]
        sustains = [0.08, 0.08, 0.08, 0.11, 0.09, 0.07, 0.017, 0.03, 0.49, 0.016]
        assert [(n["string"], n["fret"]) for n in notes] == positions
        assert [(n["t"], n["sus"], n["expectedMidi"]) for n in notes] == [
            (n["t"], d, n["midi"]) for n, d in zip(fixed, sustains, strict=True)
        ]
        assert [n["d"] for n in lead["levels"][-1]["notes"]] == sustains
        assert notes[6]["bn"] == pytest.approx(1.0)
        assert [p["t"] for p in notes[6]["bnv"]] == pytest.approx([0.0, 0.017])
        assert [p["v"] for p in notes[6]["bnv"]] == pytest.approx([0.0, 1.0])
        assert "bnv" not in notes[9]
        assert "bn" not in notes[9]
        music = ElementTree.parse(result["musicxml"])
        bend_alters = music.findall(".//technical/bend/bend-alter")
        assert [float(element.text) for element in bend_alters] == pytest.approx([1.0])
        assert [
            (6 - int(n.findtext("string")), int(n.findtext("fret")))
            for n in music.findall(".//technical")
        ] == positions
        assert [
            float(timing.split(";d=", 1)[1])
            for element in music.findall(".//technical/other-technical")
            if (timing := element.text or "").startswith("t=")
        ] == sustains

    from src.ml import vocal_arrangement

    monkeypatch.setattr(
        vocal_arrangement,
        "apply_vocal_arrangement",
        lambda notes, audio, _rate, **_: (
            notes,
            keys_audio.astype(np.float32).reshape(audio.shape),
            dict(inserted=0, paired_guide_audio=True),
        ),
    )
    loud_source = tmp_path / "loud-source.wav"
    sf.write(
        loud_source, 1.02 * np.sin(2 * np.pi * 110 * times), 44100, subtype="FLOAT"
    )
    result = workflow.chart_song(
        loud_source,
        title="Paired Lead Guide",
        artist="Fixture",
        output_dir=tmp_path / "guide-output",
        work_dir=tmp_path / "guide-work",
        qa_mode="none",
        stem_mode="multitrack",
    )
    with ZipFile(result["feedpak"]) as archive:
        decoded = {
            kind: sf.read(
                io.BytesIO(archive.read(f"stems/{kind}.ogg")), always_2d=True
            )[0]
            for kind in ("full", "guitar", "backing")
        }
        assert "stems/piano.ogg" not in archive.namelist()
    loud_mix = sf.read(loud_source)[0]
    gain = 0.95 / np.max(np.abs(loud_mix))
    expected_mix = loud_mix * gain
    expected_guide = np.clip(
        keys_audio * gain,
        np.maximum(-0.90, expected_mix - 0.90),
        np.minimum(0.90, expected_mix + 0.90),
    )
    assert np.sqrt(np.mean((decoded["guitar"][:, 0] - expected_guide) ** 2)) < 0.02
    assert max(np.max(np.abs(stem)) for stem in decoded.values()) < 1.0
    residual = decoded["full"] - decoded["guitar"] - decoded["backing"]
    assert np.sqrt(np.mean(residual**2)) < 0.02


def test_discover_cover_artwork_auto_and_explicit(tmp_path: Path) -> None:
    """Cover discovery locates sibling, thumbnail-dir, folder, and explicit art."""
    import io

    from PIL import Image

    album_dir = tmp_path / "Artist" / "Album"
    thumb_dir = album_dir / "thumbnails"
    thumb_dir.mkdir(parents=True)
    audio = album_dir / "01 - Track [d8eHpiLdBOI].wav"
    audio.write_bytes(b"RIFF")

    assert workflow.discover_cover_artwork(audio) is None

    buf = io.BytesIO()
    Image.new("RGB", (320, 180), (20, 40, 80)).save(buf, format="JPEG")
    jpg_bytes = buf.getvalue()

    (album_dir / "cover.jpg").write_bytes(jpg_bytes)
    assert workflow.discover_cover_artwork(audio) == ("cover.jpg", jpg_bytes)

    yt_buf = io.BytesIO()
    Image.new("RGB", (640, 360), (90, 30, 30)).save(yt_buf, format="JPEG")
    yt_bytes = yt_buf.getvalue()
    (thumb_dir / "d8eHpiLdBOI.jpg").write_bytes(yt_bytes)
    assert workflow.discover_cover_artwork(audio) == ("cover.jpg", yt_bytes)

    explicit = tmp_path / "custom.png"
    png_buf = io.BytesIO()
    Image.new("RGB", (128, 128), (10, 90, 50)).save(png_buf, format="PNG")
    png_bytes = png_buf.getvalue()
    explicit.write_bytes(png_bytes)
    assert workflow.discover_cover_artwork(audio, explicit) == ("cover.png", png_bytes)
