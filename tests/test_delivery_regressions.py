from __future__ import annotations

import asyncio
from hashlib import sha256
import json
from pathlib import Path
import runpy
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
import soundfile as sf
import yaml
from src.packaging.publication import deliver_chart
from src.pipeline import stem_cache
from src.ml.lead_tab_refiner import viterbi_decode_fretboard
from src.ml.tab_note_utils import write_validated_feedpak
from src.ml.vlm_jury_adjudicator import apply_vision_jury_voicing_resolutions
from src.studio.chart_studio import (
    StudioEditRequest,
    StudioExportRequest,
    apply_studio_edit,
    discover_studio_charts,
    export_studio_feedpak,
    load_studio_chart,
)
from src.training.checkpoint_evaluator import _counts
from src.training.corpus_schema import CorpusNote


def ramp(seconds: float) -> CorpusNote:
    return CorpusNote(
        start=0,
        pitch=45,
        string=0,
        fret=5,
        duration=seconds,
        bend_points=[{"t": 0.0, "v": 0.0}, {"t": seconds, "v": 2.0}],
    )


@pytest.mark.parametrize(
    "variant", ["notation", "drums", "preview", "version2", "custom"]
)
def test_studio_roundtrip(tmp_path: Path, variant: str) -> None:
    folder = tmp_path
    make_sample = runpy.run_path("tests/studio/test_chart_studio.py")[
        "_create_sample_feedpak"
    ]
    source = make_sample(folder / "fixture" / "source.feedpak")
    with ZipFile(source) as archive:
        manifest = yaml.safe_load(archive.read("manifest.yaml"))
        lead = json.loads(archive.read("arrangements/lead.json"))
        blobs = {
            name: archive.read(name)
            for name in archive.namelist()
            if name.startswith("stems/")
        }
    if variant == "notation":
        manifest["arrangements"][0]["notation"] = "arrangements/notation_lead.json"
        blobs["arrangements/notation_lead.json"] = (
            b'{"version":1,"staves":[],"measures":[{"t":0}]}'
        )
    if variant == "drums":
        manifest["arrangements"].append(
            dict(id="drums", name="Drums", type="drums", drum_tab="drum_tab.json")
        )
        manifest["drum_tab"] = "drum_tab.json"
        blobs["drum_tab.json"] = b'{"version":1,"hits":[{"t":0,"p":"kick"}]}'
    if variant == "preview":
        manifest["preview"] = "preview.wav"
        blobs["preview.wav"] = blobs["stems/full.wav"]
    if variant == "version2":
        del manifest["feedpak_version"]
        manifest["format_version"] = "2.0"
        manifest["stems"][0]["name"] = "Guitar"
        manifest["stems"][1]["name"] = "Full"
    if variant == "custom":
        manifest["preview"] = "stems/preview.wav"
        blobs["stems/preview.wav"] = blobs["stems/full.wav"]
        manifest["stems"][0]["file"] = "audio/part.wav"
        blobs["audio/part.wav"] = blobs.pop("stems/guitar.wav")
        manifest["arrangements"].append(
            dict(
                **{
                    k: v
                    for k, v in manifest["arrangements"][0].items()
                    if k in {"capo", "tuning"}
                },
                id="second",
                name="Other Guitar",
                type="rhythm",
                file="charts/other.json",
            )
        )
        blobs["charts/other.json"] = json.dumps(lead, indent=3).encode()
    path = folder / "source" / "candidate.feedpak"
    write_validated_feedpak(
        path, manifest, {"arrangements/lead.json": lead}, stem_blobs=blobs
    )
    roots = [path.parent]
    cid = discover_studio_charts(roots)[0]["chart_id"]
    view = load_studio_chart(cid, roots)
    assert view["source_sha256"] == sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="Source chart changed"):
        export_studio_feedpak(
            cid,
            StudioExportRequest(
                notes=view["notes"], source_sha256="0" * 64, sync_feedback=False
            ),
            roots,
            export_dir=folder / "exports",
        )
    exported = export_studio_feedpak(
        cid,
        StudioExportRequest(
            notes=view["notes"],
            source_sha256=view["source_sha256"],
            beats=view["beats"],
            open_midi=view["open_midi"],
            sync_feedback=False,
        ),
        roots,
        export_dir=folder / "exports",
    )
    with ZipFile(exported["output_path"]) as archive:
        result = yaml.safe_load(archive.read("manifest.yaml"))
        assert exported["validated"]
        if variant == "custom":
            for member, data in blobs.items():
                assert archive.read(member) == data
        assert [a["id"] for a in result["arrangements"]] == [
            a["id"] for a in manifest["arrangements"]
        ]
        if variant == "notation":
            assert json.loads(archive.read(result["arrangements"][0]["notation"]))[
                "staves"
            ]
        if variant == "version2":
            assert "feedpak_version" not in result
        if variant == "preview":
            assert archive.read("preview.wav") == blobs["preview.wav"]


def test_edit_is_scoped_and_atomic() -> None:
    a = dict(id="a", string=0, fret=5, t=1.0, d=0.4)
    b = dict(id="b", string=1, fret=2, t=1.0, d=0.4)
    c = dict(id="c", string=5, fret=24, t=4.0, d=0.02)
    result = apply_studio_edit(
        StudioEditRequest(
            action="change_string_fret",
            notes=[a, b],
            note_ids=["a"],
            target_string=1,
            target_fret=0,
        )
    )
    assert len(result["notes"]) == 2 and result["summary"]["blocked_reason"]
    for scope in [
        dict(note_ids=["a"], region_start=3.0, region_end=5.0),
        dict(region_start=4.0, region_end=1.0),
    ]:
        kept = apply_studio_edit(
            StudioEditRequest(action="remove_notes", notes=[a, c], **scope)
        )["notes"]
        assert [(n["id"], n["d"], n["fret"]) for n in kept] == [("c", 0.02, 24)]


def test_bend_reversal_and_timing() -> None:
    assert _counts([ramp(0.25)], [ramp(1)], "bend_f1") == (0, 1, 1)
    decision = dict(
        task="task_c",
        technique="bend",
        flipped=True,
        note_idx=0,
        t=0.0,
        note_meta={"midi": 45},
        jury_confirmed=True,
        technique_payload={"bend_value": 2.0, "bend_points": ramp(0.25).bend_points},
    )
    result, applied = apply_vision_jury_voicing_resolutions(
        [dict(t=0.0, midi=45, d=0.25, string=0, fret=5)], [decision]
    )
    assert applied == 1 and result[0]["bend_points"] == ramp(0.25).bend_points
    assert result[0]["techniques"] == ["bend"]


def test_delivery_gate(tmp_path: Path) -> None:
    source = tmp_path / "a.feedpak"
    source.write_bytes(b"reviewed")
    library = tmp_path / "library"
    library.mkdir()
    status = dict(
        mode="frontier",
        completed=True,
        feedpak_sha256=sha256(source.read_bytes()).hexdigest(),
        verdict="revise",
    )
    with pytest.raises(ValueError):
        deliver_chart(source, status, library)
    status["verdict"] = "playtest"
    source.write_bytes(b"changed")
    with pytest.raises(ValueError):
        deliver_chart(source, status, library)
    assert not list(library.iterdir())
    assert deliver_chart(source, dict(mode="none"), library).read_bytes() == b"changed"


def test_stem_reuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mix = tmp_path / "a.wav"
    folder = tmp_path / "cache"
    calls = []

    def run(cmd: list[str], check: bool) -> None:
        calls.append(cmd)
        for role in stem_cache.STEMS:
            (Path(cmd[-1]) / f"{role}.wav").write_bytes(mix.read_bytes())

    monkeypatch.setattr("subprocess.run", run)
    monkeypatch.setattr(stem_cache, "separator_identity", lambda: "weights")
    for value in (0, 0, 1):
        sf.write(mix, np.full((441, 2), value, dtype=np.float32), 44100)
        stem_cache.demucs_files(mix, folder)
    assert len(calls) == 2
    (folder / "guitar.wav").write_bytes(b"invalid")
    stem_cache.demucs_files(mix, folder)
    assert len(calls) == 3
    monkeypatch.setattr(stem_cache, "separator_identity", lambda: "new")
    stem_cache.demucs_files(mix, folder)
    assert len(calls) == 4


def test_pitch_only() -> None:
    assert viterbi_decode_fretboard([dict(midi=57, t=0.0, d=0.3)])[0]["fret"] >= 0
    assert not viterbi_decode_fretboard([dict(midi=100, t=0.0, d=0.3)])


@pytest.mark.asyncio
async def test_capacity_and_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.api import server

    monkeypatch.setattr(server, "job_store", server.JobStore(tmp_path))
    monkeypatch.setattr(server, "job_runner", server.JobRunner())
    monkeypatch.setattr(server, "MAX_ACTIVE_JOBS", 1)
    monkeypatch.setattr(server, "job_events", type(server.job_events)(list))
    monkeypatch.setattr(
        server, "job_event_counters", type(server.job_event_counters)(int)
    )
    entered = asyncio.Event()

    async def stage(*args: object) -> None:
        entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(server, "_save_upload", stage)

    async def request() -> None:
        await server.process_file(
            SimpleNamespace(filename="song.wav"), owner_id="test-cap"
        )

    first = asyncio.create_task(request())
    try:
        await asyncio.wait_for(entered.wait(), 3)
        with pytest.raises(server.HTTPException) as exc:
            await request()
        assert exc.value.status_code == 429
    finally:
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)
    assert not server.pending_uploads
    for i in range(1025):
        await server.emit_progress(f"{i:032x}", "heartbeat", {})
    assert len(server.job_events) == 1024
    assert len(server.job_event_counters) == 1024


def test_compact_only_and_pitch_matching() -> None:
    from src.models.technique_flags import expanded_techniques
    from src.training.trainers.stage1 import _match_pitch_f1

    assert set(expanded_techniques({"sl": 0, "hm": True, "tp": True, "ig": False})) == {
        "harmonic",
        "tap",
        "slide",
    }
    predictions = [dict(onset_time=t, midi_note=45) for t in (0.04, 0.08)]
    references = [dict(start=t, pitch=45) for t in (0, 0.06)]
    assert _match_pitch_f1(predictions, references) == (2, 2, 2)


@pytest.mark.parametrize("seconds", [599.99, 600, 600.01, 0])
def test_short_audio_admission(seconds: float, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sf,
        "info",
        lambda path: SimpleNamespace(frames=round(seconds * 100), samplerate=100),
    )
    if 0 < seconds <= 600:
        stem_cache.require_short_audio(Path("fixture.wav"))
    else:
        with pytest.raises(ValueError, match="chart-long"):
            stem_cache.require_short_audio(Path("fixture.wav"))


def test_malformed_history_fails_closed(tmp_path: Path) -> None:
    from src.pipeline.job_store import JobStore

    store = JobStore(tmp_path)
    path = tmp_path / ("a" * 32 + ".json")
    path.write_bytes(b"{")
    assert not store.list()
    assert path in store.unreadable


def test_export_rejects_conflict_and_preserves_reattack() -> None:
    from src.studio.chart_studio import _validated_export_notes

    opened = [40, 45, 50, 55, 59, 64]
    first = dict(id="a", t=0.0, d=0.02, string=0, fret=23)
    second = dict(id="b", t=0.02, d=0.02, string=0, fret=24)
    assert [n["d"] for n in _validated_export_notes([first, second], opened)] == [
        0.02,
        0.02,
    ]
    with pytest.raises(ValueError, match="Conflicting"):
        _validated_export_notes([first, dict(second, t=0.01)], opened)


def test_slide_destination_moves_with_fingering() -> None:
    note = dict(id="a", t=1.0, d=0.3, string=0, fret=8, slide_to_fret=10)
    result = apply_studio_edit(
        StudioEditRequest(
            action="change_string_fret",
            notes=[note],
            note_ids=["a"],
            target_string=1,
            target_fret=3,
        )
    )
    assert result["notes"][0]["slide_to_fret"] == 5


def test_split_jury_preserves_expression_through_queue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.ml import visual_chart_reviewer as reviewer
    from src.ml.tab_note_utils import serialize_feedback_arrangement_notes

    monkeypatch.setattr(
        reviewer, "render_suspect_micro_crop_sheet", lambda *a, **kw: (0, 1)
    )
    monkeypatch.setattr(reviewer, "encode_wav_slice_b64", lambda *a, **kw: "YQ==")
    monkeypatch.setattr(
        reviewer,
        "judge_technique_audio_vision",
        lambda *a, **kw: dict(confirm_votes=1, plain_votes=2, confirmed=False),
    )
    note = dict(
        t=0.25,
        d=0.5,
        string=0,
        fret=7,
        midi=47,
        techniques=["bend", "slide"],
        bend_value=1,
        bend_points=[dict(t=0.25, v=0.0), dict(t=0.5, v=1.0)],
        slide_to_fret=9,
    )
    unison = dict(t=0.25, d=0.5, string=1, fret=2, midi=47)
    pruned, audit = reviewer.adjudicate_techniques_audio_vision(
        [note, unison], np.zeros(8000), 8000, 0, 1, tmp_path, model_id="test"
    )
    assert "bend_points" not in pruned[0] and "slide_to_fret" not in pruned[0]
    votes = [
        dict(row, jury_confirmed=True, flipped=True)
        for row in audit["split_jury_queue"]
    ]
    assert len(votes) == 2
    restored, count = apply_vision_jury_voicing_resolutions(pruned[::-1], votes)
    assert count == 2 and restored[0] == unison
    wire = serialize_feedback_arrangement_notes([restored[1]])[0]
    assert wire["sl"] == 9 and wire["bnv"]
    stale = [dict(row, review_event_id="different") for row in votes]
    assert apply_vision_jury_voicing_resolutions(pruned, stale)[1] == 0
