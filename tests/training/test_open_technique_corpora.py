"""EG-IPT / GOAT open-corpus adapters pool technique recordings without downloads."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.models.chart import STANDARD_E_TUNING
from src.training.open_corpus_builder import (
    _eg_ipt_sources,
    _goat_sources,
    _highest_string_position,
)
from src.training.open_technique_corpora import (
    EG_IPT_PERFORMER,
    iter_eg_ipt_recordings,
    iter_goat_recordings,
    unpaired_goat_audio,
)


def _write_wav(path: Path, seconds: float = 0.5, rate: int = 22050) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tone = 0.4 * np.sin(2 * np.pi * 196.0 * np.arange(int(seconds * rate)) / rate)
    sf.write(path, tone.astype(np.float32), rate)
    return path


def _eg_ipt_tree(root: Path) -> None:
    _write_wav(root / "hammer_on" / "E2_midi40_take01.wav")
    _write_wav(root / "vibrato" / "guitar_take_0007.wav")
    _write_wav(root / "staccato" / "C4_0003.wav", seconds=0.25)
    (root / "metadata.csv").write_text(
        "file,technique,pitch_midi\nguitar_take_0007.wav,vibrato,57\n", encoding="utf-8"
    )


class TestEgIptAdapter:
    def test_discovers_pitch_and_technique_evidence(self, tmp_path: Path) -> None:
        root = tmp_path / "EG-IPT"
        _eg_ipt_tree(root)
        records = list(iter_eg_ipt_recordings(root))
        by_name = {r.audio.name: r for r in records}
        assert set(by_name) == {
            "E2_midi40_take01.wav",
            "guitar_take_0007.wav",
            "C4_0003.wav",
        }
        assert by_name["E2_midi40_take01.wav"].pitch_midi == 40
        assert by_name["E2_midi40_take01.wav"].technique == "hammer_on"
        assert by_name["guitar_take_0007.wav"].pitch_midi == 57
        assert by_name["C4_0003.wav"].pitch_midi == 60
        assert by_name["C4_0003.wav"].duration_sec == pytest.approx(0.25, abs=0.01)
        assert all(r.artist == EG_IPT_PERFORMER for r in records)

    def test_annotations_json_sidecar(self, tmp_path: Path) -> None:
        root = tmp_path / "EG-IPT"
        _write_wav(root / "bend" / "take.wav")
        (root / "annotations.json").write_text(
            json.dumps([{"file": "take.wav", "pitch_midi": 52, "technique": "Bend"}]),
            encoding="utf-8",
        )
        record = next(iter(iter_eg_ipt_recordings(root)))
        assert record.pitch_midi == 52
        assert record.technique == "bend"

    def test_missing_root_and_bad_sidecar_raise(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="not a directory"):
            list(iter_eg_ipt_recordings(tmp_path / "missing"))
        root = tmp_path / "EG-IPT"
        root.mkdir()
        (root / "annotations.json").write_text('{"file": "x.wav"}', encoding="utf-8")
        with pytest.raises(ValueError, match="JSON array"):
            list(iter_eg_ipt_recordings(root))

    def test_sources_carry_single_notes_with_technique_labels(
        self, tmp_path: Path
    ) -> None:
        root = tmp_path / "EG-IPT"
        _eg_ipt_tree(root)
        sources = list(_eg_ipt_sources(root, list(STANDARD_E_TUNING), None))
        assert len(sources) == 3
        by_name = {s.name: s for s in sources}
        hammer = by_name["hammer_on/E2_midi40_take01.wav"]
        assert hammer.artist == EG_IPT_PERFORMER
        note = hammer.tab.lead[0]
        assert (note.pitch, note.string, note.fret) == (40, 0, 0)
        assert note.techniques == ["hammer_on"]
        assert 0.0 < note.duration <= 0.5
        vibrato_note = by_name["vibrato/guitar_take_0007.wav"].tab.lead[0]
        assert (vibrato_note.pitch, vibrato_note.string, vibrato_note.fret) == (
            57,
            3,
            2,
        )

    def test_unpitched_and_unreachable_recordings_rejected(
        self, tmp_path: Path
    ) -> None:
        root = tmp_path / "EG-IPT"
        _write_wav(root / "natural" / "take.wav")
        with pytest.raises(ValueError, match="pitch metadata"):
            list(_eg_ipt_sources(root, list(STANDARD_E_TUNING), None))
        root2 = tmp_path / "EG-IPT2"
        _write_wav(root2 / "natural" / "midi100_take.wav")
        with pytest.raises(ValueError, match="unreachable"):
            list(_eg_ipt_sources(root2, list(STANDARD_E_TUNING), None))

    def test_highest_string_position_prefers_low_fret(self) -> None:
        assert _highest_string_position(40, list(STANDARD_E_TUNING)) == (0, 0)
        assert _highest_string_position(64, list(STANDARD_E_TUNING)) == (5, 0)
        assert _highest_string_position(60, list(STANDARD_E_TUNING)) == (4, 1)
        assert _highest_string_position(20, list(STANDARD_E_TUNING)) is None


class TestGoatAdapter:
    def _goat_tree(self, root: Path) -> None:
        _write_wav(root / "player_a" / "take01.wav")
        (root / "player_a" / "take01.json").write_text(
            json.dumps(
                {
                    "effective_open_midi": list(STANDARD_E_TUNING),
                    "lead_notes": [
                        {
                            "start": 0.0,
                            "duration": 0.4,
                            "string": 2,
                            "fret": 2,
                            "techniques": ["bend"],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        _write_wav(root / "player_a" / "take02.wav")
        _write_wav(root / "player_b" / "take03.wav")

    def test_pairs_sidecars_and_tracks_players(self, tmp_path: Path) -> None:
        root = tmp_path / "GOAT"
        self._goat_tree(root)
        records = list(iter_goat_recordings(root))
        assert [r.audio.name for r in records] == ["take01.wav"]
        assert records[0].artist == "player_a"
        assert records[0].tab_path == root / "player_a" / "take01.json"
        assert [p.name for p in unpaired_goat_audio(root)] == [
            "take02.wav",
            "take03.wav",
        ]

    def test_sources_read_tabs_with_player_identity(self, tmp_path: Path) -> None:
        root = tmp_path / "GOAT"
        self._goat_tree(root)
        sources = list(_goat_sources(root, list(STANDARD_E_TUNING), None))
        assert len(sources) == 1
        note = sources[0].tab.lead[0]
        assert (note.pitch, note.string, note.fret) == (52, 2, 2)
        assert note.techniques == ["bend"]
        assert sources[0].artist == "player_a"

    def test_artist_override_and_missing_root(self, tmp_path: Path) -> None:
        root = tmp_path / "GOAT"
        self._goat_tree(root)
        sources = list(_goat_sources(root, list(STANDARD_E_TUNING), "Session X"))
        assert sources[0].artist == "Session X"
        with pytest.raises(ValueError, match="not a directory"):
            list(iter_goat_recordings(tmp_path / "missing"))


@pytest.mark.parametrize(
    "source",
    [
        "https://zenodo.org/records/10159492?download=1",
        "https://doi.org/10.5281/zenodo.10159492",
        "doi:10.5281/zenodo.10159492",
        "ＡＧ-ＰＴ-set",
    ],
)
def test_partial_aliases_mask_before_sampling(tmp_path: Path, source: str) -> None:
    from src.training.trainers import technique

    wav = _write_wav(tmp_path / "audio.wav", seconds=1)
    path = tmp_path / "labels.json"
    notes: list[dict] = [
        dict(start=0.05 * i, duration=0.04, string=0, fret=3, techniques=["slide"])
        for i in range(13)
    ]
    row = dict(version=1, dataset=source, lead_notes=notes)
    path.write_text(json.dumps(row))
    assert technique.extract_song_technique_dataset(path, wav) == ([], [])
    extract = technique.extract_song_temporal_technique_dataset
    assert len(extract(path, wav)[-1]) == 0
    notes[-1].update(verified_techniques=["bend"], techniques=["bend", "slide"])
    path.write_text(json.dumps(row))
    labels = extract(path, wav, max_notes=1)[-1]
    assert len(labels) == 1 and np.isfinite(labels).sum() == 1
    assert labels[0, technique.TECHNIQUE_CLASSES_V2.index("bend")] == 1


def test_preserve_partial_labels_when_reading_json(tmp_path: Path) -> None:
    from src.training.corpus_readers import read_local_tab
    from src.training.trainers.technique import _supervised_notes

    path = tmp_path / "tab.json"
    row = dict(
        verified_techniques=["bend", "slide"],
        lead_notes=[
            dict(
                start=0,
                duration=0.4,
                string=0,
                fret=3,
                techniques=["bend", "slide"],
                verified_techniques=["bend"],
            ),
            dict(
                start=0.5,
                duration=0.4,
                string=0,
                fret=1,
                techniques=[],
                verified_techniques=[],
            ),
        ],
    )
    path.write_text(json.dumps(row))
    tab = read_local_tab(path, list(STANDARD_E_TUNING))
    notes = _supervised_notes(dict(lead_notes=[note.model_dump() for note in tab.lead]))
    assert len(notes) == 1
    assert notes[0]["techniques"] == ["bend"]
    row["verified_techniques"] = ["slide"]
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="exceeds"):
        read_local_tab(path, list(STANDARD_E_TUNING))


def test_unknown_labels_are_excluded_from_temporal_fit() -> None:
    from src.ml.temporal_technique_head import fit_temporal_technique_head
    from src.ml.neural_guitar_heads import TECHNIQUE_CLASSES_V2
    import torch

    frames = np.zeros((2, 8, 92), dtype=np.float32)
    masks = np.ones((2, 8), dtype=bool)
    statics = np.zeros((2, 4), dtype=np.float32)
    labels = np.full((2, len(TECHNIQUE_CLASSES_V2)), np.nan, dtype=np.float32)
    with pytest.raises(ValueError, match="verified"):
        fit_temporal_technique_head(frames, masks, statics, labels, epochs=1)
    labels[:, 0] = [0.0, 1.0]
    model, metrics = fit_temporal_technique_head(
        frames, masks, statics, labels, epochs=1
    )
    assert all(torch.isfinite(weight).all() for weight in model.parameters())
    observed = metrics["class_metrics"]
    assert observed[TECHNIQUE_CLASSES_V2[0]]["known"] == 2
    assert observed[TECHNIQUE_CLASSES_V2[1]]["unknown"] == 2
    assert observed[TECHNIQUE_CLASSES_V2[1]]["f1"] is None
