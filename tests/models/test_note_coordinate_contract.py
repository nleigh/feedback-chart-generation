from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.agents.multimodal_qa import coerce_note_dict, parse_qa_output
from src.formatting.chart_serializer import serialize_arrangement, serialize_notation
from src.models.chart import CanonicalNote, NOTE_CONTRACT_VERSION, QANoteModification
from src.models.crnn_contract import runtime_contract
from src.models.playability import resolve_string_conflicts, validate_string_intervals
from src.models.tab_prediction import TabNote
from src.packaging.sloppak_compat import wire_note
from src.training.label_generator import LABEL_CONTRACT_VERSION, create_binary_targets
from src.training.qa_quality import window_notes
from src.training.visualize_charts import _normalize_note


class TestNoteCoordinateContract:
    @pytest.mark.parametrize("time_key", ["t", "time", "time_seconds"])
    @pytest.mark.parametrize(
        "duration_key", ["d", "sus", "sustain", "duration", "duration_seconds"]
    )
    def test_aliases_agree_across_consumers(self, time_key, duration_key):
        note = {
            time_key: 1.0,
            duration_key: 0.5,
            "string": 1,
            "fret": 5,
            "techniques": ["vibrato"],
        }
        original = dict(note)
        expected = np.zeros((30, 6, 20), dtype=np.int8)
        expected[10:15, 1, 5] = 1
        np.testing.assert_array_equal(create_binary_targets([note], 30, 0.1), expected)
        canonical = CanonicalNote.model_validate(note)
        assert (canonical.t, canonical.d) == (1.0, 0.5)
        prediction = TabNote.model_validate(note)
        assert (prediction.time_seconds, prediction.duration_seconds) == (1.0, 0.5)
        resolved = resolve_string_conflicts([note])[0]
        exported = json.loads(serialize_arrangement([note]))["notes"][0]
        assert resolved["sus"] == exported["sus"] == 0.5
        assert exported["techniques"] == ["vibrato"]
        assert json.loads(serialize_notation([note]))["notes"][0]["duration"] == 0.5
        assert wire_note(note)["sus"] == 0.5
        assert _normalize_note(note)["sus"] == 0.5
        assert coerce_note_dict(note)["d"] == 0.5
        clipped = window_notes([note], 0.75, 1)[0]
        assert (clipped["time"], clipped["sus"]) == (0.25, 0.5)
        assert clipped["techniques"] == ["vibrato"]
        assert note == original

    @pytest.mark.parametrize(
        "change",
        [
            {"time": 2.0},
            {"sus": 0.75},
            {"string": True},
            {"fret": 1.5},
            {"string": 6},
            {"d": -0.1},
            {"t": float("nan")},
            {"d": float("inf")},
            {"t": 1e308, "d": 1e308},
        ],
    )
    def test_invalid_or_ambiguous_coordinates_are_rejected(self, change):
        note = {"t": 1.0, "d": 0.5, "string": 1, "fret": 5, **change}
        for consumer in [CanonicalNote.model_validate, TabNote.model_validate]:
            with pytest.raises(ValueError):
                consumer(note)
        for consumer in [
            validate_string_intervals,
            resolve_string_conflicts,
            serialize_arrangement,
            serialize_notation,
        ]:
            with pytest.raises(ValueError):
                consumer([note])
        assert coerce_note_dict(note) is None
        assert wire_note(note) is None
        report = {}
        assert not create_binary_targets([note], 30, 0.1, report=report).any()
        assert report["exclusions"]["invalid_note"] == 1

    def test_equivalent_duplicate_aliases_are_normalized(self):
        note = {"t": "1", "time": 1.0, "d": 0.0, "sustain": "0", "s": 1, "f": 5}
        exported = json.loads(serialize_arrangement([note]))["notes"][0]
        assert exported == {
            "time": 1.0,
            "sus": 0.0,
            "string": 1,
            "fret": 5,
            "expectedMidi": 50,
            "noteName": "D3",
            "t": 1.0,
            "s": 1,
            "f": 5,
        }
        assert coerce_note_dict(note)["d"] == 0.0
        assert create_binary_targets([note], 30, 0.1).sum() == 1

    def test_high_frets_remain_chart_events_with_explicit_label_exclusion(self):
        note = {"t": 1.0, "duration": 0.5, "string": 0, "fret": 24}
        assert json.loads(serialize_arrangement([note]))["notes"][0]["fret"] == 24
        report = {}
        assert not create_binary_targets([note], 30, 0.1, report=report).any()
        assert report["exclusions"]["unsupported_fret"] == 1

    @pytest.mark.parametrize("field", ["index", "d", "string", "fret"])
    def test_sparse_patch_rejects_boolean_coordinates(self, field):
        with pytest.raises(ValueError):
            QANoteModification.model_validate({"index": 0, field: True})

    @pytest.mark.parametrize("duration", [float("nan"), float("inf")])
    def test_sparse_patch_rejects_nonfinite_duration(self, duration):
        with pytest.raises(ValueError):
            QANoteModification(index=0, d=duration)

    def test_invalid_qa_wrapper_cannot_be_salvaged_from_inner_notes(self):
        payload = {
            "corrections": [
                {"t": 1, "d": 0.5, "string": 0, "fret": 5, "techniques": []},
                {"t": 2, "d": 0.5, "sus": 9, "string": 0, "fret": 5},
            ],
            "confidence": 1.0,
        }
        with pytest.raises(ValueError):
            parse_qa_output("```json\n" + json.dumps(payload) + "\n```")

    def test_checked_in_artifact_names_current_note_and_label_contracts(self):
        runtime = runtime_contract()
        document = json.loads(Path("configs/models/crnn_artifact.json").read_text())
        assert document["runtime"] == runtime
        assert runtime["note_contract_version"] == NOTE_CONTRACT_VERSION
        assert runtime["label_contract_version"] == LABEL_CONTRACT_VERSION
        assert LABEL_CONTRACT_VERSION == "canonical-clipped-intervals-v3"
        assert document["quality_report"] is None
