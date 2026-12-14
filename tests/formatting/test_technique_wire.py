from __future__ import annotations

import json

from src.formatting.chart_serializer import serialize_arrangement


class TestTechniqueWire:
    """Verify techniques survive the package wire boundary."""

    def test_articulations_emit_consumer_fields_without_mutating_source(self):
        note = {
            "time": 1.0,
            "sus": 0.5,
            "string": 0,
            "fret": 9,
            "techniques": ["hammer_on", "palm_mute", "vibrato"],
            "bend_value": 1.5,
            "slide_to_fret": 12,
        }
        wire = json.loads(serialize_arrangement([note]))["notes"][0]
        assert (wire["ho"], wire["pm"], wire["vb"]) == (True, True, True)
        assert wire["bn"] == 1.5
        assert wire["sl"] == 12
        assert wire["techniques"] == note["techniques"]
        assert "sl" not in note
        assert "po" not in wire

    def test_unspecified_amounts_are_not_invented(self):
        wire = json.loads(
            serialize_arrangement(
                [{"time": 0, "string": 0, "fret": 5, "techniques": ["bend", "slide"]}]
            )
        )["notes"][0]
        assert "bn" not in wire
        assert "sl" not in wire
