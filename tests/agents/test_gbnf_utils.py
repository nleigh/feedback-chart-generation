from __future__ import annotations

import json

from src.agents.gbnf_utils import json_schema_to_gbnf, pydantic_to_gbnf
from src.models.chart import QAChartCorrection, QAChartPatch


class TestJsonSchemaToGbnf:
    def test_primitives(self) -> None:
        grammar = json_schema_to_gbnf(
            {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "count": {"type": "integer"},
                    "ratio": {"type": "number"},
                    "flag": {"type": "boolean"},
                },
                "required": ["name", "count", "ratio", "flag"],
            }
        )
        assert grammar.startswith("root ::=")
        assert "ws ::=" in grammar
        assert '"name"' in grammar and '"count"' in grammar

    def test_optional_fields_nestable(self) -> None:
        grammar = json_schema_to_gbnf(
            {
                "type": "object",
                "properties": {
                    "a": {"type": "integer"},
                    "b": {"type": "string"},
                },
            }
        )
        assert '"a"' in grammar and '"b"' in grammar

    def test_enum_and_array(self) -> None:
        grammar = json_schema_to_gbnf(
            {
                "type": "object",
                "properties": {
                    "items": {"type": "array", "items": {"type": "integer"}},
                    "kind": {"enum": ["x", "y"]},
                },
                "required": ["items", "kind"],
            }
        )
        assert '"kind"' in grammar and '"x"' in grammar

    def test_ref_resolution(self) -> None:
        grammar = json_schema_to_gbnf(
            {
                "type": "object",
                "properties": {"note": {"$ref": "#/$defs/Note"}},
                "required": ["note"],
                "$defs": {
                    "Note": {
                        "type": "object",
                        "properties": {"fret": {"type": "integer"}},
                        "required": ["fret"],
                    }
                },
            }
        )
        assert "note ::=" in grammar
        assert '"fret"' in grammar


class TestPydanticToGbnf:
    def test_patch_grammar_covers_diff_keys(self) -> None:
        grammar = pydantic_to_gbnf(QAChartPatch)
        for key in (
            "removed_indices",
            "modifications",
            "added_notes",
            "confidence",
            "reasoning",
        ):
            assert f'"{key}"' in grammar

    def test_correction_grammar_covers_wrapper(self) -> None:
        grammar = pydantic_to_gbnf(QAChartCorrection)
        assert '"corrections"' in grammar and '"confidence"' in grammar

    def test_grammar_is_balanced_text(self) -> None:
        grammar = pydantic_to_gbnf(QAChartPatch)
        assert grammar.strip().splitlines()[0].startswith("root ::=")
        defined = {
            line.split("::=")[0].strip()
            for line in grammar.strip().splitlines()
            if "::=" in line
        }
        assert "root" in defined and "ws" in defined
        assert "canonicalnote" in defined
        assert "qanotemodification" in defined
        _ = json.dumps({"grammar_chars": len(grammar)})
