import pytest
from pydantic import ValidationError

from src.agents.multimodal_qa import NoteEvent, QAChartCorrection, parse_qa_output


def test_note_event_valid() -> None:
    note = NoteEvent(t=1.0, d=0.5, string=1, fret=12, expectedMidi=55.0)
    assert note.t == 1.0
    assert note.d == 0.5
    assert note.string == 1
    assert note.fret == 12
    assert note.expectedMidi == 55.0


def test_note_event_invalid_string() -> None:
    with pytest.raises(ValidationError):
        NoteEvent(t=1.0, d=0.5, string=6, fret=12, expectedMidi=55.0)  # String > 5

    with pytest.raises(ValidationError):
        NoteEvent(t=1.0, d=0.5, string=-1, fret=12, expectedMidi=55.0)  # String < 0


def test_note_event_invalid_fret() -> None:
    with pytest.raises(ValidationError):
        NoteEvent(t=1.0, d=0.5, string=1, fret=25, expectedMidi=55.0)  # Fret > 24

    with pytest.raises(ValidationError):
        NoteEvent(t=1.0, d=0.5, string=1, fret=-1, expectedMidi=55.0)  # Fret < 0


def test_qa_chart_correction_valid() -> None:
    correction = QAChartCorrection(
        corrections=[NoteEvent(t=1.0, d=0.5, string=1, fret=12, expectedMidi=55.0)],
        confidence=0.85,
        reasoning="Harmonics dictate this should be 12th fret instead of open.",
    )
    assert len(correction.corrections) == 1
    assert correction.confidence == 0.85
    assert "Harmonics" in correction.reasoning


def test_qa_chart_correction_invalid_confidence() -> None:
    with pytest.raises(ValidationError):
        QAChartCorrection(
            corrections=[],
            confidence=1.5,  # Confidence > 1.0
            reasoning="Too confident.",
        )

    with pytest.raises(ValidationError):
        QAChartCorrection(
            corrections=[],
            confidence=-0.1,  # Confidence < 0.0
            reasoning="Too doubtful.",
        )


class TestParseQaOutput:
    def test_wrapper_object(self) -> None:
        text = QAChartCorrection(
            corrections=[{"t": 0.1, "d": 0.25, "string": 1, "fret": 5}],
            confidence=0.9,
            reasoning="Looks good.",
        ).model_dump_json()
        result = parse_qa_output(text)
        assert len(result.corrections) == 1
        assert result.corrections[0].fret == 5
        assert result.confidence == 0.9

    def test_bare_single_note(self) -> None:
        result = parse_qa_output('{"t": 0.0, "d": 2.0, "string": 1, "fret": 5}')
        assert len(result.corrections) == 1
        assert result.corrections[0].t == 0.0
        assert result.confidence is None

    def test_bare_list_of_notes(self) -> None:
        result = parse_qa_output(
            '[{"t": 0.0, "d": 0.1, "string": 0, "fret": 3}, '
            '{"time": 0.5, "sus": 0.2, "string": 2, "fret": 7}]'
        )
        assert len(result.corrections) == 2
        assert result.corrections[1].t == 0.5

    def test_markdown_fenced_json(self) -> None:
        text = (
            '```json\n{"corrections": [{"t": 0.1, "d": 0.25, "string": 1, "fret": 5}], '
            '"confidence": 0.8, "reasoning": "ok"}\n```'
        )
        result = parse_qa_output(text)
        assert len(result.corrections) == 1
        assert result.confidence == 0.8

    def test_json_embedded_in_prose_with_trailing_text(self) -> None:
        text = (
            'Here is my analysis. {"corrections": [{"t": 0.4, "d": 0.2, '
            '"string": 0, "fret": 0}], "confidence": 0.7, '
            '"reasoning": "open string"} That covers the window.'
        )
        result = parse_qa_output(text)
        assert len(result.corrections) == 1
        assert result.corrections[0].string == 0

    def test_one_indexed_string_six_is_rejected(self) -> None:
        with pytest.raises(ValueError):
            parse_qa_output('{"t": 0.0, "d": 0.1, "string": 6, "fret": 0}')

    def test_zero_duration_is_preserved(self) -> None:
        result = parse_qa_output('{"t": 0.0, "d": 0.0, "string": 1, "fret": 5}')
        assert result.corrections[0].d == 0.0

    def test_invalid_notes_reject_the_whole_chart(self) -> None:
        with pytest.raises(ValueError):
            parse_qa_output(
                '[{"t": 0.0, "d": 0.1, "string": 1, "fret": 5}, '
                '{"t": 0.5, "d": 0.1, "string": 9, "fret": 3}]'
            )

    def test_wrapper_with_single_note_dict_corrections(self) -> None:
        text = (
            '{"corrections": {"t": 0.2, "d": 0.2, "string": 2, "fret": 4}, '
            '"confidence": 0.6, "reasoning": "single"}'
        )
        result = parse_qa_output(text)
        assert len(result.corrections) == 1
        assert result.corrections[0].fret == 4

    def test_think_blocks_are_stripped(self) -> None:
        text = (
            "<think>Analyzing the waveform...</think>\n"
            '{"corrections": [], "confidence": 1.0, "reasoning": "empty"}'
        )
        result = parse_qa_output(text)
        assert result.corrections == []

    def test_reasoning_only_text_raises(self) -> None:
        with pytest.raises(ValueError):
            parse_qa_output(
                "The user wants me to analyze the audio. It sounds like a guitar."
            )

    def test_empty_output_raises(self) -> None:
        with pytest.raises(ValueError):
            parse_qa_output("   ")

    def test_note_missing_fret_raises(self) -> None:
        with pytest.raises(ValueError):
            parse_qa_output('{"t": 0.0, "d": 2.0, "string": 1}')

    def test_final_json_wins_over_earlier_blobs(self) -> None:
        text = (
            'Thinking... {"corrections": [], "confidence": 0.0, "reasoning": "draft"} '
            'more analysis {"corrections": [{"t": 1.0, "d": 0.25, "string": 1, "fret": 5}], '
            '"confidence": 0.9, "reasoning": "final"}'
        )
        result = parse_qa_output(text)
        assert len(result.corrections) == 1
        assert result.corrections[0].fret == 5
        assert result.confidence == 0.9
