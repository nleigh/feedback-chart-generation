from src.agents.multimodal_qa import (
    NoteEvent,
    process_qa_corrections,
    extract_local_chart,
)


def test_extract_local_chart():
    global_notes = [
        NoteEvent(t=5.0, d=0.1, string=0, fret=0, expectedMidi=40.0),
        NoteEvent(t=15.0, d=0.1, string=0, fret=0, expectedMidi=40.0),
        NoteEvent(t=25.0, d=0.1, string=0, fret=0, expectedMidi=40.0),
    ]

    local = extract_local_chart(global_notes, 10.0, 20.0)
    assert len(local) == 1
    assert local[0].t == 5.0  # 15.0 - 10.0


def test_center_trust_overlap_first_window():
    # 0.0 to 10.0, trust start=0.0, trust end=9.0 (since untrusted margin is 1.0)
    local_notes = [
        NoteEvent(
            t=0.5, d=0.1, string=0, fret=0, expectedMidi=40.0
        ),  # trusted (start=0.0)
        NoteEvent(t=5.0, d=0.1, string=0, fret=0, expectedMidi=40.0),  # trusted
        NoteEvent(t=9.5, d=0.1, string=0, fret=0, expectedMidi=40.0),  # untrusted
    ]

    trusted = process_qa_corrections(
        local_notes,
        window_start=0.0,
        window_end=10.0,
        total_duration=30.0,
        untrusted_margin=1.0,
    )

    assert len(trusted) == 2
    assert trusted[0].t == 0.5
    assert trusted[1].t == 5.0


def test_center_trust_overlap_middle_window():
    # 8.0 to 18.0, trust start=1.0, trust end=9.0
    local_notes = [
        NoteEvent(t=0.5, d=0.1, string=0, fret=0, expectedMidi=40.0),  # untrusted
        NoteEvent(t=5.0, d=0.1, string=0, fret=0, expectedMidi=40.0),  # trusted
        NoteEvent(t=9.5, d=0.1, string=0, fret=0, expectedMidi=40.0),  # untrusted
    ]

    trusted = process_qa_corrections(
        local_notes,
        window_start=8.0,
        window_end=18.0,
        total_duration=30.0,
        untrusted_margin=1.0,
    )

    assert len(trusted) == 1
    assert trusted[0].t == 13.0  # 5.0 + 8.0


def test_center_trust_overlap_last_window():
    # 24.0 to 30.0, trust start=1.0, trust end=6.0
    local_notes = [
        NoteEvent(t=0.5, d=0.1, string=0, fret=0, expectedMidi=40.0),  # untrusted
        NoteEvent(t=5.0, d=0.1, string=0, fret=0, expectedMidi=40.0),  # trusted
        NoteEvent(
            t=5.8, d=0.1, string=0, fret=0, expectedMidi=40.0
        ),  # trusted (no right margin)
    ]

    trusted = process_qa_corrections(
        local_notes,
        window_start=24.0,
        window_end=30.0,
        total_duration=30.0,
        untrusted_margin=1.0,
    )

    assert len(trusted) == 2
    assert trusted[0].t == 29.0
    assert trusted[1].t == 29.8
