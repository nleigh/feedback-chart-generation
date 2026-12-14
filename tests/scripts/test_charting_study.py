from __future__ import annotations
import numpy as np
import pytest
from scripts import charting_study as study
from src.ml.guitar_acoustics import estimate_note_inharmonicity, measure_inharmonicity


def test_inharmonicity_support() -> None:
    t = np.arange(44100) / 44100
    signal = sum(
        np.sin(2 * np.pi * 110 * n * np.sqrt(1 + 0.00015 * n * n) * t) / n
        for n in range(1, 8)
    )
    stereo = np.stack((signal, -signal))
    result = measure_inharmonicity(stereo, 44100, 110)
    assert result["usable_partials"] >= 4
    assert result["coefficient"] == pytest.approx(0.00015, abs=0.00002)
    assert estimate_note_inharmonicity(stereo, 44100, 110) == result["coefficient"]
    assert measure_inharmonicity(stereo * 0, 44100, 110)["usable_partials"] == 0


def test_pulse_candidates() -> None:
    scores = study.pulse_trial(
        dict(
            observed=[0, 1, 2],
            reference=[0, 0.5, 1, 1.5, 2],
            decoders={"other": [0, 0, 1]},
        )
    )
    assert scores["double"]["f1"] == 1
    assert scores["other"]["extra"] == 1
    assert study.compare_times([1], [1.01], 0.025)["median_ms"] == pytest.approx(10)


def test_lyric_disagreement() -> None:
    result = study.lyric_trial(
        dict(
            ids=["a", "b"],
            tracks={"x": {"a": [0, 1]}, "y": {"a": [0.2, 1], "b": [1, 2]}},
            tolerance_ms=100,
        )
    )
    assert all(row["review"] for row in result)
    assert result[0]["spread_ms"] == 200


def test_locked_path() -> None:
    data = dict(
        open_midi=[40, 45, 50, 55, 59, 64],
        chords=[
            dict(time=0, pitches=[55, 59], lock=[[3, 0], [4, 0]]),
            dict(time=1, pitches=[57, 60]),
        ],
    )
    paths = study.grip_trial(data)
    assert 1 <= len(paths) <= 3
    assert all(p["grips"][0] == ((3, 0), (4, 0)) for p in paths)
    data["chords"][1]["held"] = True
    with pytest.raises(ValueError):
        study.grip_trial(data)


def test_overlap_and_identity() -> None:
    event = dict(time=0, duration=2, string=0, fret=5)
    data = dict(
        open_midi=[40, 45, 50, 55, 59, 64],
        arrangement=dict(notes=[event]),
        index=0,
        crop=[1, 3],
        audio="a" * 64,
        model="b" * 64,
        stem="c" * 64,
    )
    result = study.audition_trial(data)
    assert result["notes"][0]["onset"] == -1
    data["arrangement"]["notes"].append(dict(event, string=1, fret=0))
    with pytest.raises(ValueError, match="unison"):
        study.audition_trial(data)
    data["arrangement"]["notes"] = [event] * 97
    with pytest.raises(ValueError, match="narrower"):
        study.audition_trial(data)


def test_attribution() -> None:
    result = study.attribution_trial(
        dict(
            events=[
                dict(
                    id="a",
                    section="solo",
                    reference=dict(player="a", role="lead", cents=[0, 100]),
                ),
                dict(id="b", section="solo", reference=None),
            ],
            runs=dict(
                local=dict(a=dict(player="b", role="lead", cents=[0, 90]), b=None)
            ),
        )
    )["local"]["solo"]
    assert result["wrong_player"] == 1 and result["wrong_role"] == 0
    assert result["curve_mae_cents"] == 5 and result["abstained"] == 1


def test_shot_gaps() -> None:
    shot = dict(
        id="a",
        offset_ms=[0, 5, 10],
        visible=True,
        continuous=True,
        take_verified=True,
        selected=True,
        motion_verified=True,
    )
    rows = study.video_trial(
        dict(
            limit_ms=15,
            shots=[
                shot,
                dict(shot, id="b", selected=False),
                dict(shot, id="c", offset_ms=[-10, 0, 10]),
            ],
        )
    )
    assert [r["audio_only"] for r in rows] == [False, True, True]


def test_attempts() -> None:
    with pytest.raises(ValueError):
        study.practice_trial(dict(opt_in=False))
    row = dict(setup="one", speed=1, total=5, correct=4, song_prior=0.5, verified=True)
    data = dict(
        opt_in=True,
        attempts=[
            dict(row, song=song, time=i, withdrawn=i == 2)
            for i, song in enumerate("aabcd")
        ],
    )
    rows = study.practice_trial(data)["held_out"]
    assert [r["support"] for r in rows] == [0, 2, 3]
    assert rows[-1]["player_error"] == pytest.approx(0)
