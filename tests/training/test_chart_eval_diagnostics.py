"""Tests for the T-R26-1 ChartGenEval-style QA diagnostics and tail gates."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.check_holdout_promotion import METRICS, evaluate
from src.pipeline.stages.qa_policy import (
    QA_DIAGNOSTICS_VERSION,
    build_qa_diagnostics,
)
from src.training.checkpoint_evaluator import (
    METRICS as EVALUATOR_METRICS,
)
from src.training.checkpoint_evaluator import (
    _onset_timing_errors_ms,
    _song_tail_and_timing,
    paired_receipt,
)
from src.training.chart_eval_diagnostics import (
    compute_chart_tail_diagnostics,
    estimate_multigrid_phase_offset_sec,
    measure_separator_transient_drift,
)
from src.training.corpus_schema import CorpusNote
from src.training.event_metrics import onset_timing_error_p99_ms

BEAT_SEC = 0.5
BARS = 8
SAMPLE_RATE = 22050
ATTACK_T0 = 0.15
RESERVED_FIXTURE = [{"archive_sha256": "fixture"}]


def _grids() -> tuple[list[float], list[float], list[float]]:
    beat_times = [i * BEAT_SEC for i in range(BARS * 4)]
    bar_times = [i * 4 * BEAT_SEC for i in range(BARS)]
    eighth_times = sorted(
        set(beat_times) | {(a + b) / 2.0 for a, b in zip(beat_times, beat_times[1:])}
    )
    return bar_times, beat_times, eighth_times


def _beat_locked_onsets(count: int = 64) -> np.ndarray:
    onsets: list[float] = []
    t = 0.0
    while len(onsets) < count:
        onsets.append(t)
        t += BEAT_SEC if len(onsets) % 4 != 3 else BEAT_SEC / 2.0
    return np.array(onsets[:count])


def _attack_pair(
    rise_ref_sec: float = 0.008,
    rise_sep_sec: float = 0.076,
    sep_peak: float = 0.7,
    seed: int = 11,
) -> tuple[np.ndarray, np.ndarray]:
    n_samples = int(0.6 * SAMPLE_RATE)
    t_axis = np.arange(n_samples) / SAMPLE_RATE
    noise = np.random.default_rng(seed).standard_normal(n_samples)

    def envelope(rise_sec: float, peak: float) -> np.ndarray:
        env = np.zeros(n_samples)
        rise = (t_axis >= ATTACK_T0) & (t_axis < ATTACK_T0 + rise_sec)
        env[rise] = 0.5 * (1.0 - np.cos(np.pi * (t_axis[rise] - ATTACK_T0) / rise_sec))
        decay = t_axis >= ATTACK_T0 + rise_sec
        env[decay] = np.exp(-(t_axis[decay] - (ATTACK_T0 + rise_sec)) / 0.08)
        return env * peak

    reference = envelope(rise_ref_sec, 1.0) * noise
    separated = envelope(rise_sep_sec, sep_peak) * noise
    return reference, separated


class TestMultigridPhaseEstimator:
    @pytest.mark.parametrize("true_offset_ms", [0.0, 22.0, -45.0, 58.0])
    def test_recovers_injected_offsets_within_3ms(self, true_offset_ms: float) -> None:
        bar_times, beat_times, eighth_times = _grids()
        report = estimate_multigrid_phase_offset_sec(
            _beat_locked_onsets() + true_offset_ms / 1000.0,
            bar_times,
            beat_times,
            eighth_times,
        )
        assert abs(report.best_offset_ms - true_offset_ms) < 3.0
        assert report.n_notes == 64

    def test_flags_large_shifts_and_ignores_small_or_unaligned(self) -> None:
        bar_times, beat_times, eighth_times = _grids()
        onsets = _beat_locked_onsets()
        shifted = estimate_multigrid_phase_offset_sec(
            onsets + 0.022, bar_times, beat_times, eighth_times
        )
        assert shifted.flagged
        clean = estimate_multigrid_phase_offset_sec(
            onsets, bar_times, beat_times, eighth_times
        )
        assert not clean.flagged
        off_grid = estimate_multigrid_phase_offset_sec(
            np.arange(64) * 0.37 + 0.11, bar_times, beat_times, eighth_times
        )
        assert not off_grid.flagged
        assert off_grid.z_prominence < 2.5

    def test_insufficient_notes_are_never_flagged(self) -> None:
        bar_times, beat_times, eighth_times = _grids()
        report = estimate_multigrid_phase_offset_sec(
            _beat_locked_onsets(10) + 0.030, bar_times, beat_times, eighth_times
        )
        assert report.n_notes == 10
        assert not report.flagged

    def test_empty_inputs_and_invalid_parameters(self) -> None:
        report = estimate_multigrid_phase_offset_sec([], [], [], [])
        assert report.n_notes == 0
        assert not report.flagged
        with pytest.raises(ValueError):
            estimate_multigrid_phase_offset_sec([0.0], [], [0.0], [], tau_sec=0.0)


class TestTailDiagnostics:
    def test_nps_spike_burst_raises_p95_with_modest_mean(self) -> None:
        sparse = np.arange(0.0, 90.0, 0.75)
        burst = 45.0 + np.linspace(0.0, 1.0, 28)
        onsets = np.concatenate([sparse, burst])
        rng = np.random.default_rng(7)
        strings = rng.integers(0, 6, onsets.size)
        frets = rng.integers(0, 13, onsets.size)
        tail = compute_chart_tail_diagnostics(onsets, strings=strings, frets=frets)
        assert tail["n_notes"] == int(onsets.size)
        assert onsets.size / 91.0 < 3.0
        assert tail["local_nps_p95"] >= 10.0
        assert tail["max_nps_spike_ratio"] >= 5.0

    def test_four_note_loop_triggers_collapse_high(self) -> None:
        pattern = [(0, 0), (1, 2), (2, 3), (3, 5)]
        iois = [0.25, 0.25, 0.5, 1.0]
        onsets: list[float] = []
        strings: list[int] = []
        frets: list[int] = []
        t = 0.0
        for _ in range(30):
            for (s, f), ioi in zip(pattern, iois):
                onsets.append(t)
                strings.append(s)
                frets.append(f)
                t += ioi
        tail = compute_chart_tail_diagnostics(onsets, strings=strings, frets=frets)
        assert tail["four_gram_repeat_ratio"] > 0.6
        assert tail["four_gram_status"] == "collapse_high"

    def test_random_scatter_triggers_erratic_low(self) -> None:
        rng = np.random.default_rng(3)
        count = 220
        onsets = np.sort(rng.uniform(0.0, 120.0, count))
        tail = compute_chart_tail_diagnostics(
            onsets,
            strings=rng.integers(0, 6, count),
            frets=rng.integers(0, 25, count),
        )
        assert tail["four_gram_repeat_ratio"] < 0.05
        assert tail["four_gram_status"] == "erratic_low"

    def test_alignment_and_parameter_validation(self) -> None:
        with pytest.raises(ValueError):
            compute_chart_tail_diagnostics([0.0, 1.0], strings=[0], frets=[0, 1, 2])
        with pytest.raises(ValueError):
            compute_chart_tail_diagnostics([0.0, 1.0], window_sec=0.0)
        with pytest.raises(ValueError):
            compute_chart_tail_diagnostics([0.0], strings=[0])
        empty = compute_chart_tail_diagnostics([])
        assert empty["n_notes"] == 0
        assert empty["four_gram_status"] == "ok"


class TestSeparatorTransientDrift:
    def test_detects_smoothed_attack_ramp_lag(self) -> None:
        reference, separated = _attack_pair()
        report = measure_separator_transient_drift(
            reference, separated, sample_rate=SAMPLE_RATE, onset_times_sec=[ATTACK_T0]
        )
        assert report["n_onsets_measured"] == 1
        lag = report["p_centre_shift_median_ms"]
        assert 10.0 <= lag <= 24.0
        assert report["p_centre_shift_p95_ms"] >= abs(lag)
        assert report["attack_rise_delta_db"] < -1.0

    def test_identical_pair_reports_no_drift(self) -> None:
        reference, _ = _attack_pair()
        report = measure_separator_transient_drift(
            reference, reference, sample_rate=SAMPLE_RATE, onset_times_sec=[ATTACK_T0]
        )
        assert abs(report["p_centre_shift_median_ms"]) < 0.5
        assert report["p_centre_shift_p95_ms"] < 0.5
        assert abs(report["attack_rise_delta_db"]) < 1e-9

    def test_auto_detects_onsets_for_multi_attack_pair(self) -> None:
        rng = np.random.default_rng(21)
        n_samples = int(2.0 * SAMPLE_RATE)
        t_axis = np.arange(n_samples) / SAMPLE_RATE
        noise = rng.standard_normal(n_samples)
        multi = np.zeros(n_samples)
        for offset in (0.2, 0.7, 1.2):
            mask = (t_axis >= offset) & (t_axis < offset + 0.4)
            multi[mask] = noise[mask] * np.exp(-(t_axis[mask] - offset) / 0.08)
        report = measure_separator_transient_drift(
            multi, multi, sample_rate=SAMPLE_RATE
        )
        assert report["n_onsets_requested"] == 3
        assert report["n_onsets_measured"] == 3
        assert report["p_centre_shift_median_ms"] == 0.0

    def test_validation_errors(self) -> None:
        with pytest.raises(ValueError):
            measure_separator_transient_drift(
                np.zeros(1000), np.zeros(999), sample_rate=SAMPLE_RATE
            )
        with pytest.raises(ValueError):
            measure_separator_transient_drift(
                np.zeros(100), np.zeros(100), sample_rate=0
            )
        with pytest.raises(ValueError):
            measure_separator_transient_drift([], [], sample_rate=SAMPLE_RATE)


class TestOnsetTimingErrorP99:
    def test_uniform_error_matches_manual_percentile(self) -> None:
        predictions = [
            {"t": i * 0.5 + 0.010, "string": 0, "fret": 2} for i in range(50)
        ]
        references = [{"t": i * 0.5, "string": 0, "fret": 2} for i in range(50)]
        result = onset_timing_error_p99_ms(predictions, references)
        assert result["matched_events"] == 50
        assert abs(result["onset_timing_error_p99_ms"] - 10.0) < 1e-6

    def test_tail_event_survives_in_p99(self) -> None:
        predictions = [
            {
                "t": i * 0.5 + (0.045 if i >= 48 else 0.001),
                "string": 0,
                "fret": 0,
            }
            for i in range(50)
        ]
        references = [{"t": i * 0.5, "string": 0, "fret": 0} for i in range(50)]
        result = onset_timing_error_p99_ms(predictions, references)
        assert result["matched_events"] == 50
        p99 = result["onset_timing_error_p99_ms"]
        assert p99 is not None and 40.0 <= p99 <= 46.0

    def test_no_matches_returns_none_and_invalid_inputs_raise(self) -> None:
        result = onset_timing_error_p99_ms([], [])
        assert result["matched_events"] == 0
        assert result["onset_timing_error_p99_ms"] is None
        with pytest.raises(ValueError):
            onset_timing_error_p99_ms([], [], tolerance_seconds=-1.0)
        with pytest.raises(ValueError):
            onset_timing_error_p99_ms([], [], end_time=0.0)


def _corpus_notes(offset_sec: float, count: int = 40) -> list[CorpusNote]:
    return [
        CorpusNote(
            start=i * 0.25 + offset_sec,
            duration=0.2,
            pitch=52,
            string=i % 6,
            fret=2,
        )
        for i in range(count)
    ]


class TestCheckpointEvaluatorTailMetrics:
    def test_onset_timing_errors_use_50ms_matching(self) -> None:
        predicted = _corpus_notes(0.010)
        reference = _corpus_notes(0.0)
        errors = _onset_timing_errors_ms(predicted, reference)
        assert len(errors) == 40
        assert all(abs(error - 10.0) < 1e-6 for error in errors)
        assert _onset_timing_errors_ms([], reference) == []
        assert _onset_timing_errors_ms(predicted, []) == []

    def test_song_tail_and_timing_adds_receipt_keys(self) -> None:
        payload = _song_tail_and_timing(_corpus_notes(0.010), _corpus_notes(0.0))
        assert abs(payload["onset_timing_error_p99_ms"] - 10.0) < 1e-6
        assert payload["local_nps_p95"] > 0.0
        empty = _song_tail_and_timing([], _corpus_notes(0.0))
        assert empty["onset_timing_error_p99_ms"] is None

    def test_paired_receipt_carries_tail_keys(self) -> None:
        def run(run_id: str) -> dict:
            return {
                "metric_version": 1,
                "run_id": run_id,
                "songs": [
                    {
                        "song_id": "s1",
                        "artist_key": "a",
                        "archive_sha256": "x",
                        "audio_sha256": "au",
                        "annotation_sha256": "an",
                        "scores": {
                            **dict.fromkeys(EVALUATOR_METRICS, 0.7),
                            "onset_timing_error_p99_ms": 12.0,
                            "local_nps_p95": 4.0,
                        },
                    }
                ],
            }

        paired = paired_receipt(run("new"), run("old"))
        case = paired["cases"][0]
        assert case["candidate"]["onset_timing_error_p99_ms"] == 12.0
        assert case["baseline"]["local_nps_p95"] == 4.0
        assert paired["metrics"]["onset_f1_50ms"]["delta"] == 0.0


def _legacy_receipt(candidate_extra: dict | None = None) -> dict:
    case = {
        "archive_sha256": "fixture",
        "baseline": dict.fromkeys(METRICS, 0.75),
        "candidate": {**dict.fromkeys(METRICS, 0.75), **(candidate_extra or {})},
        "playability": "tie",
    }
    return {
        "baseline_id": "old",
        "candidate_id": "new",
        "independence_receipt": "admission.json",
        "listening_receipt": "listening.json",
        "cases": [case],
    }


class TestHoldoutPromotionCompatibility:
    def test_legacy_four_metric_receipt_unchanged(self) -> None:
        assert evaluate(_legacy_receipt(), RESERVED_FIXTURE) == []
        receipt = _legacy_receipt()
        receipt["cases"][0]["candidate"]["sustain_f1"] = 0.5
        assert evaluate(receipt, RESERVED_FIXTURE)[0].startswith("sustain_f1 regressed")

    def test_timing_gate_requires_telemetry_and_flags_blowups(self) -> None:
        issues = evaluate(_legacy_receipt(), RESERVED_FIXTURE, max_p99_onset_ms=40.0)
        assert any("onset_timing_error_p99_ms" in issue for issue in issues)
        over = _legacy_receipt({"onset_timing_error_p99_ms": 55.0})
        issues = evaluate(over, RESERVED_FIXTURE, max_p99_onset_ms=40.0)
        assert any("exceeds --max-p99-onset-ms" in issue for issue in issues)
        within = _legacy_receipt({"onset_timing_error_p99_ms": 30.0})
        assert evaluate(within, RESERVED_FIXTURE, max_p99_onset_ms=40.0) == []

    def test_nps_gate_flags_relative_regression(self) -> None:
        over = _legacy_receipt({"local_nps_p95": 12.0})
        over["cases"][0]["baseline"]["local_nps_p95"] = 10.0
        issues = evaluate(over, RESERVED_FIXTURE, max_nps_p95_regression=0.1)
        assert any("local_nps_p95 regressed" in issue for issue in issues)
        within = _legacy_receipt({"local_nps_p95": 10.5})
        within["cases"][0]["baseline"]["local_nps_p95"] = 10.0
        assert evaluate(within, RESERVED_FIXTURE, max_nps_p95_regression=0.1) == []

    def test_gates_off_ignore_new_keys(self) -> None:
        receipt = _legacy_receipt(
            {"onset_timing_error_p99_ms": 500.0, "local_nps_p95": 99.0}
        )
        receipt["cases"][0]["baseline"]["local_nps_p95"] = 1.0
        assert evaluate(receipt, RESERVED_FIXTURE) == []


class TestQaDiagnosticsWiring:
    def test_phase_and_tail_payloads(self) -> None:
        _, beat_times, _ = _grids()
        beats = [{"time": t, "measure": i // 4} for i, t in enumerate(beat_times)]
        notes = [{"t": float(t), "string": 0, "fret": 2} for t in _beat_locked_onsets()]
        payload = build_qa_diagnostics(notes, beats)
        assert payload["diagnostics_version"] == QA_DIAGNOSTICS_VERSION
        phase = payload["phase_alignment"]
        assert abs(phase["best_offset_ms"]) < 3.0
        assert phase["n_notes"] == 64
        assert "local_nps_p95" in payload["tail_metrics"]
        assert "four_gram_status" in payload["tail_metrics"]

    def test_bar_grid_derived_from_measure_changes(self) -> None:
        beat_times = [i * BEAT_SEC for i in range(16)]
        beats = [{"time": t, "measure": i // 4} for i, t in enumerate(beat_times)]
        notes = [{"t": float(t)} for t in _beat_locked_onsets(32)]
        payload = build_qa_diagnostics(notes, beats)
        assert payload["phase_alignment"]["n_notes"] == 32

    def test_never_raises_on_malformed_input(self) -> None:
        payload = build_qa_diagnostics(
            [{"t": "not-a-number"}, {"string": None}], [{"time": object()}]
        )
        assert payload["diagnostics_version"] == QA_DIAGNOSTICS_VERSION
        assert payload["phase_alignment"]["n_notes"] == 0
        broken = build_qa_diagnostics(
            [{"t": 1.0, "string": "abc", "fret": 0}],
            [{"time": 0.0, "measure": 0}],
        )
        assert broken["status"] == "error"

    def test_empty_chart_still_reports(self) -> None:
        payload = build_qa_diagnostics([], [])
        assert payload["diagnostics_version"] == QA_DIAGNOSTICS_VERSION
        assert payload["phase_alignment"]["n_notes"] == 0
        assert payload["tail_metrics"]["n_notes"] == 0

    def test_none_string_and_fret_do_not_error(self) -> None:
        _, beat_times, _ = _grids()
        beats = [{"time": t, "measure": i // 4} for i, t in enumerate(beat_times)]
        notes = [
            {"t": float(t), "string": None, "fret": None}
            for t in _beat_locked_onsets(32)
        ]
        payload = build_qa_diagnostics(notes, beats)
        assert "phase_alignment" in payload
        assert payload["phase_alignment"]["n_notes"] == 32

    def test_empty_grid_returns_zero_offset_and_short_chart_is_ok(self) -> None:
        phase = estimate_multigrid_phase_offset_sec([0.5, 1.0, 1.5], [], [], [])
        assert phase.best_offset_ms == 0.0
        assert phase.flagged is False
        tail = compute_chart_tail_diagnostics([0.5, 1.0, 1.5])
        assert tail["four_gram_status"] == "ok"

    def test_unsorted_references_in_onset_timing_errors(self) -> None:
        predicted = list(reversed(_corpus_notes(0.010, count=16)))
        reference = list(reversed(_corpus_notes(0.0, count=16)))
        errors = _onset_timing_errors_ms(predicted, reference)
        assert len(errors) == 16
        assert all(abs(err - 10.0) < 1e-6 for err in errors)

    def test_auto_detect_onsets_measures_smoothed_ramp_lag(self) -> None:
        ref, sep = _attack_pair()
        audit = measure_separator_transient_drift(
            ref, sep, sample_rate=SAMPLE_RATE, onset_times_sec=None
        )
        assert audit["n_onsets_measured"] >= 1
        assert audit["p_centre_shift_median_ms"] > 5.0
