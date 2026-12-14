"""T-R26-3 temporal Conv1D-BiGRU technique head, extractor, dispatcher, and pooling."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.ml.neural_guitar_heads import (
    FEATURE_NAMES_V2,
    TECHNIQUE_CLASSES,
    TECHNIQUE_CLASSES_V2,
    NeuralGuitarTechniqueHead,
    TemporalGuitarTechniqueHead,
    extract_note_temporal_sequence,
)
from src.ml.tab_note_acoustics import (
    TEMPORAL_FRAME_DIM,
    TEMPORAL_STATIC_DIM,
    TEMPORAL_T_MAX,
)
from src.ml.technique_detector import detect_guitar_techniques
from src.ml.temporal_technique_head import (
    TEMPORAL_TECHNIQUE_HEAD_VERSION,
    fit_temporal_technique_head,
    load_temporal_technique_head,
    load_temporal_technique_head_if_available,
    save_temporal_technique_head,
)

SR = 22050
IDX = {name: i for i, name in enumerate(TECHNIQUE_CLASSES_V2)}


def _pluck_audio(seconds: float = 2.0, freq: float = 440.0) -> np.ndarray:
    time = np.arange(int(seconds * SR)) / SR
    return (0.5 * np.sin(2 * np.pi * freq * time)).astype(np.float32)


class TestTemporalSequenceExtractor:
    def test_shapes_dtype_and_static_conditioning(self) -> None:
        audio = _pluck_audio()
        seq, mask, static = extract_note_temporal_sequence(
            audio, SR, 0.5, 0.4, 55, 3.0, -2.0
        )
        assert seq.shape == (TEMPORAL_T_MAX, TEMPORAL_FRAME_DIM)
        assert seq.dtype == np.float32
        assert mask.shape == (TEMPORAL_T_MAX,)
        assert mask.dtype == bool
        assert static.shape == (TEMPORAL_STATIC_DIM,)
        assert np.allclose(
            static,
            [(55 - 24) / 72.0, 3.0 / 12.0, -2.0 / 12.0, np.log10(0.4)],
            atol=1e-5,
        )

    def test_z_normalization_over_active_frames_only(self) -> None:
        audio = _pluck_audio(1.0)
        seq, mask, _ = extract_note_temporal_sequence(audio, SR, 0.85, 0.1, 60)
        active = int(mask.sum())
        assert 0 < active < TEMPORAL_T_MAX
        assert np.all(seq[~mask] == 0.0)
        rows = seq[mask]
        stds = rows.std(axis=0)
        variable = stds > 1e-4
        assert variable.any()
        assert np.abs(rows[:, variable].mean(axis=0)).max() < 0.05
        assert np.allclose(stds[variable], 1.0, atol=0.05)
        assert np.all(rows[:, ~variable] == 0.0)

    def test_attack_lands_two_frames_after_window_start(self) -> None:
        time = np.arange(int(2.0 * SR)) / SR
        envelope = np.where(time >= 0.8, np.exp(-(time - 0.8) / 0.3), 0.0)
        audio = (0.6 * envelope * np.sin(2 * np.pi * 880.0 * time)).astype(np.float32)
        seq, mask, _ = extract_note_temporal_sequence(audio, SR, 0.8, 0.4, 69)
        mel_sum = seq[:, 40:80].sum(axis=1)
        assert bool(mask[0]) and bool(mask[1]) and bool(mask[2])
        assert float(mel_sum[2]) > float(max(mel_sum[0], mel_sum[1])) + 1.0

    def test_rejects_wrong_sample_rate_and_duration(self) -> None:
        with pytest.raises(ValueError, match="22050"):
            extract_note_temporal_sequence(_pluck_audio(), 44100, 0.5, 0.4, 55)
        with pytest.raises(ValueError, match="positive"):
            extract_note_temporal_sequence(_pluck_audio(), SR, 0.5, 0.0, 55)

    def test_stereo_and_empty_audio_inputs(self) -> None:
        mono = _pluck_audio()
        stereo = np.stack([mono, mono * 0.5], axis=0)
        seq, mask, static = extract_note_temporal_sequence(stereo, SR, 0.5, 0.4, 55)
        assert seq.shape == (TEMPORAL_T_MAX, TEMPORAL_FRAME_DIM)
        assert bool(mask.any())
        empty_seq, empty_mask, empty_static = extract_note_temporal_sequence(
            np.zeros(0, dtype=np.float32), SR, 0.5, 0.4, 55
        )
        assert np.all(empty_seq == 0.0)
        assert not empty_mask.any()
        assert empty_static.shape == (TEMPORAL_STATIC_DIM,)


class TestTemporalHeadArchitecture:
    def test_parameter_count_under_250k(self) -> None:
        head = TemporalGuitarTechniqueHead()
        count = sum(p.numel() for p in head.parameters())
        assert count < 250_000
        assert count > 100_000

    def test_forward_shape_and_finiteness(self) -> None:
        torch.manual_seed(0)
        head = TemporalGuitarTechniqueHead().eval()
        frames = torch.randn(3, 40, TEMPORAL_FRAME_DIM)
        mask = torch.ones(3, 40, dtype=torch.bool)
        mask[1, 25:] = False
        mask[2, 10:] = False
        static = torch.randn(3, TEMPORAL_STATIC_DIM)
        with torch.no_grad():
            logits = head(frames, mask, static)
        assert logits.shape == (3, len(TECHNIQUE_CLASSES_V2))
        assert torch.isfinite(logits).all()

    def test_padding_cannot_leak_into_output(self) -> None:
        torch.manual_seed(0)
        head = TemporalGuitarTechniqueHead().eval()
        rng = np.random.default_rng(1)
        short = torch.as_tensor(
            rng.standard_normal((25, TEMPORAL_FRAME_DIM)).astype(np.float32)
        )
        garbage = torch.as_tensor(
            (rng.standard_normal((15, TEMPORAL_FRAME_DIM)) * 50.0).astype(np.float32)
        )
        padded = torch.cat([short, garbage], dim=0)
        short_pad = torch.cat([short, torch.zeros(15, TEMPORAL_FRAME_DIM)], dim=0)
        short_mask = torch.ones(25, dtype=torch.bool)
        long_mask = torch.ones(40, dtype=torch.bool)
        long_mask[25:] = False
        static = torch.randn(1, TEMPORAL_STATIC_DIM)
        with torch.no_grad():
            alone = head(short.unsqueeze(0), short_mask.unsqueeze(0), static)
            full = head(padded.unsqueeze(0), long_mask.unsqueeze(0), static)
            batched = head(
                torch.stack([short_pad, padded]),
                torch.stack([long_mask, long_mask]),
                torch.stack([static[0], static[0]]),
            )
        assert torch.allclose(alone, batched[0:1], atol=1e-6)
        assert torch.allclose(full, batched[1:2], atol=1e-6)
        assert torch.isfinite(batched).all()

    def test_train_mode_bn_stats_ignore_padding_content(self) -> None:
        import copy

        torch.manual_seed(0)
        rng = np.random.default_rng(1)
        short = torch.as_tensor(
            rng.standard_normal((25, TEMPORAL_FRAME_DIM)).astype(np.float32)
        )
        head = TemporalGuitarTechniqueHead().train()
        mask = torch.ones(40, dtype=torch.bool)
        mask[25:] = False
        static = torch.randn(1, TEMPORAL_STATIC_DIM)
        variants = [
            torch.cat(
                [
                    short,
                    torch.as_tensor(
                        (rng.standard_normal((15, TEMPORAL_FRAME_DIM)) * 50.0).astype(
                            np.float32
                        )
                    ),
                ]
            ),
            torch.cat(
                [
                    short,
                    torch.as_tensor(
                        (rng.standard_normal((15, TEMPORAL_FRAME_DIM)) * -75.0).astype(
                            np.float32
                        )
                    ),
                ]
            ),
        ]
        stats = []
        for variant in variants:
            clone = copy.deepcopy(head)
            with torch.no_grad():
                clone(variant.unsqueeze(0), mask.unsqueeze(0), static)
            stats.append(clone.bn1.running_mean.clone())
        assert torch.equal(stats[0], stats[1])
        assert not torch.equal(stats[0], torch.zeros_like(stats[0]))

    def test_predict_proba_contract(self) -> None:
        torch.manual_seed(0)
        head = TemporalGuitarTechniqueHead()
        seq, mask, static = extract_note_temporal_sequence(
            _pluck_audio(1.0), SR, 0.3, 0.5, 55
        )
        probs = head.predict_proba(seq, mask, static)
        assert sorted(probs) == sorted(TECHNIQUE_CLASSES_V2)
        assert all(0.0 <= value <= 1.0 for value in probs.values())

    @pytest.mark.parametrize("suffix", (".pt", ".safetensors"))
    def test_checkpoint_round_trip(self, tmp_path: Path, suffix: str) -> None:
        torch.manual_seed(0)
        head = TemporalGuitarTechniqueHead()
        head.thresholds = {name: 0.61 for name in TECHNIQUE_CLASSES_V2}
        seq, mask, static = extract_note_temporal_sequence(
            _pluck_audio(1.0), SR, 0.3, 0.5, 55
        )
        expected = head.predict_proba(seq, mask, static)
        path = tmp_path / f"technique_head{suffix}"
        save_temporal_technique_head(path, head, training_summary={"train_notes": 3})
        loaded = load_temporal_technique_head(path)
        assert loaded.version == TEMPORAL_TECHNIQUE_HEAD_VERSION
        assert loaded.thresholds == head.thresholds
        assert loaded.predict_proba(seq, mask, static) == expected
        missing = load_temporal_technique_head_if_available(tmp_path / "none.pt")
        assert missing is None

    def test_checkpoint_suffix_validation(self, tmp_path: Path) -> None:
        head = TemporalGuitarTechniqueHead()
        with pytest.raises(ValueError, match="suffix"):
            save_temporal_technique_head(tmp_path / "head.json", head)
        with pytest.raises(ValueError, match="suffix"):
            load_temporal_technique_head(tmp_path / "head.json")

    def test_fit_validates_shapes_and_caps(self) -> None:
        frames = np.zeros((4, 12, TEMPORAL_FRAME_DIM), dtype=np.float32)
        masks = np.ones((4, 12), dtype=bool)
        statics = np.zeros((4, TEMPORAL_STATIC_DIM), dtype=np.float32)
        labels = np.zeros((4, len(TECHNIQUE_CLASSES_V2)), dtype=np.float32)
        with pytest.raises(ValueError, match="non-empty"):
            fit_temporal_technique_head(frames[:0], masks[:0], statics[:0], labels[:0])
        with pytest.raises(ValueError, match="disagree"):
            fit_temporal_technique_head(frames, masks[:, :5], statics, labels)
        with pytest.raises(ValueError, match="every technique class"):
            fit_temporal_technique_head(frames, masks, statics, labels[:, :6])
        with pytest.raises(ValueError, match="pos_weight_cap"):
            fit_temporal_technique_head(
                frames, masks, statics, labels, pos_weight_cap=13.0
            )


T_FIX = 32
CHROMA = slice(80, 92)
CONVERGENCE_GROUPS = (
    "hammer_on",
    "palm_mute",
    "hammer_on_palm_mute",
    "bend",
    "vibrato",
    "bend_vibrato",
    "plain",
)


def _synthetic_group(kind: str, n: int, seed: int):
    """Build template-driven synthetic note windows for one technique label set."""
    rng = np.random.default_rng(seed)
    seqs = np.zeros((n, T_FIX, TEMPORAL_FRAME_DIM), dtype=np.float32)
    labels = np.zeros((n, len(TECHNIQUE_CLASSES_V2)), dtype=np.float32)
    for i in range(n):
        base = rng.normal(0.0, 0.1, (T_FIX, TEMPORAL_FRAME_DIM)).astype(np.float32)
        hammer = kind in ("hammer_on", "hammer_on_palm_mute")
        muted = kind in ("palm_mute", "hammer_on_palm_mute")
        if hammer or muted:
            base[2, :] += 6.0
        if muted:
            labels[i, IDX["palm_mute"]] = 1.0
            base[3:12, :] *= 0.15
            base[12:, :] *= 0.05
        if hammer:
            labels[i, IDX["hammer_on"]] = 1.0
            base[2:, CHROMA] += np.linspace(0.0, 1.5, T_FIX - 2)[:, None]
        ramp = np.linspace(0.0, 2.5, T_FIX)[:, None]
        phase = 2.0 * np.pi * 2.5 * np.arange(T_FIX) / T_FIX
        if kind == "bend":
            labels[i, IDX["bend"]] = 1.0
            base[:, CHROMA] += ramp
        elif kind == "vibrato":
            labels[i, IDX["vibrato"]] = 1.0
            base[:, CHROMA] += (1.5 * np.sin(phase))[:, None]
        elif kind == "bend_vibrato":
            labels[i, IDX["bend"]] = 1.0
            labels[i, IDX["vibrato"]] = 1.0
            base[:, CHROMA] += ramp + (1.5 * np.sin(phase))[:, None]
        seqs[i] = base
    masks = np.ones((n, T_FIX), dtype=bool)
    statics = np.tile(np.array([0.4, 0.0, 0.0, -0.4], dtype=np.float32), (n, 1))
    return seqs, masks, statics, labels


def test_compound_fixture_has_one_attack_and_both_cues() -> None:
    plain, hammer, muted, combined = (
        _synthetic_group(kind, 3, 123)[0]
        for kind in ("plain", "hammer_on", "palm_mute", "hammer_on_palm_mute")
    )
    np.testing.assert_array_equal(combined[:, 2], muted[:, 2])
    np.testing.assert_array_equal(combined[:, 3:, :80], muted[:, 3:, :80])
    np.testing.assert_allclose(
        combined[:, 3:, CHROMA] - muted[:, 3:, CHROMA],
        hammer[:, 3:, CHROMA] - plain[:, 3:, CHROMA],
        atol=1e-6,
    )


@pytest.fixture(scope="module")
def fitted_multi_label_head():
    """Fit the head once per module on synthetic compound-technique fixtures."""
    train = [
        _synthetic_group(kind, 16, 100 + k) for k, kind in enumerate(CONVERGENCE_GROUPS)
    ]
    val = [
        _synthetic_group(kind, 8, 900 + k) for k, kind in enumerate(CONVERGENCE_GROUPS)
    ]

    def stack(pack):
        return tuple(np.concatenate([row[slot] for row in pack]) for slot in range(4))

    head, metrics = fit_temporal_technique_head(
        *stack(train),
        epochs=300,
        batch_size=16,
        lr=3e-3,
        seed=7,
        validation=stack(val),
    )
    with torch.no_grad():
        probs = torch.sigmoid(
            head(
                torch.as_tensor(stack(val)[0]),
                torch.as_tensor(stack(val)[1]),
                torch.as_tensor(stack(val)[2]),
            )
        ).numpy()
    return head, metrics, probs


class TestMultiLabelConvergence:
    def test_compound_bend_vibrato_coactivates(self, fitted_multi_label_head) -> None:
        _, metrics, probs = fitted_multi_label_head
        rows = probs[5 * 8 : 6 * 8]
        assert rows[:, IDX["bend"]].mean() > 0.5
        assert rows[:, IDX["vibrato"]].mean() > 0.5
        assert rows[:, IDX["hammer_on"]].mean() < 0.5
        assert rows[:, IDX["palm_mute"]].mean() < 0.5

    def test_compound_palm_mute_hammer_on_coactivates(
        self, fitted_multi_label_head
    ) -> None:
        _, _, probs = fitted_multi_label_head
        rows = probs[2 * 8 : 3 * 8]
        assert rows[:, IDX["hammer_on"]].mean() > 0.5
        assert rows[:, IDX["palm_mute"]].mean() > 0.5
        assert rows[:, IDX["bend"]].mean() < 0.5

    def test_single_labels_and_negatives_stay_separated(
        self, fitted_multi_label_head
    ) -> None:
        _, _, probs = fitted_multi_label_head
        assert probs[0 * 8 : 1 * 8, IDX["hammer_on"]].mean() > 0.5
        assert probs[1 * 8 : 2 * 8, IDX["palm_mute"]].mean() > 0.5
        assert probs[3 * 8 : 4 * 8, IDX["bend"]].mean() > 0.5
        assert probs[4 * 8 : 5 * 8, IDX["vibrato"]].mean() > 0.5
        assert probs[4 * 8 : 5 * 8, IDX["hammer_on"]].mean() < 0.5
        plain = probs[6 * 8 : 7 * 8]
        assert all(plain[:, c].mean() < 0.5 for c in range(len(TECHNIQUE_CLASSES_V2)))

    def test_metrics_carry_calibrated_thresholds(self, fitted_multi_label_head) -> None:
        _, metrics, _ = fitted_multi_label_head
        assert metrics["parameter_count"] < 250_000
        assert metrics["train_notes"] == 7 * 16
        assert metrics["val_notes"] == 7 * 8
        assert sorted(metrics["class_metrics"]) == sorted(TECHNIQUE_CLASSES_V2)
        for entry in metrics["class_metrics"].values():
            assert 0.50 <= entry["threshold"] <= 0.80


def _json_head_fixture(path: Path, n_out: int = len(TECHNIQUE_CLASSES)) -> Path:
    rng = np.random.default_rng(3)
    n_in = len(FEATURE_NAMES_V2)
    head = NeuralGuitarTechniqueHead(
        means=rng.standard_normal(n_in).astype(np.float32),
        stds=np.ones(n_in, dtype=np.float32),
        w1=(rng.standard_normal((n_in, 8)) * 0.3).astype(np.float32),
        b1=np.zeros(8, dtype=np.float32),
        w2=(rng.standard_normal((8, n_out)) * 0.3).astype(np.float32),
        b2=np.zeros(n_out, dtype=np.float32),
    )
    path.write_text(json.dumps(head.to_dict()), encoding="utf-8")
    return path


def _detector_notes() -> list[dict]:
    return [
        {"t": 0.2, "d": 0.12, "string": 5, "fret": 0},
        {"t": 0.7, "d": 0.12, "string": 4, "fret": 3},
        {"t": 1.3, "d": 0.12, "string": 4, "fret": 1},
    ]


class TestTechniqueDetectorIntegration:
    def test_json_head_backward_compatible(self, tmp_path: Path) -> None:
        json_path = _json_head_fixture(tmp_path / "technique_head.json")
        notes = _detector_notes()
        tagged, counts = detect_guitar_techniques(
            notes,
            _pluck_audio(),
            SR,
            enable_neural_head=True,
            technique_head_path=json_path,
        )
        assert set(counts) == {
            "hammer_on",
            "pull_off",
            "slide",
            "bend",
            "vibrato",
            "palm_mute",
        }
        probs = [n for n in tagged if "technique_probs" in n]
        assert probs
        assert all(len(n["technique_probs"]) == len(TECHNIQUE_CLASSES) for n in probs)

    def test_dsp_rules_without_any_checkpoint(self, tmp_path: Path) -> None:
        notes = _detector_notes()
        tagged, _ = detect_guitar_techniques(
            notes,
            _pluck_audio(),
            SR,
            enable_neural_head=False,
        )
        assert all("technique_probs" not in n for n in tagged)

    def test_explicit_json_ignores_temporal_sibling(self, tmp_path: Path) -> None:
        json_path = _json_head_fixture(tmp_path / "technique_head.json")
        torch.manual_seed(0)
        temporal = TemporalGuitarTechniqueHead()
        temporal.thresholds = {name: 0.77 for name in TECHNIQUE_CLASSES_V2}
        save_temporal_technique_head(tmp_path / "technique_head.pt", temporal)
        from src.ml.technique_detector import _resolve_technique_backend

        assert _resolve_technique_backend(json_path, True)[-1] == "json_mlp"

    def test_explicit_temporal_checkpoint_and_resampling(self, tmp_path: Path) -> None:
        torch.manual_seed(0)
        temporal = TemporalGuitarTechniqueHead()
        path = save_temporal_technique_head(tmp_path / "temporal.pt", temporal)
        tagged, _ = detect_guitar_techniques(
            _detector_notes(),
            _pluck_audio(),
            SR,
            enable_neural_head=True,
            technique_head_path=path,
        )
        assert all("technique_probs" in n for n in tagged)
        high_rate = _pluck_audio()
        resampled = np.repeat(high_rate, 2)
        tagged48, _ = detect_guitar_techniques(
            _detector_notes(),
            resampled,
            44100,
            enable_neural_head=True,
            technique_head_path=path,
        )
        assert all("technique_probs" in n for n in tagged48)

    def test_missing_explicit_temporal_checkpoint_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="Cannot load technique head"):
            detect_guitar_techniques(
                _detector_notes(),
                _pluck_audio(),
                SR,
                enable_neural_head=True,
                technique_head_path=tmp_path / "missing.pt",
            )
