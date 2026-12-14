"""Unit tests for NeuralGuitarTechniqueHead and note technique feature extraction."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.train_neural_guitar_heads import fit_mlp_technique_head
from src.ml.neural_guitar_heads import (
    FEATURE_NAMES,
    TECHNIQUE_CLASSES,
    NeuralGuitarTechniqueHead,
    extract_note_technique_feature_vector,
    load_technique_head_if_available,
)


class TestNeuralGuitarTechniqueHead:
    """Verify 16-D note technique feature extraction, MLP training, and JSON serialization."""

    def test_extract_note_technique_feature_vector_shape_and_bounds(self) -> None:
        """Feature vector should be 16-D float32 with finite values."""
        vec = extract_note_technique_feature_vector(
            string_idx=3,
            fret=9,
            duration=0.35,
            ndb=-18.0,
            flux_ratio=1.8,
            attack_rise_db=1.2,
            h1_db=-20.0,
            hf_db=-45.0,
            has_prev_same_string=True,
            gap_sec=0.01,
            df=2,
            prev_dur=0.12,
            gliss_bridge_rel_db=-4.0,
            bend_peak_shift=0.85,
            centroid_std=0.16,
            has_upper_semitone_neighbor=False,
        )
        assert vec.shape == (len(FEATURE_NAMES),)
        assert vec.dtype == np.float32
        assert np.all(np.isfinite(vec))
        assert vec[7] == 1.0

    def test_fit_and_serialize_mlp_technique_head(self, tmp_path: Path) -> None:
        """MLP technique head should fit synthetic separable data and round-trip via JSON."""
        rng = np.random.default_rng(42)
        n_samples = 120
        x_tr = rng.uniform(0.0, 1.0, size=(n_samples, len(FEATURE_NAMES))).astype(
            np.float32
        )
        y_tr = np.zeros((n_samples, len(TECHNIQUE_CLASSES)), dtype=np.float32)
        # Synthetic rule: hammer_on when feature 7 (has_prev_contig) > 0.5 and feature 9 (df_signed) > 0.1
        x_tr[:40, 7] = 1.0
        x_tr[:40, 9] = 0.25
        y_tr[:40, 0] = 1.0
        # Synthetic rule: bend when feature 13 (bend_peak_shift) > 0.6
        x_tr[40:80, 13] = 0.85
        y_tr[40:80, 3] = 1.0

        head, metrics = fit_mlp_technique_head(x_tr, y_tr, epochs=220, lr=0.04, seed=42)
        assert metrics["train_notes"] == n_samples
        assert metrics["class_metrics"]["hammer_on"]["f1"] >= 0.85
        assert metrics["class_metrics"]["bend"]["f1"] >= 0.85

        model_file = tmp_path / "technique_head.json"
        model_file.write_text(json.dumps(head.to_dict()), encoding="utf-8")
        loaded = load_technique_head_if_available(model_file)
        assert isinstance(loaded, NeuralGuitarTechniqueHead)

        ho_probs = loaded.predict_proba(x_tr[0])
        bend_probs = loaded.predict_proba(x_tr[50])
        assert ho_probs["hammer_on"] > 0.65
        assert bend_probs["bend"] > 0.65
