"""Actual epoch exposure differs from unique corpus target prevalence."""

from __future__ import annotations

import pytest

from src.training.attack_exposure import audit_attack_exposure
from tests.training.test_training_tail_coverage import dataset, make_corpus


class TestAttackExposure:
    """Verify hand-counted overlap and minority cycling, with strict membership."""

    @pytest.mark.parametrize(
        "balance, examples, positives", [(False, 4, 1), (True, 6, 3)]
    )
    def test_real_epoch_counts(self, tmp_path, balance, examples, positives):
        ds = dataset(make_corpus(tmp_path / "corpus.h5", 17), balance=balance)
        report = audit_attack_exposure(ds, {"song"})
        assert report["totals"] == {
            "frames": 17,
            "unique_positive_cells": 1,
            "unique_cells": 17 * 6 * 20,
            "epoch_examples": examples,
            "epoch_positive_exposures": positives,
            "epoch_cell_exposures": examples * 8 * 6 * 20,
        }
        assert (
            report["inverse_frequency_weight"]
            == (examples * 8 * 6 * 20 - positives) / positives
        )

    @pytest.mark.parametrize("names", [set(), {"reserved"}, {"song", "reserved"}])
    def test_wrong_membership_refused(self, tmp_path, names):
        ds = dataset(make_corpus(tmp_path / "corpus.h5", 17))
        with pytest.raises(ValueError, match="training-only"):
            audit_attack_exposure(ds, names)

    @pytest.mark.parametrize(
        "damage", ["duplicate", "partition", "tail", "binary", "no_attacks"]
    )
    def test_invalid_exposure_refused(self, tmp_path, damage):
        ds = dataset(make_corpus(tmp_path / "corpus.h5", 17))
        if damage == "duplicate":
            ds.indices.append(ds.indices[0])
        elif damage == "partition":
            ds.silent_indices.clear()
        elif damage == "tail":
            ds.indices.pop()
            ds.active_indices.clear()
        elif damage == "binary":
            ds._attack_targets["song"][0, 0, 0] = 2
        else:
            ds._attack_targets["song"][:] = 0
        with pytest.raises(ValueError):
            audit_attack_exposure(ds, {"song"})

    def test_legacy_window_policy_refused(self, tmp_path):
        ds = dataset(
            make_corpus(tmp_path / "corpus.h5", 17), cover_training_tails=False
        )
        with pytest.raises(ValueError, match="complete attack coverage"):
            audit_attack_exposure(ds, {"song"})
