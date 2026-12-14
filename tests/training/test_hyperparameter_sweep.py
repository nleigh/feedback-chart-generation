from __future__ import annotations


import pytest

from src.training.evidence_mode import RealEvidenceUnavailableError

from src.training.hyperparameter_sweep import (
    compute_candidate_score,
    compute_song_artist_disjoint_splits,
    compute_split_hashes,
    create_sweep_config,
    execute_single_run,
    extract_artist_and_song,
    rank_sweep_candidates,
    run_hyperparameter_sweep,
    select_best_candidate,
)


class TestSongArtistDisjointSplits:
    """Tests for song- and artist-disjoint dataset partitioning and hashing."""

    def test_extract_artist_and_song(self) -> None:
        assert extract_artist_and_song("Arctic-Monkeys_505_v3_p_am505_bass") == (
            "arctic_monkeys",
            "505",
        )
        assert extract_artist_and_song(
            "2Pac_California Love_NA_p_californialove_bass"
        ) == (
            "2pac",
            "california_love",
        )
        assert extract_artist_and_song(
            "Black Sabbath - Ironman_p_ironmanblacksabbath_rhythm"
        ) == (
            "black_sabbath",
            "ironman",
        )
        assert extract_artist_and_song("corpus_train_01") == ("train", "train_01")
        assert extract_artist_and_song("song_open_c_strum") == ("open", "open_c_strum")
        assert extract_artist_and_song("Artist__Song__Track") == ("artist", "song")

    def test_compute_song_artist_disjoint_splits_strict_isolation(self) -> None:
        items = [
            "Arctic-Monkeys_505_v3_p_am505_bass",
            "Arctic-Monkeys_505_v3_p_am505_lead",
            "Arctic-Monkeys_Do-I-Wanna-Know_v2_p_amdoiwanna_lead",
            "ACDC_Highway-To-Hell_v2_p_acdchighwaytohell_lead",
            "ACDC_TNT_v1_p_acdctntard_bass",
            "Beatles_Cant-Buy-Me-Love_v3_5_p_thebeatlescantbuymelove_lead",
            "Beatles_Help_v_p_helpsong_bass",
            "Bob-Marley_Natural-Mystic_NA_p_naturalmystic_bass",
            "Black-Sabbath_Ironman_p_ironmanblacksabbath_rhythm",
            "Black-Sabbath_War-Pigs_NA_p_warpigs_bass",
            "Radiohead_Creep_NA_p_creep_lead",
            "Radiohead_Karma-Police_NA_p_karmapolice_bass",
            "Nirvana_Smells-Like-Teen-Spirit_NA_p_slts_lead",
            "Nirvana_Come-As-You-Are_NA_p_caya_bass",
        ]

        splits = compute_song_artist_disjoint_splits(
            items, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, seed=42
        )

        train_set = set(splits["train"])
        val_set = set(splits["val"])
        test_set = set(splits["test"])

        assert len(train_set) > 0
        assert len(val_set) > 0
        assert len(test_set) > 0

        assert len(train_set & val_set) == 0
        assert len(train_set & test_set) == 0
        assert len(val_set & test_set) == 0

        train_artists = {extract_artist_and_song(i)[0] for i in train_set}
        val_artists = {extract_artist_and_song(i)[0] for i in val_set}
        test_artists = {extract_artist_and_song(i)[0] for i in test_set}

        assert len(train_artists & val_artists) == 0
        assert len(train_artists & test_artists) == 0
        assert len(val_artists & test_artists) == 0

        train_songs = {extract_artist_and_song(i)[1] for i in train_set}
        val_songs = {extract_artist_and_song(i)[1] for i in val_set}
        test_songs = {extract_artist_and_song(i)[1] for i in test_set}

        assert len(train_songs & val_songs) == 0
        assert len(train_songs & test_songs) == 0
        assert len(val_songs & test_songs) == 0

    def test_compute_song_artist_disjoint_splits_deterministic_seed(self) -> None:
        items = [f"Artist{i}_Song{i}_{j}_arr" for i in range(10) for j in range(2)]
        split1 = compute_song_artist_disjoint_splits(items, seed=123)
        split2 = compute_song_artist_disjoint_splits(items, seed=123)
        split3 = compute_song_artist_disjoint_splits(items, seed=999)

        assert split1 == split2
        assert split1["train"] != split3["train"]

    def test_compute_split_hashes(self) -> None:
        splits = {
            "train": ["ArtistA_Song1", "ArtistA_Song2"],
            "val": ["ArtistB_Song3"],
            "test": ["ArtistC_Song4"],
        }
        hashes = compute_split_hashes(splits, dataset_sha256="test_sha")
        assert "train" in hashes
        assert "val" in hashes
        assert "test" in hashes
        assert len(hashes["train"]) == 64

    def test_empty_splits(self) -> None:
        splits = compute_song_artist_disjoint_splits([])
        assert splits == {"train": [], "val": [], "test": []}


class TestCandidateRanking:
    """Tests for F1 and playability candidate ranking."""

    def test_compute_candidate_score(self) -> None:
        score1 = compute_candidate_score(val_f1=0.85, playability_violation_rate=0.01)
        score2 = compute_candidate_score(val_f1=0.85, playability_violation_rate=0.05)
        score3 = compute_candidate_score(val_f1=0.80, playability_violation_rate=0.01)

        assert score1 > score2
        assert score1 > score3

    def test_rank_sweep_candidates(self) -> None:
        runs = [
            {
                "r": 8,
                "val_string_fret_f1": 0.80,
                "val_playability_violation_rate": 0.05,
                "val_loss": 0.3,
            },
            {
                "r": 32,
                "val_string_fret_f1": 0.92,
                "val_playability_violation_rate": 0.01,
                "val_loss": 0.1,
            },
            {
                "r": 16,
                "val_string_fret_f1": 0.88,
                "val_playability_violation_rate": 0.02,
                "val_loss": 0.2,
            },
        ]

        with pytest.raises(
            RealEvidenceUnavailableError, match="retained real predictions"
        ):
            rank_sweep_candidates(runs)

    def test_select_best_candidate(self) -> None:
        runs = [
            {
                "r": 8,
                "val_string_fret_f1": 0.70,
                "val_playability_violation_rate": 0.05,
            },
            {
                "r": 32,
                "val_string_fret_f1": 0.95,
                "val_playability_violation_rate": 0.01,
            },
        ]
        with pytest.raises(RealEvidenceUnavailableError):
            select_best_candidate(runs)

    def test_select_best_candidate_empty(self) -> None:
        with pytest.raises(
            ValueError, match="Cannot select best candidate from empty runs list"
        ):
            select_best_candidate([])


class TestSweepConfig:
    """Tests for sweep configuration generation."""

    def test_default_sweep_config_structure(self) -> None:
        config = create_sweep_config()
        assert config["method"] == "bayes"
        assert config["metric"]["name"] == "val_string_fret_f1"
        assert config["metric"]["goal"] == "maximize"

        params = config["parameters"]
        assert "r" in params
        assert "lora_alpha" in params
        assert "learning_rate" in params
        assert "lora_dropout" in params
        assert 8 in params["r"]["values"]
        assert 16 in params["r"]["values"]
        assert 32 in params["r"]["values"]
        assert 16 in params["lora_alpha"]["values"]
        assert 32 in params["lora_alpha"]["values"]
        assert 64 in params["lora_alpha"]["values"]

    def test_custom_sweep_config(self) -> None:
        config = create_sweep_config(
            method="grid", metric_name="val_loss", goal="minimize"
        )
        assert config["method"] == "grid"
        assert config["metric"]["name"] == "val_loss"
        assert config["metric"]["goal"] == "minimize"


class TestExecuteSingleRun:
    """Require opt-in and exclude fabricated validation fields."""

    def test_missing_opt_in(self) -> None:
        with pytest.raises(RealEvidenceUnavailableError):
            execute_single_run()

    def test_explicit_fixture_measurements(self) -> None:
        result = execute_single_run(num_steps=2, simulate=True)
        assert result["production_eligible"] is False
        assert len(result["toy_measurements"]["losses"]) == 2
        assert "val_string_fret_f1" not in result
        assert "composite_score" not in result
        with pytest.raises(RealEvidenceUnavailableError):
            select_best_candidate([result])

    def test_invalid_steps(self) -> None:
        with pytest.raises(ValueError, match="1 through 100"):
            execute_single_run(num_steps=0, simulate=True)

    def test_no_external_logging(self) -> None:
        with pytest.raises(ValueError, match="external logging"):
            execute_single_run(simulate=True, use_wandb=True)


class TestRunHyperparameterSweep:
    """Simulated sweeps cannot produce eligible rankings or publish telemetry."""

    def test_missing_opt_in(self) -> None:
        with pytest.raises(RealEvidenceUnavailableError):
            run_hyperparameter_sweep(num_runs=3)

    def test_explicit_simulation(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import builtins

        original_import = builtins.__import__

        def reject_wandb(name, *args, **kwargs):
            if name == "wandb":
                raise AssertionError("Simulation tried to import external logging")
            return original_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", reject_wandb)
        monkeypatch.setenv("WANDB_MODE", "online")
        results = run_hyperparameter_sweep(num_runs=2, simulate=True)
        assert len(results) == 2
        assert all(r["status"] == "SIMULATED" for r in results)
        assert all("rank" not in r for r in results)
        assert all("composite_score" not in r for r in results)
