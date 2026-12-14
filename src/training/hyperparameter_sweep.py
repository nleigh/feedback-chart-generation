from __future__ import annotations

import hashlib
import random
import re
from itertools import islice, product
from typing import Any

import torch

from src.training.gemma_qlora_trainer import GemmaQLoRAConfig
from src.training.evidence_mode import (
    RealEvidenceUnavailableError,
    require_simulation_opt_in,
)
from src.training.gemma_simulation import simulate_training


def extract_artist_and_song(identifier: str) -> tuple[str, str]:
    """Extract normalized artist and song names from a dataset key or asset identifier.

    Args:
        identifier: Dataset key, filename, or unique identifier.

    Returns:
        Tuple of (normalized_artist, normalized_song).
    """
    clean_id = identifier.strip()

    if "__" in clean_id:
        parts = clean_id.split("__")
        artist = parts[0].strip()
        song = parts[1].strip() if len(parts) > 1 else parts[0].strip()
    elif clean_id.startswith("corpus_") or clean_id.startswith("song_"):
        parts = clean_id.split("_")
        if len(parts) >= 3:
            song = "_".join(parts[1:])
            artist = parts[1]
        else:
            song = clean_id
            artist = clean_id
    elif " - " in clean_id:
        artist_part, rest = clean_id.split(" - ", 1)
        artist = artist_part.strip()
        song = rest.split("_")[0].strip() if "_" in rest else rest.strip()
    elif "_" in clean_id:
        parts = clean_id.split("_")
        artist = parts[0].strip()
        song = parts[1].strip() if len(parts) > 1 else parts[0].strip()
    else:
        artist = clean_id
        song = clean_id

    norm_artist = re.sub(r"[^a-zA-Z0-9]+", "_", artist).strip("_").lower() or "unknown"
    norm_song = re.sub(r"[^a-zA-Z0-9]+", "_", song).strip("_").lower() or "unknown"
    return norm_artist, norm_song


def compute_song_artist_disjoint_splits(
    items: list[str],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[str]]:
    """Partition dataset items into deterministic splits strictly disjoint by song and artist.

    Uses connected component clustering on artist and song identifiers so that no artist
    or song appears in more than one partition.

    Args:
        items: List of dataset keys, arrangement names, or asset identifiers.
        train_ratio: Proportion of clusters assigned to training.
        val_ratio: Proportion of clusters assigned to validation.
        test_ratio: Proportion of clusters assigned to test.
        seed: Random seed for deterministic cluster shuffling.

    Returns:
        Dictionary mapping 'train', 'val', and 'test' to sorted lists of items.
    """
    if not items:
        return {"train": [], "val": [], "test": []}

    item_to_entities: dict[str, tuple[str, str]] = {}
    artist_to_items: dict[str, list[str]] = {}
    song_to_items: dict[str, list[str]] = {}

    for item in items:
        artist, song = extract_artist_and_song(item)
        item_to_entities[item] = (artist, song)
        artist_to_items.setdefault(artist, []).append(item)
        song_to_items.setdefault(song, []).append(item)

    visited_items: set[str] = set()
    clusters: list[list[str]] = []

    for item in sorted(items):
        if item in visited_items:
            continue

        cluster: list[str] = []
        queue: list[str] = [item]
        visited_items.add(item)

        while queue:
            curr = queue.pop(0)
            cluster.append(curr)
            curr_artist, curr_song = item_to_entities[curr]

            for neighbor in artist_to_items.get(curr_artist, []):
                if neighbor not in visited_items:
                    visited_items.add(neighbor)
                    queue.append(neighbor)

            for neighbor in song_to_items.get(curr_song, []):
                if neighbor not in visited_items:
                    visited_items.add(neighbor)
                    queue.append(neighbor)

        clusters.append(sorted(cluster))

    clusters.sort(key=lambda c: c[0])
    rng = random.Random(seed)
    shuffled_clusters = clusters.copy()
    rng.shuffle(shuffled_clusters)

    n_clusters = len(shuffled_clusters)
    if n_clusters == 1:
        train_clusters = shuffled_clusters
        val_clusters: list[list[str]] = []
        test_clusters: list[list[str]] = []
    elif n_clusters == 2:
        train_clusters = [shuffled_clusters[0]]
        val_clusters = [shuffled_clusters[1]]
        test_clusters = []
    else:
        n_val = max(1, int(round(n_clusters * val_ratio)))
        n_test = max(1, int(round(n_clusters * test_ratio)))
        n_train = max(1, n_clusters - n_val - n_test)

        train_clusters = shuffled_clusters[:n_train]
        val_clusters = shuffled_clusters[n_train : n_train + n_val]
        test_clusters = shuffled_clusters[n_train + n_val :]

    train_items = sorted([item for cl in train_clusters for item in cl])
    val_items = sorted([item for cl in val_clusters for item in cl])
    test_items = sorted([item for cl in test_clusters for item in cl])

    return {
        "train": train_items,
        "val": val_items,
        "test": test_items,
    }


def compute_split_hashes(
    splits: dict[str, list[str]], dataset_sha256: str = ""
) -> dict[str, str]:
    """Compute deterministic SHA256 hashes for dataset split partitions.

    Args:
        splits: Dictionary mapping split names to lists of item keys.
        dataset_sha256: Optional dataset parent file SHA256 checksum.

    Returns:
        Dictionary mapping split names to hexadecimal SHA256 digest strings.
    """
    hashes: dict[str, str] = {}
    for split_name, split_items in splits.items():
        payload = f"{dataset_sha256}\n" + "\n".join(sorted(split_items))
        hashes[split_name] = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return hashes


def compute_candidate_score(
    val_f1: float,
    playability_violation_rate: float,
    baseline_f1: float = 0.0062,
    baseline_playability: float = 0.0465,
    f1_weight: float = 1.0,
    playability_weight: float = 0.5,
) -> float:
    """Compute composite candidate ranking score favoring higher F1 and reduced playability violations.

    Args:
        val_f1: Validation exact string-fret F1 score (0.0 to 1.0).
        playability_violation_rate: Fraction of invalid fretboard frames (0.0 to 1.0).
        baseline_f1: Reference baseline F1 score.
        baseline_playability: Reference baseline playability violation rate.
        f1_weight: Weight multiplier for F1 score.
        playability_weight: Weight multiplier for playability violation reduction.

    Returns:
        Scalar composite ranking score (higher is better).
    """
    playability_penalty = playability_weight * playability_violation_rate
    score = (f1_weight * val_f1) - playability_penalty
    return round(float(score), 6)


def rank_sweep_candidates(
    runs: list[dict[str, Any]],
    baseline_f1: float = 0.0062,
    baseline_playability: float = 0.0465,
) -> list[dict[str, Any]]:
    """Reject candidate selection until measured adapter-bound evidence exists."""
    raise RealEvidenceUnavailableError(
        "Gemma candidate ranking requires retained real predictions and evaluated adapter identity"
    )


def select_best_candidate(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Select top-ranked checkpoint candidate from evaluated sweep runs.

    Args:
        runs: List of candidate runs.

    Returns:
        Best run dictionary.

    Raises:
        ValueError: If runs list is empty.
    """
    if not runs:
        raise ValueError("Cannot select best candidate from empty runs list")

    ranked = rank_sweep_candidates(runs)
    return ranked[0]


def create_sweep_config(
    method: str = "bayes",
    metric_name: str = "val_string_fret_f1",
    goal: str = "maximize",
) -> dict[str, Any]:
    """Generate Weights & Biases hyperparameter sweep configuration dictionary.

    Parameters
    ----------
    method : str, optional
        Sweep optimization strategy ("bayes", "grid", or "random"). Default: "bayes".
    metric_name : str, optional
        Target metric name to optimize. Default: "val_string_fret_f1".
    goal : str, optional
        Optimization goal ("minimize" or "maximize"). Default: "maximize".

    Returns
    -------
    dict[str, Any]
        Structured W&B sweep configuration dictionary.
    """
    return {
        "method": method,
        "metric": {
            "name": metric_name,
            "goal": goal,
        },
        "parameters": {
            "r": {
                "values": [8, 16, 32],
            },
            "lora_alpha": {
                "values": [16, 32, 64],
            },
            "learning_rate": {
                "values": [1e-4, 2e-4, 5e-4],
            },
            "lora_dropout": {
                "values": [0.01, 0.05, 0.1],
            },
        },
    }


def execute_single_run(
    r: int = 16,
    lora_alpha: int = 32,
    learning_rate: float = 2e-4,
    lora_dropout: float = 0.05,
    num_steps: int = 3,
    train_batch: dict[str, torch.Tensor] | None = None,
    val_batch: dict[str, torch.Tensor] | None = None,
    use_wandb: bool = False,
    device: str = "cpu",
    baseline_f1: float = 0.0062,
    baseline_playability: float = 0.0465,
    *,
    simulate: bool = False,
) -> dict[str, Any]:
    """Run an explicit CPU fixture; never fabricate validation scores."""
    require_simulation_opt_in(simulate=simulate, require_real_evidence=False)
    if use_wandb or train_batch is not None or val_batch is not None:
        raise ValueError("Simulation accepts no real batches or external logging")
    report = simulate_training(
        simulate=True,
        max_steps=num_steps,
        config=GemmaQLoRAConfig(learning_rate=learning_rate),
    )
    report["requested_hyperparameters"] = {
        "r": r,
        "lora_alpha": lora_alpha,
        "learning_rate": learning_rate,
        "lora_dropout": lora_dropout,
    }
    report["parameter_scope"] = "Only learning_rate affects this toy network"
    return report


def run_hyperparameter_sweep(
    sweep_config: dict[str, Any] | None = None,
    num_runs: int = 3,
    project: str = "feedback-gemma-qlora",
    device: str = "cpu",
    train_batch: dict[str, torch.Tensor] | None = None,
    val_batch: dict[str, torch.Tensor] | None = None,
    *,
    simulate: bool = False,
) -> list[dict[str, Any]]:
    """Return unranked CPU fixtures only after explicit simulation opt-in."""
    require_simulation_opt_in(simulate=simulate, require_real_evidence=False)
    if train_batch is not None or val_batch is not None:
        raise ValueError(
            "Simulation cannot consume real training or validation batches"
        )
    if (
        isinstance(num_runs, bool)
        or not isinstance(num_runs, int)
        or not 1 <= num_runs <= 20
    ):
        raise ValueError("Simulation requires 1 through 20 runs")
    cfg = sweep_config or create_sweep_config()
    params = cfg.get("parameters", {})
    grid = product(
        *(
            params.get(name, {}).get("values", default)
            for name, default in (
                ("r", [8, 16, 32]),
                ("lora_alpha", [16, 32, 64]),
                ("learning_rate", [1e-4, 2e-4, 5e-4]),
                ("lora_dropout", [0.01, 0.05, 0.1]),
            )
        )
    )
    return [
        execute_single_run(
            r=r,
            lora_alpha=alpha,
            learning_rate=lr,
            lora_dropout=dropout,
            num_steps=2,
            simulate=True,
        )
        for r, alpha, lr, dropout in islice(grid, num_runs)
    ]
