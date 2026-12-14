"""Score complete lead transcriptions on an artist-disjoint test split."""

from __future__ import annotations

import argparse
import json
from bisect import bisect_left, bisect_right
from dataclasses import replace
from hashlib import sha256 as hash_bytes
from pathlib import Path
from statistics import mean
from typing import Any
from zipfile import ZipFile

from src.models.chord_events import flatten_chord_notes
from src.training.corpus_schema import (
    CorpusAnnotations,
    CorpusManifest,
    CorpusNote,
    CorpusSongRecord,
    sha256,
)
from src.training.runner import write_json_atomic

METRICS = (
    "onset_f1_50ms",
    "pitch_f1_50ms",
    "string_fret_f1_50ms",
    "sustain_f1",
    "bend_f1",
)
_TOL = 0.050000001
_CHECKPOINTS = (
    "stage1_checkpoint",
    "audiofret_checkpoint",
    "muscriptor_checkpoint",
    "technique_head_checkpoint",
)
_CHECKPOINT_FLAGS = (
    "--stage1-ckpt",
    "--audiofret-ckpt",
    "--muscriptor-ckpt",
    "--technique-head",
)


def _bend_samples(
    note: CorpusNote, reference: CorpusNote | None = None
) -> tuple[float, ...]:
    import numpy as np

    points = sorted((p["t"], p["v"]) for p in note.bend_points)
    if not points:
        return ()
    times, values = zip(*points)
    target = reference or note
    grid = [
        target.start + fraction * target.duration
        for fraction in (0, 0.25, 0.5, 0.75, 1)
    ]
    return (*map(float, np.interp(grid, times, values)), max(values, key=abs))


def _counts(
    predictions: list[CorpusNote],
    references: list[CorpusNote],
    metric: str,
) -> tuple[int, int, int]:
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching

    reference_bends = (
        [_bend_samples(note) for note in references] if metric == "bend_f1" else []
    )
    prediction_bends = (
        [_bend_samples(note) for note in predictions] if metric == "bend_f1" else []
    )
    if metric == "bend_f1":
        predictions = [
            note for note, bend in zip(predictions, prediction_bends) if bend
        ]
        references = [note for note, bend in zip(references, reference_bends) if bend]
        reference_bends = [bend for bend in reference_bends if bend]
        prediction_bends = [bend for bend in prediction_bends if bend]
    if not predictions or not references:
        return 0, len(predictions), len(references)

    times = [note.start for note in references]
    indptr = [0]
    indices: list[int] = []
    for i, pred in enumerate(predictions):
        for j in range(
            bisect_left(times, pred.start - _TOL),
            bisect_right(times, pred.start + _TOL),
        ):
            ref = references[j]
            if metric != "onset_f1_50ms" and pred.pitch != ref.pitch:
                continue
            if metric not in METRICS[:2] and (pred.string, pred.fret) != (
                ref.string,
                ref.fret,
            ):
                continue
            if metric == "sustain_f1" and abs(
                pred.start + pred.duration - ref.start - ref.duration
            ) > max(_TOL, 0.2 * ref.duration):
                continue
            if metric == "bend_f1" and (
                abs(pred.start + pred.duration - ref.start - ref.duration) > _TOL
                or any(
                    abs(a - b) > 0.5
                    for a, b in zip(_bend_samples(pred, ref), reference_bends[j])
                )
            ):
                continue
            indices.append(j)
        indptr.append(len(indices))
    edges = csr_matrix(
        ([1] * len(indices), indices, indptr),
        shape=(len(predictions), len(references)),
    )
    tp = int((maximum_bipartite_matching(edges, perm_type="column") >= 0).sum())
    return tp, len(predictions), len(references)


def _f1(tp: int, predicted: int, reference: int) -> float:
    return 2.0 * tp / (predicted + reference) if predicted + reference else 1.0


def _onset_timing_errors_ms(
    predictions: list[CorpusNote],
    references: list[CorpusNote],
) -> list[float]:
    """Absolute onset errors in milliseconds for one-to-one 50 ms matches.

    Mirrors the ``onset_f1_50ms`` matching (time-only maximum bipartite
    matching within ``_TOL``) so the tail metric describes exactly the events
    counted as true positives in the receipt.
    """
    from scipy.sparse import csr_matrix

    if not predictions or not references:
        return []
    predictions = sorted(predictions, key=lambda note: note.start)
    references = sorted(references, key=lambda note: note.start)
    times = [note.start for note in references]
    indptr = [0]
    indices: list[int] = []
    for pred in predictions:
        for j in range(
            bisect_left(times, pred.start - _TOL),
            bisect_right(times, pred.start + _TOL),
        ):
            indices.append(j)
        indptr.append(len(indices))
    from scipy.sparse.csgraph import min_weight_full_bipartite_matching
    from scipy.sparse import diags, hstack

    costs = [
        1.0 + abs(pred.start - references[indices[k]].start)
        for i, pred in enumerate(predictions)
        for k in range(indptr[i], indptr[i + 1])
    ]
    edges = csr_matrix(
        (costs, indices, indptr), shape=(len(predictions), len(references))
    )
    missing = diags([2.0 * len(predictions)] * len(predictions))
    rows, cols = min_weight_full_bipartite_matching(
        hstack([edges, missing], format="csr")
    )
    assignment = [int(j) if j < len(references) else -1 for j in cols]
    return [
        abs(predictions[i].start - references[j].start) * 1000.0
        for i, j in enumerate(assignment)
        if j >= 0
    ]


def _song_tail_and_timing(
    predicted: list[CorpusNote],
    reference: list[CorpusNote],
) -> dict[str, Any]:
    """Reference-free tail telemetry plus matched-onset timing p99 for one song."""
    import numpy as np

    from src.training.chart_eval_diagnostics import compute_chart_tail_diagnostics

    timing_errors = _onset_timing_errors_ms(predicted, reference)
    tail = compute_chart_tail_diagnostics(
        [note.start for note in predicted],
        strings=[note.string for note in predicted],
        frets=[note.fret for note in predicted],
    )
    return {
        "onset_timing_error_p99_ms": (
            float(np.percentile(timing_errors, 99.0)) if timing_errors else None
        ),
        "local_nps_p95": tail["local_nps_p95"],
    }


def score_complete_sequence(
    predicted: list[CorpusNote],
    reference: list[CorpusNote],
) -> dict[str, dict[str, int | float]]:
    """Score all events using one-to-one assignments and track evidence counts."""
    pred = sorted(predicted, key=lambda note: note.start)
    ref = sorted(reference, key=lambda note: note.start)
    result: dict[str, dict[str, int | float]] = {}
    for name in METRICS:
        tp, n_pred, n_ref = _counts(pred, ref, name)
        result[name] = {
            "f1": _f1(tp, n_pred, n_ref),
            "tp": tp,
            "predicted": n_pred,
            "reference": n_ref,
        }
    return result


def _read_prediction(path: Path, open_midi: list[int]) -> list[CorpusNote]:
    from src.ml.tab_note_utils import sanitize_note_bend_points

    if path.suffix.casefold() == ".feedpak":
        from src.packaging.validation import MAX_DOCUMENT_BYTES

        with ZipFile(path) as archive:
            member = archive.getinfo("arrangements/lead.json")
            if member.file_size > MAX_DOCUMENT_BYTES:
                raise ValueError("Lead arrangement exceeds the document byte limit")
            value = json.loads(archive.read(member))
    else:
        value = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(value, list):
        return [CorpusNote.model_validate(note) for note in value]
    notes = []
    for note in flatten_chord_notes(value):
        time = float(note.get("time", note.get("t", 0)))
        duration = float(note.get("sus", note.get("d", 0)))
        string = int(note["string"] if "string" in note else note["s"])
        fret = int(note["fret"] if "fret" in note else note["f"])
        notes.append(
            CorpusNote(
                start=time,
                duration=duration,
                pitch=int(note.get("expectedMidi", open_midi[string] + fret)),
                string=string,
                fret=fret,
                techniques=note.get("techniques", []),
                bend_points=sanitize_note_bend_points(
                    note, onset=time, sustain=duration
                )
                or [],
            )
        )
    return notes


def _chart(
    row: CorpusSongRecord,
    ref: CorpusAnnotations,
    out: Path,
    checkpoints: dict[str, Path],
    preset: str,
    preset_config: Path | None,
) -> tuple[Path, dict[str, Any]]:
    from src.pipeline.preset_loader import load_preset
    from src.pipeline.registry import use_pipeline
    from src.pipeline.song_workflow import chart_song

    base = load_preset(preset, preset_config).pipeline_config()
    pitch_backend = base.pitch_transcriber or "tart"
    if "stage1_checkpoint" in checkpoints and pitch_backend not in {
        "tart",
        "kong_stage1",
    }:
        raise ValueError(f"Stage-1 override is unavailable for {pitch_backend}")
    if "audiofret_checkpoint" in checkpoints and pitch_backend not in {
        "tart",
        "muscriptor_lora",
    }:
        raise ValueError(f"AudioFret override is unavailable for {pitch_backend}")
    if "technique_head_checkpoint" in checkpoints and (
        base.technique_classifier != "neural_mlp"
        or base.fret_decoder not in {"audiofret_viterbi", "viterbi_only"}
    ):
        raise ValueError("Technique override requires neural_mlp and a Viterbi decoder")
    cfg = replace(
        base,
        exporters=("feedpak",),
        corroborator="muscriptor"
        if "muscriptor_checkpoint" in checkpoints
        else base.corroborator,
        fixed_tuning=tuple(p - ref.capo for p in ref.effective_open_midi),
        capo=ref.capo,
        stage1_checkpoint=checkpoints.get("stage1_checkpoint"),
        audiofret_checkpoint=checkpoints.get("audiofret_checkpoint"),
        muscriptor_checkpoint=checkpoints.get("muscriptor_checkpoint"),
        technique_head_checkpoint=checkpoints.get("technique_head_checkpoint"),
    )
    work_dir = out / "charts" / row.song_id
    with use_pipeline(cfg):
        report = chart_song(
            row.guitar_22k,
            work_dir=work_dir,
            output_dir=work_dir / "exports",
            title=row.title,
            artist=row.artist,
            use_demucs=base.separator not in {None, "none"},
            lead_rhythm_sep="off",
            qa_mode="none",
            looper_mode="off",
            include_notation=False,
        )
    if not report.get("feedpak"):
        raise ValueError(f"Pipeline produced no complete lead chart for {row.song_id}")
    return Path(report["feedpak"]), report


def paired_receipt(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
    evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Pair only identical audio and reference bytes and attach supplied human evidence."""
    evidence = evidence or {}
    if (
        candidate["metric_version"] != baseline["metric_version"]
        or candidate["run_id"] == baseline["run_id"]
    ):
        raise ValueError("Paired runs must be distinct and use the same metric version")
    base_rows = {row["song_id"]: row for row in baseline["songs"]}
    if (
        len(candidate["songs"]) != len(base_rows)
        or len(base_rows) != len(baseline["songs"])
        or set(base_rows) != {row["song_id"] for row in candidate["songs"]}
    ):
        raise ValueError("Candidate and baseline must have identical test song IDs")
    cases: list[dict[str, Any]] = []
    for row in candidate["songs"]:
        old = base_rows[row["song_id"]]
        keys = ("archive_sha256", "audio_sha256", "annotation_sha256", "artist_key")
        if any(row[key] != old[key] for key in keys):
            raise ValueError(
                f"Different audio, annotations, or artist for {row['song_id']}"
            )
        digest = row["archive_sha256"]
        cases.append(
            {
                "archive_sha256": digest,
                "song_id": row["song_id"],
                "baseline": old["scores"],
                "candidate": row["scores"],
                "playability": evidence.get("playability", {}).get(digest, "pending"),
            }
        )
    metric_deltas = {
        name: {
            "baseline": mean(row["baseline"][name] for row in cases),
            "candidate": mean(row["candidate"][name] for row in cases),
        }
        for name in METRICS
    }
    for comparison in metric_deltas.values():
        comparison["delta"] = comparison["candidate"] - comparison["baseline"]
        comparison["status"] = "regression" if comparison["delta"] < -1e-9 else "pass"
    return {
        "runs": {"baseline": baseline, "candidate": candidate},
        "baseline_id": baseline["run_id"],
        "candidate_id": candidate["run_id"],
        "independence_receipt": evidence.get("independence_receipt"),
        "listening_receipt": evidence.get("listening_receipt"),
        "listening_receipt_sha256": evidence.get("listening_receipt_sha256"),
        "independence_receipt_sha256": evidence.get("independence_receipt_sha256"),
        "cases": cases,
        "metrics": metric_deltas,
    }


def main(argv: list[str] | None = None) -> None:
    """Evaluate the test partition and write an auditable receipt."""
    parser = argparse.ArgumentParser(
        prog="feedback-chart-generation eval-checkpoint", description=__doc__
    )
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--preset", default="default")
    parser.add_argument("--preset-config", type=Path)
    parser.add_argument(
        "--predictions",
        type=Path,
        help="Directory containing complete per-song predictions",
    )
    parser.add_argument("--compare-baseline", type=Path)
    parser.add_argument("--paired-evidence", type=Path)
    for key, flag in zip(_CHECKPOINTS, _CHECKPOINT_FLAGS):
        parser.add_argument(flag, "--" + key.replace("_", "-"), dest=key, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.paired_evidence is not None and args.compare_baseline is None:
            raise ValueError("--paired-evidence requires --compare-baseline")
        if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
            raise ValueError(f"Evaluation output must be empty: {args.out}")
        corpus = CorpusManifest.read(args.corpus)
        test_rows = [row for row in corpus.songs if row.split == args.split]
        if not test_rows:
            raise ValueError(f"Corpus has no artist-disjoint {args.split} recordings")
        if len({row.archive_sha256 or row.source_sha256 for row in test_rows}) != len(
            test_rows
        ):
            raise ValueError("Evaluation requires distinct test source recordings")
        paths = {
            key: item.resolve()
            for key in _CHECKPOINTS
            if (item := getattr(args, key)) is not None
        }
        if args.predictions is not None and paths:
            raise ValueError("Checkpoint overrides require a live run")
        if args.predictions is not None and (
            args.preset != "default" or args.preset_config
        ):
            raise ValueError("Pipeline presets require a live run")
        digests = {key: sha256(path) for key, path in paths.items()}
        if "technique_head_checkpoint" in paths:
            from src.ml.technique_detector import _resolve_technique_backend

            technique_path = paths["technique_head_checkpoint"]
            backend = _resolve_technique_backend(technique_path, True)[-1]
        songs: list[dict[str, Any]] = []
        for row in test_rows:
            row.verify_artifacts()
            ref = CorpusAnnotations.model_validate_json(row.annotations.read_bytes())
            if ref.song_id != row.song_id:
                raise ValueError(f"Annotation identity differs for {row.song_id}")
            provenance: dict[str, Any] = {}
            if args.predictions is None:
                prediction, report = _chart(
                    row, ref, args.out.resolve(), paths, args.preset, args.preset_config
                )
                provenance = {
                    "stage1_backend": report["stage1_backend"],
                    "tart_identity": report.get("tart_run", {}).get("identity"),
                    "corroborator_identity": report.get("corroborator", {}).get(
                        "cache_identity"
                    ),
                }
                if "technique_head_checkpoint" in paths:
                    if sha256(technique_path) != digests["technique_head_checkpoint"]:
                        raise ValueError(
                            "Technique checkpoint changed during evaluation"
                        )
                    provenance["technique_head"] = {
                        "path": str(technique_path.resolve()),
                        "backend": backend,
                        "sha256": digests["technique_head_checkpoint"],
                    }
                    if report.get("technique_head") != provenance["technique_head"]:
                        raise ValueError(f"Unverified technique head for {row.song_id}")
                tart_identity = provenance["tart_identity"] or {}
                corroborator_identity = provenance["corroborator_identity"] or {}
                used = {
                    "stage1_checkpoint": tart_identity.get("stage1_checkpoint"),
                    "audiofret_checkpoint": tart_identity.get("audiofret_checkpoint"),
                    "muscriptor_checkpoint": corroborator_identity.get("model"),
                }
                for key, artifact in used.items():
                    if key in digests and (
                        not isinstance(artifact, dict)
                        or artifact.get("sha256") != digests[key]
                    ):
                        raise ValueError(
                            f"Pipeline did not use the requested {key} for {row.song_id}"
                        )
            else:
                candidates = [
                    args.predictions / (row.song_id + ext)
                    for ext in (".feedpak", ".json")
                ]
                matches = [path for path in candidates if path.is_file()]
                if len(matches) != 1:
                    raise ValueError(f"Expected one prediction for {row.song_id}")
                prediction = matches[0]
            prediction_digest = sha256(prediction)
            predicted = _read_prediction(prediction, ref.effective_open_midi)
            counts = score_complete_sequence(predicted, ref.lead_notes)
            scores = {name: item["f1"] for name, item in counts.items()}
            scores.update(_song_tail_and_timing(predicted, ref.lead_notes))
            row.verify_artifacts()
            if sha256(prediction) != prediction_digest:
                raise ValueError(f"Prediction changed during evaluation: {prediction}")
            songs.append(
                {
                    "song_id": row.song_id,
                    "artist_key": row.artist_key,
                    "archive_sha256": row.archive_sha256 or row.source_sha256,
                    "audio_sha256": row.audio_sha256,
                    "annotation_sha256": row.annotation_sha256,
                    "prediction_sha256": prediction_digest,
                    "provenance": provenance,
                    "scores": scores,
                    "counts": counts,
                }
            )
        if any(sha256(path) != digests[key] for key, path in paths.items()):
            raise ValueError("A checkpoint changed during evaluation")
        sorted_songs = sorted(songs, key=lambda row: row["song_id"])
        identity = {
            "metric_version": 2,
            "checkpoints": digests,
            "songs": sorted_songs,
            "mode": "offline_predictions" if args.predictions else "live_checkpoints",
            "split": args.split,
            "preset": args.preset if args.predictions is None else None,
        }
        receipt = {
            **identity,
            "run_id": hash_bytes(
                json.dumps(identity, sort_keys=True).encode()
            ).hexdigest(),
            "macro": {
                name: mean(row["scores"][name] for row in songs) for name in METRICS
            },
            "micro": {
                name: _f1(
                    sum(int(row["counts"][name]["tp"]) for row in songs),
                    sum(int(row["counts"][name]["predicted"]) for row in songs),
                    sum(int(row["counts"][name]["reference"]) for row in songs),
                )
                for name in METRICS
            },
        }
        paired = None
        if args.compare_baseline is not None:
            baseline = json.loads(args.compare_baseline.read_text(encoding="utf-8"))
            evidence = (
                json.loads(args.paired_evidence.read_text(encoding="utf-8"))
                if args.paired_evidence is not None
                else None
            )
            paired = paired_receipt(receipt, baseline, evidence)
        write_json_atomic(args.out / "eval_receipt.json", receipt)
        if paired is not None:
            write_json_atomic(args.out / "paired_receipt.json", paired)
            print(json.dumps(paired["metrics"], indent=2))
        else:
            print(
                json.dumps(
                    {"macro": receipt["macro"], "micro": receipt["micro"]}, indent=2
                )
            )
    except (ValueError, OSError, KeyError, TypeError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))
