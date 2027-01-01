"""Command-line adapter for the shared specialist charting workflow."""

from __future__ import annotations

import argparse
import sys
from src.pipeline.chart_options import FRONTIER_PROVIDERS
from dataclasses import replace
import json
from pathlib import Path

from src.config import PROJECT_ROOT
from src.pipeline.chart_options import (
    DEFAULT_MUSCRIPTOR_SELECTION,
    MUSCRIPTOR_MODEL_CHOICES,
    SEPARATOR_CHOICES,
    VALID_CORROBORATORS,
    VALID_QA_MODES,
    add_pipeline_arguments,
)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for end-to-end Lead/Solo guitar charting."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    add_pipeline_arguments(parser)
    parser.add_argument("--title", type=str, default=None)
    parser.add_argument("--artist", type=str, default="Unknown Artist")
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--cover",
        type=Path,
        default=None,
        help="Cover image (.jpg/.png/.webp) for FeedPak packaging.",
    )
    parser.add_argument("--album", type=str, default=None)
    parser.add_argument("--year", type=int, default=None)
    parser.add_argument("--track", type=int, default=None)
    parser.add_argument("--disc", type=int, default=None)
    parser.add_argument("--genre", action="append", default=None)
    parser.add_argument(
        "--stem-mode", choices=("multitrack", "minimal"), default="multitrack"
    )
    parser.add_argument("--notation", action="store_true", default=True)
    parser.add_argument("--no-notation", dest="notation", action="store_false")
    parser.add_argument("--karaoke", choices=("off", "auto", "on"))
    parser.add_argument("--lrc-file", type=Path, default=None)
    parser.add_argument("--drums", choices=("off", "auto", "on"))
    parser.add_argument("--piano-arrangement", choices=("off", "auto", "on"))
    parser.add_argument("--looper", choices=("auto", "on", "off"), default="auto")
    parser.add_argument(
        "--compact-grips",
        action="store_true",
        help="Prefer tighter guitar grips when every pitch and technique can be preserved.",
    )
    parser.add_argument(
        "--natural-chords",
        action="store_true",
        help="Revoice chords to natural/common guitar shapes at exact pitch (sends impossible clusters to review unless --simplify-impossible-clusters is set).",
    )
    parser.add_argument(
        "--simplify-impossible-clusters",
        action="store_true",
        help="Allow pitch-changing reductions on physically impossible >=3-note clusters when --natural-chords is enabled.",
    )
    parser.add_argument(
        "--melody-mode",
        choices=("adaptive", "instrument", "vocal", "spotlight"),
        default="adaptive",
        help="Follow singing over repeating loops, keep instruments, prefer sung phrases, or follow the multi-instrument spotlight (guitar/piano/sax/vocals/bass/chords).",
    )
    parser.add_argument(
        "--force-tuning",
        type=str,
        default=None,
        help="Optional tuning lock (e.g. e_standard, drop_d) to disable auto-detuning and octave-fold notes into one guitar tuning.",
    )
    parser.add_argument("--demucs", action="store_true", default=True)
    parser.add_argument("--no-demucs", dest="demucs", action="store_false")
    parser.add_argument("--separator", choices=SEPARATOR_CHOICES)
    parser.add_argument(
        "--lead-rhythm-sep", choices=("auto", "on", "off"), default="auto"
    )
    parser.add_argument("--no-yourmt3", action="store_true")
    parser.add_argument(
        "--corroborator",
        choices=VALID_CORROBORATORS,
        default=None,
        help="Phase-A neural corroboration backend: auto (MuScriptor -> YourMT3+), muscriptor, yourmt3, or off.",
    )
    parser.add_argument(
        "--muscriptor-model",
        choices=MUSCRIPTOR_MODEL_CHOICES,
        default=DEFAULT_MUSCRIPTOR_SELECTION,
        help="auto prefers local role-aware LoRA; large/medium/small select zero-shot.",
    )
    parser.add_argument(
        "--stage1-backend",
        choices=("tart", "kong_stage1", "muscriptor_lora", "guitar_tab_crnn"),
    )
    parser.add_argument(
        "--stage1-ckpt", type=Path, help="Explicit Kong or TART Stage-1 checkpoint."
    )
    parser.add_argument(
        "--audiofret-ckpt",
        type=Path,
        default=None,
        help="Optional explicit AudioFret checkpoint override.",
    )
    parser.add_argument(
        "--stage1-prob-fusion",
        action="store_true",
        help="Experimental: fuse MuScriptor MIDI into Stage-1 probabilities before AudioFret.",
    )
    parser.add_argument(
        "--frontier-provider",
        choices=("session", *FRONTIER_PROVIDERS),
        default="session",
        help="Session keeps Frontier review pending. Explicit API selection sends numeric chart evidence.",
    )
    parser.add_argument(
        "--qa-mode",
        choices=VALID_QA_MODES,
        default=None,
        help="Stage 8-9 QA backend: none (ML+DSP only), local, frontier, or both.",
    )
    parser.add_argument("--vision-review", action="store_true")
    parser.add_argument("--deep-local-polish", action="store_true")
    parser.add_argument("--adjudicate-techniques", action="store_true")
    parser.add_argument("--vlm-url", type=str, default="http://127.0.0.1:8080/v1")
    parser.add_argument("--jury-url", type=str, default=None)
    parser.add_argument("--sync-feedback", action="store_true")
    parser.add_argument(
        "--unify-motifs",
        action="store_true",
        default=False,
        help="Deterministically unify repeated melodic motif fret boxes and smooth hand-physics bottlenecks.",
    )
    parser.add_argument("--force-gpu-lock", action="store_true")
    args = parser.parse_args(argv)
    if args.frontier_provider != "session" and args.qa_mode not in ("frontier", "both"):
        parser.error("API review requires explicit --qa-mode frontier or both")

    from src.pipeline.preset_loader import load_preset
    from src.pipeline.registry import use_pipeline

    try:
        preset = load_preset(
            args.preset or "default",
            args.pipeline_config,
            separator=args.separator,
            stage1_backend=args.stage1_backend,
            corroborator=args.corroborator,
            exporters=args.exporters,
            drums_mode=args.drums,
            piano_mode=args.piano_arrangement,
            karaoke_mode=args.karaoke,
            qa_mode=args.qa_mode,
        )
        pipeline = replace(preset.pipeline_config(), stage1_checkpoint=args.stage1_ckpt)
        if args.stage1_ckpt is not None:
            if pipeline.pitch_transcriber not in {None, "tart", "kong_stage1"}:
                raise ValueError("--stage1-ckpt requires a Kong or TART pitch detector")
            if not args.stage1_ckpt.is_file():
                raise ValueError(f"Stage-1 checkpoint is missing: {args.stage1_ckpt}")
        if args.sync_feedback and "feedpak" not in pipeline.exporters:
            raise ValueError("--sync-feedback requires the feedpak exporter")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    from src.pipeline.song_workflow import chart_song

    title = args.title or args.audio.stem
    work_dir = args.work_dir or (
        PROJECT_ROOT / "scratch" / f"chart-{args.audio.stem[:32]}"
    )
    effective_qa = (
        args.qa_mode
        if (
            args.qa_mode
            or args.vision_review
            or args.deep_local_polish
            or args.adjudicate_techniques
        )
        else preset.qa_mode
    )
    review_before_sync = args.sync_feedback and effective_qa in (
        "frontier",
        "both",
    )
    with use_pipeline(pipeline):
        result = chart_song(
            args.audio,
            work_dir=work_dir,
            title=title,
            artist=args.artist,
            output_dir=args.output_dir,
            cover_path=args.cover,
            album=args.album,
            year=args.year,
            track=args.track,
            disc=args.disc,
            genres=args.genre,
            stem_mode=args.stem_mode,
            include_notation=args.notation,
            karaoke_mode=preset.karaoke_mode,
            lrc_path=args.lrc_file,
            drums_mode=preset.drums_mode,
            piano_mode=preset.piano_mode,
            looper_mode=args.looper,
            melody_mode=args.melody_mode,
            force_tuning=args.force_tuning,
            compact_grips=args.compact_grips,
            natural_chords=args.natural_chords,
            simplify_impossible_clusters=args.simplify_impossible_clusters,
            use_demucs=args.demucs,
            separator=args.separator or "auto",
            lead_rhythm_sep=args.lead_rhythm_sep,
            use_yourmt3=not args.no_yourmt3,
            corroborator=args.corroborator,
            muscriptor_model=args.muscriptor_model,
            stage1_backend=args.stage1_backend or "tart",
            stage1_prob_fusion=args.stage1_prob_fusion,
            audiofret_ckpt=args.audiofret_ckpt,
            qa_mode=effective_qa,
            vision_review=args.vision_review,
            deep_local_polish=args.deep_local_polish,
            adjudicate_techniques=args.adjudicate_techniques,
            vlm_base_url=args.vlm_url,
            jury_base_url=args.jury_url,
            sync_feedback=args.sync_feedback and not review_before_sync,
            unify_motifs=args.unify_motifs,
            force_gpu_lock=args.force_gpu_lock,
        )
    if args.frontier_provider != "session":
        from src.agents.frontier_review import complete_frontier_review

        if not result.get("feedpak"):
            parser.error("API review requires a FeedPak export")
        complete_frontier_review(
            Path(result["feedpak"]), work_dir, provider=args.frontier_provider
        )
        result = json.loads((work_dir / "chart_report.json").read_bytes())
    if review_before_sync:
        from src.packaging.publication import deliver_reviewed_chart

        status = result.get("qa_completion") or {}
        if status.get("completed") is True and status.get("verdict") == "playtest":
            deliver_reviewed_chart(Path(result["feedpak"]), work_dir)
        else:
            result["sync_feedback_deferred"] = True
            result["sync_feedback_note"] = (
                "FeedBack sync deferred. Use review --sync-feedback after review clears the package for playtesting."
            )
            print(result["sync_feedback_note"], file=sys.stderr)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
