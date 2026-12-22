"""Unified command-line interface for FeedBack Chart Generation.

Supports modern subcommands (`chart`, `chart-long`, `serve`, `doctor`, `validate`)
while remaining backward-compatible with top-level batch/orchestrator flags
(`--audio`, `--input_dir`, `--output_dir`) so minimal core
wheels and existing scripts continue working without importing optional ML stacks.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

SUBCOMMANDS: tuple[str, ...] = (
    "chart",
    "chart-long",
    "review",
    "serve",
    "studio",
    "doctor",
    "demo",
    "validate",
    "setup-models",
    "list-models",
    "prepare-corpus",
    "train",
    "eval-checkpoint",
)


def build_parser() -> argparse.ArgumentParser:
    """Build the shared application parser without importing optional runtimes."""
    epilog = (
        "Subcommands:\n"
        "  chart <audio> [...]       Run the specialist V10 single-song chart workflow\n"
        "  review <feedpak> [...]    Record a session review or request API review\n"
        "  chart-long <audio> [...]  Split and batch-chart >10-minute recordings\n"
        "  serve [--host] [--port]   Start the FastAPI Job & Chart Studio server\n"
        "  studio [--host] [--port]  Launch Chart Studio on a single cross-platform port\n"
        "  setup-models [--verify]   Inspect, verify, or fetch specialist model checkpoints\n"
        "  list-models [--json]     List pipeline backends and local readiness\n"
        "  prepare-corpus           Validate and partition open guitar audio and tabs\n"
        "  train <target>           Train a model or inspect a training plan\n"
        "  eval-checkpoint          Score complete held-out recordings\n"
        "  doctor                    Inspect Python, tool, and model readiness as JSON\n"
        "  demo                      Generate synthetic audio and an editable FeedPak\n"
        "  validate <file.feedpak>   Validate one or more .feedpak archives"
    )
    parser = argparse.ArgumentParser(
        description="FeedBack Chart Generation Pipeline & Studio CLI",
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    source_group = parser.add_mutually_exclusive_group()

    source_group.add_argument(
        "--input_dir",
        type=str,
        help="Root directory containing audio files for batch processing.",
    )

    source_group.add_argument(
        "--audio",
        type=str,
        help="Path to a single local audio file (.mp3, .wav, .flac, .ogg, .m4a).",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Root directory where .feedpak containers will be saved.",
    )

    parser.add_argument(
        "--named_output",
        action="store_true",
        help="Export human-readable Artist - Title named .feedpak and .sloppak files.",
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Number of files to process concurrently in batch mode.",
    )

    parser.add_argument(
        "--checkpoint_log",
        type=str,
        default="data/checkpoint.db",
        help="Path to the checkpoint SQLite database for tracking processed files.",
    )

    parser.add_argument(
        "--crnn_checkpoint_path",
        type=str,
        default=None,
        help="Path to the trained PyTorch CRNN model (.ckpt file).",
    )

    parser.add_argument(
        "--no-gemma",
        dest="no_gemma",
        action="store_true",
        help="Bypass multimodal Gemma QA tab refinement and use raw CRNN predictions.",
    )

    parser.add_argument(
        "--gemma-url",
        type=str,
        default=None,
        help="Base URL for Gemma/LLM OpenAI-compatible endpoint (default: auto-probe).",
    )

    parser.add_argument(
        "--gemma-model",
        type=str,
        default="google/gemma-4-12b-it",
        help="Gemma model name to specify in chat completion requests.",
    )

    parser.add_argument(
        "--export-diagnostics",
        action="store_true",
        help="Export system diagnostics and logs to a zip file, then exit.",
    )

    return parser


def _dispatch_subcommand(subcmd: str, rest: list[str]) -> None:
    """Execute one of the unified CLI subcommands."""
    if subcmd == "review":
        from src.agents.frontier_review import main as review

        review(rest)
        return
    if subcmd == "prepare-corpus":
        from src.training.open_corpus_builder import main as prepare_corpus

        prepare_corpus(rest)
        return
    if subcmd == "train":
        from src.training.training_cli import main as train

        train(rest)
        return
    if subcmd == "eval-checkpoint":
        from src.training.checkpoint_evaluator import main as evaluate

        evaluate(rest)
        return
    if subcmd == "doctor":
        from src.utils.doctor import main as doctor_main

        doctor_main(rest)
        return

    if subcmd == "demo":
        from src.utils.demo import main as demo_main

        demo_main(rest)
        return

    if subcmd == "validate":
        sub = argparse.ArgumentParser(
            prog="feedback-chart-generation validate",
            description="Validate one or more .feedpak archives.",
        )
        sub.add_argument(
            "archives", nargs="+", type=Path, help="FeedPak file paths to validate."
        )
        parsed = sub.parse_args(rest)
        from src.pipeline.health_check import verify_feedpak_archive

        failed = False
        for archive in parsed.archives:
            errors = verify_feedpak_archive(archive)
            if errors:
                failed = True
                for err in errors:
                    print(f"[INVALID] {archive}: {err}", file=sys.stderr)
            else:
                print(f"[VALID] {archive}")
        if failed:
            raise SystemExit(1)
        return

    if subcmd == "serve":
        try:
            from src.api.runner import main as serve_main
        except ModuleNotFoundError as exc:
            raise SystemExit(
                f"Runtime dependency '{exc.name}' is missing. "
                "Install `feedback-chart-generation[runtime]` or run `uv sync --extra dev`."
            ) from None
        serve_main(rest)
        return

    if subcmd == "studio":
        sub = argparse.ArgumentParser(
            prog="feedback-chart-generation studio",
            description="Launch the FastAPI backend and built Chart Studio UI on one port.",
        )
        sub.add_argument("--host", default="127.0.0.1")
        sub.add_argument("--port", type=int, default=8000)
        sub.add_argument(
            "--no-open",
            action="store_true",
            help="Do not automatically open the studio URL in the default web browser.",
        )
        parsed = sub.parse_args(rest)
        repo_root = Path(__file__).resolve().parents[1]
        gui_index = repo_root / "gui" / "dist" / "index.html"
        if not gui_index.is_file():
            print(
                "[Studio] Built frontend not found at gui/dist/index.html. "
                "Run `make gui-build` (or `npm --prefix gui run build`) to bundle the UI.",
                file=sys.stderr,
            )
        try:
            from src.api.runner import main as serve_main
        except ModuleNotFoundError as exc:
            raise SystemExit(
                f"Runtime dependency '{exc.name}' is missing. "
                "Install `feedback-chart-generation[runtime]` or run `uv sync --extra dev`."
            ) from None
        if not parsed.no_open:
            import threading
            import webbrowser

            url_host = f"[{parsed.host}]" if ":" in parsed.host else parsed.host
            url = f"http://{url_host}:{parsed.port}"
            timer = threading.Timer(1.2, webbrowser.open, args=(url,))
            timer.daemon = True
            timer.start()
        serve_main(["--host", str(parsed.host), "--port", str(parsed.port)])
        return

    if subcmd == "list-models":
        import json

        from src.pipeline.registry import default_registry

        sub = argparse.ArgumentParser(
            prog="feedback-chart-generation list-models",
            description="List pipeline backends and local checkpoint readiness.",
        )
        sub.add_argument(
            "--json", action="store_true", help="Emit the backend inventory as JSON."
        )
        args = sub.parse_args(rest)
        capabilities = default_registry().describe_capabilities()
        if args.json:
            print(json.dumps(capabilities, indent=2))
        else:
            print(f"{'Stage':22} {'Backend':25} {'Ready':9} Description")
            for stage, models in capabilities.items():
                for model in models:
                    ready = {True: "yes", False: "no", None: "unknown"}[
                        model["available"]
                    ]
                    print(
                        f"{stage:22} {model['id']:25} {ready:9} {model['description']}"
                    )
        return

    if subcmd == "setup-models":
        from src.utils.model_bootstrap import main as bootstrap_main

        bootstrap_main(rest)
        return

    if subcmd == "chart":
        from src.pipeline.chart_song_cli import main as chart_main

        chart_main(rest)
        return

    from src.pipeline.chart_long_audio_cli import main as long_main

    raise SystemExit(long_main(rest))


def main(argv: Sequence[str] | None = None) -> None:
    """Parse lightweight CLI arguments before loading the application runtime."""
    tokens = list(sys.argv[1:] if argv is None else argv)
    if tokens and tokens[0] in SUBCOMMANDS:
        _dispatch_subcommand(tokens[0], tokens[1:])
        return

    parser = build_parser()
    args = parser.parse_args(tokens)
    try:
        from src.main import run
    except ModuleNotFoundError as exc:
        if exc.name not in {
            "httpx",
            "openai",
            "torch",
            "torchaudio",
            "demucs",
            "librosa",
            "scipy",
            "prometheus_client",
            "pyphen",
            "basic_pitch",
            "whisperx",
            "h5py",
            "psutil",
            "Crypto",
        }:
            raise
        parser.error(
            f"Pipeline dependency '{exc.name}' is missing. "
            "Install the ML profile before processing songs: "
            "uv sync --locked --extra ml (repository), or "
            "install feedback-chart-generation[ml] in this environment. "
            "Native tools and an admitted model contract are also required."
        )

    run(args, parser)


if __name__ == "__main__":
    main()
