from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
import sys
from typing import Optional, Sequence

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

try:
    from src.models.checkpoints import (
        require_production_crnn_checkpoint as require_crnn_checkpoint,
        resolve_default_crnn_checkpoint,
    )
    from src.pipeline.crawler import find_audio_files
    from src.pipeline.orchestrator import (
        process_single_audio_file,
        run_pipeline,
    )
    from src.utils.logger import setup_logger
except ImportError:
    if str(_PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(_PROJECT_ROOT))
    from src.models.checkpoints import (
        require_production_crnn_checkpoint as require_crnn_checkpoint,
        resolve_default_crnn_checkpoint,
    )
    from src.pipeline.crawler import find_audio_files  # noqa: E402
    from src.pipeline.orchestrator import (  # noqa: E402
        process_single_audio_file,
        run_pipeline,
    )
    from src.utils.logger import setup_logger  # noqa: E402

logger = setup_logger("feedback.main")


def _get_default_crnn_checkpoint() -> str | None:
    """Resolve the default CRNN checkpoint path from env or manifest."""
    return resolve_default_crnn_checkpoint()


async def async_main(args: argparse.Namespace) -> None:
    """Asynchronous main entrypoint dispatching based on input source."""
    gemma_enabled = not args.no_gemma
    gemma_base_url = args.gemma_url
    gemma_model = args.gemma_model

    if args.audio:
        logger.info(f"Processing single audio file: {args.audio}")
        artifact = await process_single_audio_file(
            audio_path=args.audio,
            output_dir=args.output_dir,
            crnn_checkpoint_path=args.crnn_checkpoint_path,
            export_named_packages=args.named_output,
            gemma_enabled=gemma_enabled,
            gemma_base_url=gemma_base_url,
            gemma_model=gemma_model,
        )
        print(f"Generated FeedPak: {artifact}")
        return

    if args.input_dir:
        audio_files = find_audio_files(args.input_dir)
        print(f"Found {len(audio_files)} audio files in '{args.input_dir}'.")

        logger.info("Initializing run_pipeline batch processing...")
        await run_pipeline(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            checkpoint_log=args.checkpoint_log,
            batch_size=args.batch_size,
            crnn_checkpoint_path=args.crnn_checkpoint_path,
            crnn_allow_random_init_for_testing=False,
            gemma_enabled=gemma_enabled,
            gemma_base_url=gemma_base_url,
            gemma_model=gemma_model,
        )


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Synchronous CLI parser and entrypoint.

    Sets up the ArgumentParser for the pipeline and starts the asyncio event loop.
    """
    from src.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(argv)
    run(args, parser)


def run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Validate parsed arguments and run the selected application operation."""

    if args.export_diagnostics:
        from src.utils.diagnostics import export_diagnostics

        zip_path = export_diagnostics(args.output_dir, log_file="logs/feedback.log")
        logger.info(f"Diagnostics exported to {zip_path}")
        return

    if not any([args.input_dir, args.audio]):
        parser.error("Must provide one input source: --input_dir or --audio")

    try:
        args.crnn_checkpoint_path = require_crnn_checkpoint(args.crnn_checkpoint_path)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    logger.info(
        f"Starting FeedBack Chart Generation pipeline. Output directory: {args.output_dir}"
    )

    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
