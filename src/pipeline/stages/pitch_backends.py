"""Specialist transcription stage helpers."""

from __future__ import annotations

from src.worker_paths import worker_path

import json
import os
import subprocess
import sys
from pathlib import Path

from src.ml.lead_tab_refiner import (
    attach_audiofret_priors,
)
from src.ml.muscriptor_transcriber import (
    transcribe_guitar_corroboration,
)
from src.ml.phase_a_pipeline import load_tart_jams_notes as _load_tart_jams
from src.pipeline.contracts import (
    NoteEvent,
    PipelineConfig,
    StemBundle,
    TranscriptionDraft,
)


class TartTranscriber:
    """Run the verified TART runtime with a Kong or MuScriptor pitch draft."""

    def __init__(self, name: str = "tart") -> None:
        self.name = name

    def transcribe(
        self, stems: StemBundle, work_dir: Path, config: PipelineConfig
    ) -> TranscriptionDraft:
        """Run TART and retain the verified receipt and AudioFret evidence."""
        stage1_backend = self.name
        corr_midi_path = config.input_midi
        if stage1_backend == "muscriptor_lora" and corr_midi_path is None:
            raise ValueError("MuScriptor pitch detection requires its LoRA MIDI draft")
        target_wav = stems.guitar
        bpm, open_midi, capo_val = config.bpm, config.open_midi, config.capo
        audiofret_ckpt = config.audiofret_checkpoint
        tart_variant = (
            f"{stage1_backend}_{corr_midi_path.stem}"
            if corr_midi_path is not None
            else "tart"
        )
        tart_cmd = [
            sys.executable,
            str(worker_path("scripts/tart_transcribe.py")),
            str(target_wav),
            str(work_dir / f"tart_run_{tart_variant}"),
            "--tempo",
            str(max(40, min(220, int(round(bpm))))),
            "--open-midi",
            ",".join(str(x) for x in open_midi),
            "--capo",
            str(capo_val),
            "--audiofret-detector",
            "muscriptor" if stage1_backend == "muscriptor_lora" else "kong",
            "--skip-techniques",
            "--verified-cache",
        ]
        if audiofret_ckpt is not None:
            tart_cmd.extend(["--audiofret-ckpt", str(Path(audiofret_ckpt).resolve())])
        if config.stage1_checkpoint is not None:
            tart_cmd.extend(["--stage1-ckpt", str(config.stage1_checkpoint.resolve())])
        if corr_midi_path is not None:
            midi_flag = (
                "--input-midi"
                if stage1_backend == "muscriptor_lora"
                else "--corroboration-midi"
            )
            tart_cmd.extend([midi_flag, str(corr_midi_path)])
        if config.max_notes_per_chunk is not None:
            tart_cmd.extend(["--max-notes-per-chunk", str(config.max_notes_per_chunk)])
        result = subprocess.run(
            tart_cmd,
            check=True,
            stdout=subprocess.PIPE,
            encoding="utf-8",
            env=dict(os.environ, PYTHONIOENCODING="utf-8"),
        )
        output_lines = result.stdout.splitlines()
        tart_receipt: dict | None = None
        receipt_idx = -1
        for line_idx in range(len(output_lines) - 1, -1, -1):
            cand_line = output_lines[line_idx].strip()
            if cand_line.startswith("{") and cand_line.endswith("}"):
                try:
                    parsed_line = json.loads(cand_line)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed_line, dict) and "output" in parsed_line:
                    tart_receipt = parsed_line
                    receipt_idx = line_idx
                    break
        if tart_receipt is None:
            tart_receipt = json.loads(output_lines[-1])
            receipt_idx = len(output_lines) - 1
        for line_idx, line in enumerate(output_lines):
            if line_idx != receipt_idx:
                print(line)
        tart_dir = Path(tart_receipt["output"])
        raw_notes = _load_tart_jams(tart_dir / "tart.jams")
        priors_path = tart_dir / "tart.audiofret_priors.json"
        if priors_path.is_file():
            raw_notes = attach_audiofret_priors(
                raw_notes, json.loads(priors_path.read_text(encoding="utf-8"))
            )

        return TranscriptionDraft(metadata=tart_receipt, source_notes=raw_notes)


class CrnnTranscriber:
    """Use a qualified legacy CRNN artifact through its unchanged contract."""

    name = "guitar_tab_crnn"

    def transcribe(
        self, stems: StemBundle, work_dir: Path, config: PipelineConfig
    ) -> TranscriptionDraft:
        """Convert qualified CRNN logits to pitch events."""
        from src.ml.crnn_postprocessor import extract_notes_from_logits
        from src.ml.crnn_transcriber import transcribe_guitar_logits
        from src.models.checkpoints import require_crnn_checkpoint

        checkpoint = require_crnn_checkpoint(None)
        logits = transcribe_guitar_logits(str(stems.guitar), checkpoint_path=checkpoint)
        tuning = (40, 45, 50, 55, 59, 64)
        notes = tuple(
            NoteEvent(
                note["time"],
                note["sus"],
                tuning[note["string"]] + note["fret"],
                note["string"],
                note["fret"],
            )
            for note in extract_notes_from_logits(logits)
        )
        return TranscriptionDraft(notes)


class StageOneTranscriber:
    """Run native Kong without allocating the AudioFret model."""

    name = "kong_stage1"

    def transcribe(
        self, stems: StemBundle, work_dir: Path, config: PipelineConfig
    ) -> TranscriptionDraft:
        """Detect pitches from phase-safe audio for the Viterbi decoder."""
        from src.audio.multimodal_stem_fusion import prepare_phase_safe_mono_wav
        from src.config import resolve_models_dir
        from src.ml.tart_stage1 import STAGE1_SAMPLE_RATE, transcribe_stage1_native
        from src.models.crnn_contract import file_sha256

        checkpoint = config.stage1_checkpoint or (
            resolve_models_dir() / "tart-finetuned" / "stage1" / "best_stage1_wise.pth"
        )
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Kong Stage-1 checkpoint is missing: {checkpoint}")
        digest = file_sha256(checkpoint)
        run_dir = work_dir / self.name
        run_dir.mkdir(parents=True, exist_ok=True)
        mono, _ = prepare_phase_safe_mono_wav(stems.guitar, run_dir / "mono.wav")
        midi = run_dir / "stage1.mid"
        events = transcribe_stage1_native(
            mono,
            checkpoint,
            midi,
            corroboration_midi=config.input_midi,
            segment_samples=STAGE1_SAMPLE_RATE * config.stage1_window_seconds,
        )
        if file_sha256(checkpoint) != digest:
            raise RuntimeError("Kong Stage-1 checkpoint changed during inference")
        notes = tuple(
            NoteEvent(
                event["onset_time"],
                event["offset_time"] - event["onset_time"],
                event["midi_note"],
            )
            for event in events
        )
        return TranscriptionDraft(
            notes,
            metadata={
                "backend": self.name,
                "output": str(run_dir),
                "cache_hit": False,
                "identity": {
                    "finetuned_stage1": True,
                    "stage1_checkpoint": {"path": str(checkpoint), "sha256": digest},
                },
            },
            midi=midi,
        )


class GuitarCorroborator:
    """Adapt the existing digest-verified corroboration backends."""

    def __init__(self, name: str) -> None:
        self.name = name

    def corroborate(
        self, stems: StemBundle, draft: TranscriptionDraft, work_dir: Path
    ) -> TranscriptionDraft:
        """Provide secondary pitch evidence for the guitar stem."""
        checkpoint = draft.metadata.get("model_checkpoint")
        override = {"model_checkpoint": checkpoint} if checkpoint is not None else {}
        notes, metadata = transcribe_guitar_corroboration(
            stems.guitar,
            corroborator=self.name,
            muscriptor_model=draft.metadata.get("model", "auto"),
            separator_mode=draft.metadata.get("separator_mode", "off"),
            origin_sec=0.0,
            cache_dir=work_dir,
            **override,
        )
        return TranscriptionDraft(metadata=metadata, source_notes=notes)
