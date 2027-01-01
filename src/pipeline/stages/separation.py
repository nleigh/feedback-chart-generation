"""Specialist separation stage helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from src.audio.dual_guitar_pit_separator import (
    separate_dual_guitar_stem,
)
from src.audio.lead_rhythm_separator import (
    separate_lead_rhythm_guitar_stem,
)
from src.audio.multimodal_stem_fusion import (
    cancel_exact_hardware_loop,
    fuse_misrouted_guitar_stem_files,
    separate_guitar_stem_with_roformer_if_available,
)
from src.pipeline.contracts import AudioInput, StemBundle
from src.pipeline.stages.state import SongState


def _run_demucs_if_requested(
    audio_wav: Path, work_dir: Path
) -> tuple[Path, Path | None]:
    stems_root = work_dir / "demucs_stems"
    out_dir = stems_root / "htdemucs_6s" / audio_wav.stem
    from src.pipeline.stem_cache import demucs_files

    stems_map = demucs_files(audio_wav, out_dir)
    fused_path = work_dir / "guitar_fused.wav"
    chosen, audit = fuse_misrouted_guitar_stem_files(
        stems_map, str(fused_path), has_sung_lyrics=False
    )
    print(f"[Demucs Fusion Gate] {audit}")
    return Path(chosen), out_dir


class RoformerSeparator:
    """Separate guitar with BS-Roformer and fuse misrouted parts."""

    name = "bs_roformer"

    def separate(self, audio: AudioInput, work_dir: Path) -> StemBundle:
        """Return aligned RoFormer stems when the local checkpoint is available."""
        guitar, meta = separate_guitar_stem_with_roformer_if_available(
            audio.mix, work_dir / "roformer_stems"
        )
        if guitar is None or not guitar.is_file():
            return StemBundle(audio, audio.mix)
        paths = meta.get("stems_map")
        stems: dict[str, Path] = {}
        if isinstance(paths, dict) and "guitar" in paths:
            stems = {str(name): Path(path) for name, path in paths.items()}
            chosen, audit = fuse_misrouted_guitar_stem_files(
                paths, str(work_dir / "roformer_guitar_fused.wav"), has_sung_lyrics=True
            )
            guitar = Path(chosen)
            print(f"[Guitar Separation] BS-RoFormer: {audit}")
        else:
            print(f"[Guitar Separation] BS-RoFormer: {meta}")
        return StemBundle(audio, guitar, stems, self.name)


class StemFissionSeparator:
    """Combine RoFormer guitar fusion with Stem Fission companion tracks."""

    name = "stem_fission"

    def separate(self, audio: AudioInput, work_dir: Path) -> StemBundle:
        """Preserve guitar fusion before replacing the three shared stems."""
        from src.audio.stem_fission_runner import companions

        base = RoformerSeparator().separate(audio, work_dir)
        if (
            base.backend == "none"
            or not {"guitar", "piano", "other"} <= base.stems.keys()
        ):
            raise RuntimeError("Stem Fission charting requires six-stem BS-Roformer")
        stems = base.stems | companions(audio.mix, work_dir)
        return StemBundle(audio, base.guitar, stems, self.name)


class DemucsSeparator:
    """Run or reuse six aligned Demucs stems."""

    name = "htdemucs_6s"

    def separate(self, audio: AudioInput, work_dir: Path) -> StemBundle:
        """Return Demucs guitar and companion stem paths."""
        guitar, folder = _run_demucs_if_requested(audio.mix, work_dir)
        stems = (
            {
                name: folder / f"{name}.wav"
                for name in ("guitar", "vocals", "piano", "other", "bass", "drums")
                if (folder / f"{name}.wav").is_file()
            }
            if folder is not None
            else {}
        )
        return StemBundle(audio, guitar, stems, self.name)


class MixSeparator:
    """Use the provided mix as the transcription source."""

    name = "none"

    def separate(self, audio: AudioInput, work_dir: Path) -> StemBundle:
        """Return the original work mix."""
        return StemBundle(audio, audio.mix)


class DualGuitarPitSeparator:
    """Split a fused guitar stem into Lead/Rhythm with activity conditioning.

    Prototype behind the modular separator registry (T-R26-6,
    arXiv:2507.01172): isolates the fused guitar stem, then applies the
    note-activity-conditioned dual-guitar separator. Without a trained
    checkpoint it hard-bypasses and preserves the caller-supplied fused
    stem per the AGENTS.md invariant.
    """

    name = "dual_guitar_pit"

    def separate(self, audio: AudioInput, work_dir: Path) -> StemBundle:
        """Return PIT-split stems alongside companion stems, or the preserved fused stem."""
        guitar, meta = separate_guitar_stem_with_roformer_if_available(
            audio.mix, work_dir / "roformer_stems"
        )
        if guitar is None or not guitar.is_file():
            return StemBundle(audio, audio.mix)
        paths = meta.get("stems_map")
        stems: dict[str, Path] = {}
        if isinstance(paths, dict) and "guitar" in paths:
            stems = {str(name): Path(path) for name, path in paths.items()}
            chosen, audit = fuse_misrouted_guitar_stem_files(
                paths,
                str(work_dir / "roformer_guitar_fused.wav"),
                has_sung_lyrics=True,
            )
            guitar = Path(chosen)
            print(f"[Guitar Separation] BS-RoFormer: {audit}")
        lead_path, report = separate_dual_guitar_stem(
            guitar, work_dir / "dual_guitar_pit"
        )
        print(
            f"[Dual-Guitar PIT Separation] {report.mode_used} "
            f"(reason={report.bypass_reason or 'none'})"
        )
        if report.rhythm_wav is None:
            return StemBundle(audio, Path(report.lead_wav), stems, self.name)
        stems["guitar_lead"] = Path(report.lead_wav)
        stems["guitar_rhythm"] = Path(report.rhythm_wav)
        return StemBundle(
            audio,
            Path(report.lead_wav),
            stems,
            self.name,
        )


def separate_parts(state: SongState) -> None:
    """Resolve the stems, guitar roles and any hardware loop."""
    data_44k = state.data_44k
    lead_rhythm_sep = state.request.lead_rhythm_sep
    looper_mode = state.request.looper_mode
    mix_wav = state.mix_wav
    separator = state.config.separator or state.request.separator
    sr = state.sr
    use_demucs = state.request.use_demucs
    work_dir = state.request.work_dir
    progress = state.progress

    target_wav = mix_wav
    rhythm_wav = mix_wav
    backing_wav: Path | None = None
    loop_report: dict = {"loop_detected": False}
    lead_rhythm_report: dict = {"mode_used": "off"}
    separator_used = "none"
    sep_stems_map: dict[str, str] | None = None

    progress("separation")
    if use_demucs and separator != "none":
        backend = {"roformer": "bs_roformer", "demucs": "htdemucs_6s"}.get(
            separator, separator
        )
        selected = ("bs_roformer", "htdemucs_6s") if backend == "auto" else (backend,)
        bundle = StemBundle(state.audio, mix_wav)
        for name in selected:
            if not state.registry.contains("separator", name):
                if state.config.separator is not None:
                    raise ValueError(f"Unknown separator: {name}")
                name = "htdemucs_6s"
            bundle = state.registry.resolve("separator", name).separate(
                state.audio, work_dir
            )
            if bundle.backend != "none":
                break
        if bundle.backend == "none" and backend != "auto":
            raise RuntimeError(f"Requested separator unavailable: {backend}")
        target_wav, separator_used = bundle.guitar, bundle.backend
        sep_stems_map = {name: str(path) for name, path in bundle.stems.items()} or None
        drums = bundle.stems.get("drums")
        if drums is not None and drums.is_file():
            rhythm_wav = drums
        lead_sep_audio: np.ndarray | None = None
        rhythm_sep_audio: np.ndarray | None = None
        progress("role_separation")
        pit_rhythm = (
            bundle.stems.get("guitar_rhythm")
            if bundle.backend == "dual_guitar_pit"
            else None
        )
        if pit_rhythm is not None and pit_rhythm.is_file():
            lead_sep_audio, _ = sf.read(str(target_wav), dtype="float32")
            rhythm_sep_audio, _ = sf.read(str(pit_rhythm), dtype="float32")
            lead_rhythm_report = {
                "mode_used": "dual_guitar_pit",
                "lead_wav": str(target_wav),
                "rhythm_wav": str(pit_rhythm),
            }
        elif lead_rhythm_sep in ("auto", "on"):
            target_wav, lr_rep = separate_lead_rhythm_guitar_stem(
                target_wav,
                work_dir / "lead_rhythm_sep",
                stems_map=sep_stems_map,
                mode=lead_rhythm_sep,
            )
            lead_rhythm_report = lr_rep.to_dict()
            if lr_rep.rhythm_wav and Path(lr_rep.rhythm_wav).is_file():
                lead_sep_audio, _ = sf.read(str(target_wav), dtype="float32")
                rhythm_sep_audio, _ = sf.read(str(lr_rep.rhythm_wav), dtype="float32")
            print(
                f"[Lead-vs-Rhythm Separation] {lr_rep.mode_used} "
                f"(side={lr_rep.selected_lead_side}, copanned={lr_rep.copanned_fused_stems})"
            )
        target_audio, _ = sf.read(str(target_wav), dtype="float32", always_2d=True)
    else:
        lead_sep_audio = None
        rhythm_sep_audio = None
        target_audio = data_44k

    if looper_mode in ("auto", "on"):
        lead_cancelled, loop_rec, loop_report = cancel_exact_hardware_loop(
            target_audio, sample_rate=sr
        )
        if loop_report.get("loop_detected"):
            target_wav = work_dir / "lead_phase_cancelled.wav"
            backing_wav = work_dir / "loop_backing.wav"
            sf.write(str(target_wav), lead_cancelled, sr)
            sf.write(str(backing_wav), loop_rec, sr)
            target_audio = lead_cancelled
            print(f"[Hardware Loop Cancellation] {loop_report}")

    state.backing_wav = backing_wav
    state.lead_rhythm_report = lead_rhythm_report
    state.lead_sep_audio = lead_sep_audio
    state.loop_report = loop_report
    state.rhythm_sep_audio = rhythm_sep_audio
    state.rhythm_wav = rhythm_wav
    state.sep_stems_map = sep_stems_map
    state.separator_used = separator_used
    state.target_audio = target_audio
    state.target_wav = target_wav

    state.stems = StemBundle(
        state.audio,
        target_wav,
        {name: Path(path) for name, path in (sep_stems_map or {}).items()},
        separator_used,
    )
