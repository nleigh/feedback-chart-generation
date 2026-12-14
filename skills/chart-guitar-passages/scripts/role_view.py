"""Compare time-aligned guitar stems on one spectral and waveform level scale."""

from __future__ import annotations

import argparse
from pathlib import Path

import librosa
import matplotlib
import numpy as np
import soundfile as sf

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def role_view(
    stems: dict[str, Path], origin: float, start: float, end: float, output: Path
) -> None:
    """Render three spectra with a common reference level and actual song times."""
    if not np.all(np.isfinite([origin, start, end])) or not 0 <= origin <= start < end:
        raise ValueError("Expected 0 <= origin <= start < end in song seconds")
    signatures = [(sf.info(p).samplerate, sf.info(p).frames) for p in stems.values()]
    if len(set(signatures)) != 1:
        raise ValueError("Align stems to the same sample rate, frame count and origin")
    rate, frames = signatures[0]
    first, last = round((start - origin) * rate), round((end - origin) * rate)
    if last > frames or last <= first:
        raise ValueError("The target extends beyond the supplied recording")
    spectra = []
    levels = []
    hop = 256
    for file in stems.values():
        audio, _ = sf.read(
            file, start=first, stop=last, always_2d=True, dtype="float32"
        )
        if not np.isfinite(audio).all():
            raise ValueError(f"Non-finite audio in {file}")
        levels.append(
            float(
                10 * np.log10(max(1e-12, np.mean(np.square(audio), dtype=np.float64)))
            )
        )
        audio = librosa.resample(audio.T, orig_sr=rate, target_sr=22050)
        spectrum = np.abs(
            librosa.cqt(
                audio, sr=22050, hop_length=hop, fmin=librosa.midi_to_hz(36), n_bins=60
            )
        )
        spectra.append(np.sqrt(np.mean(np.square(spectrum), axis=0)))
    reference = max(1e-8, float(np.max(spectra[0])))
    times = start + np.arange(spectra[0].shape[1]) * hop / 22050
    fig, axes = plt.subplots(
        len(stems), 1, figsize=(13, 7), sharex=True, sharey=True, layout="constrained"
    )
    for ax, name, spectrum, level in zip(axes, stems, spectra, levels):
        db = librosa.amplitude_to_db(spectrum, ref=reference, top_db=None)
        im = ax.pcolormesh(
            times,
            np.arange(36, 96),
            db,
            shading="nearest",
            cmap="magma",
            vmin=-48,
            vmax=0,
        )
        ax.set_title(f"{name}    {level:.1f} dBFS RMS", loc="left", fontsize=10)
        ax.set_ylabel("MIDI pitch")
    axes[-1].set_xlabel("Song time (seconds)")
    axes[-1].set_xlim(start, end)
    fig.colorbar(im, ax=axes, label="dB relative to guitar-stem peak")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=110)
    plt.close(fig)


def main() -> None:
    """Plot a guitar stem and two synchronized role estimates."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("guitar", "lead", "rhythm", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("origin", "start", "end"):
        parser.add_argument("--" + name, type=float, required=True)
    args = parser.parse_args()
    role_view(
        {
            "All guitar": args.guitar,
            "Estimated lead": args.lead,
            "Rhythm / residual": args.rhythm,
        },
        args.origin,
        args.start,
        args.end,
        args.output,
    )


if __name__ == "__main__":
    main()
