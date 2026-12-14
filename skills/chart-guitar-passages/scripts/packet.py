"""Create an anonymous spectrum and attack table for one guitar passage."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import librosa
import matplotlib
import numpy as np
import soundfile as sf
from scipy.signal import find_peaks

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def packet(
    audio: Path,
    start: float,
    end: float,
    origin: float,
    output: Path,
    candidates: Path | None = None,
) -> None:
    """Read only the selected samples and publish their spectrum and peak table."""
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    if (
        not all(map(math.isfinite, (start, end, origin)))
        or not 0 <= origin <= start < end
    ):
        raise ValueError("Expected finite song times with 0 <= origin <= start < end")
    with sf.SoundFile(audio) as source:
        rate = source.samplerate
        first = round((start - origin) * rate)
        stop = round((end - origin) * rate)
        if stop > source.frames or stop <= first:
            raise ValueError(
                "Requested interval exceeds the supplied audio or is empty"
            )
        source.seek(first)
        samples = source.read(stop - first, dtype="float32", always_2d=True)
    if not np.isfinite(samples).all():
        raise ValueError("Audio contains nonfinite samples")
    rate_out, hop, lowest, bins = 22050, 128, 35, 60
    y_channels = librosa.resample(samples.T, orig_sr=rate, target_sr=rate_out)
    cqt_channels = np.abs(
        librosa.cqt(
            y_channels,
            sr=rate_out,
            hop_length=hop,
            fmin=librosa.midi_to_hz(lowest),
            n_bins=bins,
        )
    )
    magnitude = np.sqrt(np.mean(np.square(cqt_channels), axis=0))
    db = librosa.amplitude_to_db(
        magnitude, ref=max(float(magnitude.max()), 1e-4), top_db=48
    )
    times = origin + first / rate + np.arange(db.shape[1]) * hop / rate_out
    flux = np.sqrt(
        np.mean(
            np.square(
                [
                    librosa.onset.onset_strength(y=ch, sr=rate_out, hop_length=hop)
                    for ch in y_channels
                ]
            ),
            axis=0,
        )
    )
    frames = librosa.onset.onset_detect(
        onset_envelope=flux, sr=rate_out, hop_length=hop
    )
    attacks = []
    for frame in frames:
        if frame >= len(times) or not start <= times[frame] < end:
            continue
        sample = db[:, frame + 2 : frame + 13]
        if not sample.shape[1]:
            continue
        levels = np.median(sample, axis=1)
        peaks = find_peaks(np.r_[-100, levels, -100], distance=2)[0] - 1
        ranked = sorted(peaks, key=lambda idx: -levels[idx])[:8]
        lower = [idx for idx in peaks if lowest + idx < 60 and levels[idx] > -47]
        prior = db[:, max(0, frame - 18) : max(0, frame - 6)]
        before = np.median(prior, axis=1) if prior.shape[1] else None
        attacks.append(
            {
                "t": round(float(times[frame]), 4),
                "peaks_midi_db": [
                    [int(lowest + idx), round(float(levels[idx]), 1)] for idx in ranked
                ],
                "lower_peaks_midi_db_rise": [
                    [
                        int(lowest + idx),
                        round(float(levels[idx]), 1),
                        round(float(levels[idx] - before[idx]), 1)
                        if before is not None
                        else None,
                    ]
                    for idx in sorted(lower, key=lambda idx: -levels[idx])[:4]
                ],
            }
        )
    power_peak = float(np.sqrt(np.mean(np.square(samples), axis=1)).max())
    table = {
        "start": start,
        "end": end,
        "seconds": "absolute song time",
        "peak_dbfs": round(float(20 * np.log10(max(power_peak, 1e-12))), 2),
        "attacks": attacks,
    }
    if candidates is not None:
        from combined import add_candidates, draw

        add_candidates(table, candidates, audio, origin)
        fig = draw(table, times, db, flux, lowest)
    else:
        fig = spectrum_figure(start, end, times, db, lowest, bins, hop / (2 * rate_out))
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as temp:
            result = Path(temp) / "packet"
            result.mkdir()
            fig.savefig(result / "spectrum.png", dpi=115)
            (result / "evidence.json").write_text(
                json.dumps(table, indent=1), encoding="utf-8"
            )
            result.rename(output)
    finally:
        plt.close(fig)


def spectrum_figure(
    start: float,
    end: float,
    times: np.ndarray,
    db: np.ndarray,
    lowest: int,
    bins: int,
    half_hop: float,
) -> plt.Figure:
    """Draw the original spectrum-only packet."""
    panels = max(1, math.ceil((end - start) / 8))
    fig, axes = plt.subplots(panels, 1, figsize=(13.5, 3.8 * panels), squeeze=False)
    for index, ax in enumerate(axes[:, 0]):
        left = start + index * 8
        right = min(end, left + 8)
        ax.imshow(
            db,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            vmin=-48,
            vmax=0,
            extent=(
                times[0] - half_hop,
                times[-1] + half_hop,
                lowest - 0.5,
                lowest + bins - 0.5,
            ),
        )
        ax.set(
            xlim=(left, right),
            xlabel="Song time (s)",
            ylabel="Sounding MIDI pitch",
            xticks=np.arange(
                math.ceil(left * 4) / 4,
                right + 1e-8,
                0.25 if right - left <= 5 else 0.5,
            ),
            yticks=np.arange(36, 95, 3),
        )
        ax.tick_params(axis="x", labelrotation=45)
        ax.grid(alpha=0.15)
    fig.tight_layout()
    return fig


def main() -> None:
    """Build a local passage packet from command-line inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument("--end", type=float, required=True)
    parser.add_argument("--origin", type=float, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidates", type=Path)
    args = parser.parse_args()
    packet(args.audio, args.start, args.end, args.origin, args.output, args.candidates)


if __name__ == "__main__":
    main()
