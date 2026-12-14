"""Render timing, pitch proposals and low fundamentals on one shared time axis."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import numpy as np

from candidates import fingerprint


def add_candidates(
    table: dict[str, Any], file: Path, audio: Path, origin: float
) -> None:
    """Attach only in-window candidates and identify local spectral agreement."""
    source = json.loads(file.read_text(encoding="utf-8"))
    if source["origin"] != origin or source["audio_sha256"] != fingerprint(audio):
        raise ValueError("Candidate audio or song-time origin differs from packet")
    start, end = table["start"], table["end"]
    table["beats"] = [t for t in source["beats"] if start <= t < end]
    table["estimated_bpm"] = source["estimated_bpm"]
    rows = []
    for t, stop, midi, strength in source["notes"]:
        if not (start <= t < end and 40 <= midi <= 88):
            continue
        nearby = [
            a
            for a in table["attacks"]
            if abs(t - a["t"]) <= 0.050000000001
            and any(p == midi for p, _ in a["peaks_midi_db"])
        ]
        rows.append(
            dict(
                t=t,
                end=min(stop, end),
                midi=midi,
                strength=round(strength, 3),
                supporting_attack=min(
                    (a["t"] for a in nearby), key=lambda x: abs(x - t), default=None
                ),
            )
        )
    table["detector_notes"] = rows


def draw(
    table: dict[str, Any],
    times: np.ndarray,
    db: np.ndarray,
    flux: np.ndarray,
    lowest: int,
) -> Figure:
    """Draw each eight seconds or less with an expanded view of the low register."""
    start, end = table["start"], table["end"]
    panels = math.ceil((end - start) / 8)
    fig = plt.figure(figsize=(14, 6.3 * panels), layout="constrained")
    outer = fig.add_gridspec(panels, 1)
    green, orange, beat = "#00765c", "#b84218", "#315da6"
    fig.suptitle(
        "Guitar transcription  |  audio-derived candidates", weight="bold", fontsize=15
    )
    half = (times[1] - times[0]) / 2 if len(times) > 1 else 0.003
    for i in range(panels):
        left, right = start + 8 * i, min(end, start + 8 * (i + 1))
        grid = outer[i].subgridspec(3, 1, height_ratios=[0.85, 3.15, 1.65])
        atk, pitch, low = (fig.add_subplot(grid[j]) for j in range(3))
        region = (times >= left - half) & (times < right + half)
        ts = times[region]
        if len(ts) == 0:
            raise ValueError("Subwindow has no spectral frames")
        atk.plot(times[: len(flux)], flux[: len(times)], color="#213645", lw=1)
        for a in table["attacks"]:
            if left <= a["t"] < right:
                atk.axvline(a["t"], color="#c37a1d", lw=0.7, alpha=0.7)
        for target, data, y0, ymax in [
            (pitch, db, lowest, lowest + len(db) - 1),
            (low, db[: 60 - lowest], lowest, 59),
        ]:
            view = data[:, region]
            top = 0 if target is pitch else max(-36, float(view.max()))
            target.imshow(
                view,
                origin="lower",
                aspect="auto",
                cmap="Greys",
                interpolation="nearest",
                vmin=top - 42,
                vmax=top,
                extent=(ts[0] - half, ts[-1] + half, y0 - 0.5, ymax + 0.5),
            )
        for n in table["detector_notes"]:
            if not left <= n["t"] < right:
                continue
            supported = n["supporting_attack"] is not None
            color = green if supported else orange
            for target in [pitch, low] if n["midi"] < 60 else [pitch]:
                target.hlines(
                    n["midi"],
                    n["t"],
                    min(right, n["end"]),
                    colors=color,
                    lw=1.15,
                    alpha=0.75,
                )
                target.plot(
                    n["t"],
                    n["midi"],
                    marker="o" if supported else "x",
                    color=color,
                    markersize=5,
                    mec="white" if supported else color,
                    mew=0.8,
                )
        for a in table["attacks"]:
            if left <= a["t"] < right:
                for p, level, rise in a["lower_peaks_midi_db_rise"]:
                    if rise is not None and rise >= 3:
                        low.plot(
                            a["t"], p, marker="|", ms=8, color="#814fa4", alpha=0.8
                        )
        for ax in (atk, pitch, low):
            for t in table["beats"]:
                if left <= t < right:
                    ax.axvline(t, ls="--", lw=0.75, alpha=0.58, color=beat)
            ax.set_xlim(left, right)
            ax.spines[["right", "top"]].set_visible(False)
            ax.set_xticks(
                np.arange(
                    math.ceil(left * 4) / 4,
                    right + 0.001,
                    0.25 if right - left <= 4 else 0.5,
                )
            )
        atk.set(ylabel="Attack", yticks=[])
        pitch.set(ylabel="MIDI pitch", ylim=(39.5, 88.5), yticks=np.arange(40, 89, 4))
        low.set(
            ylabel="Low MIDI pitch",
            ylim=(lowest - 0.5, 59.5),
            yticks=np.arange(36, 60, 2),
            xlabel="Song time (seconds)",
        )
        atk.tick_params(labelbottom=False)
        pitch.tick_params(labelbottom=False)
    fig.legend(
        handles=[
            Line2D([], [], color=green, marker="o", label="Detector + spectral peak"),
            Line2D([], [], color=orange, marker="x", label="Detector only"),
            Line2D([], [], color="#814fa4", marker="|", ls="", label="Rising low peak"),
            Line2D([], [], color=beat, ls="--", label="Estimated beat"),
        ],
        loc="outside lower center",
        ncols=4,
        frameon=False,
    )
    return fig
