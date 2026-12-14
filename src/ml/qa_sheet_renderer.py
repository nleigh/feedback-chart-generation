"""Matplotlib two-lane spectrogram/tab review sheet and micro-crop renderers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

from src.formatting.chart_serializer import midi_to_note_name
from src.ml.lead_tab_refiner import (
    STANDARD_OPEN_MIDI,
    _cqt_and_flux_note_metrics,
    compute_stereo_cqt_and_flux,
    generate_fret_hand_anchors,
)

matplotlib.use("Agg")
from matplotlib import patches
from matplotlib import pyplot as plt

STRING_NAMES = ("E2", "A2", "D3", "G3", "B3", "e4")
STRING_COLORS = ("#ef4444", "#eab308", "#3b82f6", "#f97316", "#22c55e", "#a855f7")


def _string_labels(open_midi: list[int] | tuple[int, ...]) -> list[str]:
    """Return 6 tuning-aware string labels (e.g. D2 A2 D3 G3 B3 e4 for Drop D)."""
    labels = [midi_to_note_name(int(m)) for m in open_midi[:6]]
    if len(labels) == 6 and labels[5] == "E4":
        labels[5] = "e4"
    return labels if len(labels) == 6 else list(STRING_NAMES)


def render_two_lane_review_sheet(
    notes: list[dict[str, Any]],
    audio: np.ndarray,
    sample_rate: int,
    start_sec: float,
    end_sec: float,
    output_path: Path,
    *,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    beats: list[dict[str, Any]] | None = None,
    title: str = "Two-Lane Audio & Tab Visual Review Sheet",
    origin_sec: float = 0.0,
) -> list[dict[str, Any]]:
    """Render a synchronized CQT spectrogram + 6-string tab review sheet for one window.

    Returns the indexed window notes (with local ``idx`` 0..N-1) drawn on the sheet so
    a vision model or human reviewer can reference notes unambiguously.
    """
    db, flux, hop_sec = compute_stereo_cqt_and_flux(audio, sample_rate)
    times = origin_sec + np.arange(db.shape[1], dtype=np.float32) * hop_sec

    window_notes: list[dict[str, Any]] = []
    for raw_idx, n in enumerate(notes):
        t = float(n.get("t", n.get("time", 0.0)))
        if not (start_sec <= t < end_sec):
            continue
        d = float(n.get("d", n.get("sus", 0.1)))
        s = int(n.get("string", n.get("s", 0)))
        f = int(n.get("fret", n.get("f", 0)))
        midi = int(n.get("midi", n.get("expectedMidi", open_midi[s] + f)))
        ndb, spk, cr, fr = _cqt_and_flux_note_metrics(
            db, flux, hop_sec, t - origin_sec, d, midi
        )
        window_notes.append(
            {
                "idx": len(window_notes),
                "source_idx": raw_idx,
                "t": round(t, 4),
                "d": round(d, 4),
                "string": s,
                "fret": f,
                "midi": midi,
                "noteName": midi_to_note_name(midi),
                "cqt_db": round(ndb, 1),
                "cqt_sim_peak_db": round(spk, 1),
                "cqt_rise_db": round(cr, 1),
                "flux_ratio": round(fr, 2),
            }
        )

    anchors = generate_fret_hand_anchors(window_notes) if window_notes else []

    fig, (ax_spec, ax_tab) = plt.subplots(
        2,
        1,
        figsize=(16, 7.6),
        sharex=True,
        gridspec_kw={"height_ratios": [1.55, 1.0]},
        layout="constrained",
    )
    fig.patch.set_facecolor("#0d1117")
    for ax in (ax_spec, ax_tab):
        ax.set_facecolor("#090d12")
        ax.tick_params(colors="#c9d1d9")
        for spine in ax.spines.values():
            spine.set_color("#30363d")

    mask = (times >= start_sec) & (times <= end_sec)
    if np.any(mask):
        t_sub = times[mask]
        ax_spec.imshow(
            db[:, mask],
            origin="lower",
            aspect="auto",
            cmap="magma",
            vmin=-44,
            vmax=0,
            extent=(float(t_sub[0]), float(t_sub[-1]), 35.5, 95.5),
        )

    pitches = [int(n["midi"]) for n in window_notes]
    y_lo = max(36, min(pitches) - 6) if pitches else 40
    y_hi = min(92, max(pitches) + 7) if pitches else 84

    if beats:
        for b in beats:
            bt = float(b.get("time", -1.0))
            if start_sec <= bt <= end_sec:
                is_bar = int(b.get("measure", -1)) > 0
                color = "#58a6ff" if is_bar else "#ffffff"
                alpha = 0.38 if is_bar else 0.12
                ax_spec.axvline(bt, color=color, lw=1.0 if is_bar else 0.6, alpha=alpha)
                ax_tab.axvline(bt, color=color, lw=1.0 if is_bar else 0.6, alpha=alpha)
                if is_bar:
                    ax_spec.text(
                        bt + 0.04,
                        y_hi - 1.3,
                        f"M{b['measure']}",
                        color="#79c0ff",
                        fontsize=8,
                        fontweight="bold",
                        va="top",
                    )

    for s in range(6):
        ax_tab.axhline(s, color="#30363d", lw=1.0, zorder=1)
    ax_tab.set_yticks(range(6))
    ax_tab.set_yticklabels(_string_labels(open_midi), fontweight="bold", fontsize=10)
    for tick_label, col in zip(ax_tab.get_yticklabels(), STRING_COLORS):
        tick_label.set_color(col)

    for anc_i, anc in enumerate(anchors):
        t_a = float(anc["time"])
        t_b = float(anchors[anc_i + 1]["time"]) if anc_i + 1 < len(anchors) else end_sec
        ax_tab.axvspan(
            max(start_sec, t_a),
            min(end_sec, t_b),
            color="#1f6feb",
            alpha=0.07 if anc_i % 2 == 0 else 0.13,
            zorder=0,
        )
        ax_tab.text(
            max(start_sec, t_a) + 0.04,
            5.55,
            f"Box f{anc['fret']}-{anc['fret'] + anc['width'] - 1}",
            color="#79c0ff",
            fontsize=7.5,
            alpha=0.9,
        )

    for idx, n in enumerate(window_notes):
        nt = float(n["t"])
        nd = float(n["d"])
        nm = int(n["midi"])
        ns = int(n["string"])
        nf = int(n["fret"])
        prev_jump = False
        if idx > 0:
            prev = window_notes[idx - 1]
            if (
                nt - float(prev["t"]) <= 0.35
                and nf > 0
                and int(prev["fret"]) > 0
                and abs(nf - int(prev["fret"])) > 4
            ):
                prev_jump = True

        spec_col = "#ff5555" if float(n["cqt_db"]) < -31.0 else "#00ffcc"
        ax_spec.hlines(
            nm,
            nt,
            min(end_sec, nt + max(0.05, nd)),
            colors=spec_col,
            lw=2.2,
            alpha=0.95,
        )
        ax_spec.plot(nt, nm, "o", color="#ffee00", ms=4.5, zorder=5)
        ax_spec.text(
            nt,
            nm + 0.75,
            f"#{idx}:{nf}·{n['noteName']}",
            color="#ffffff",
            fontsize=6.5,
            fontweight="bold",
            ha="left",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.1", fc="#000000", alpha=0.62, ec="none"),
        )

        next_same_t = min(
            (
                float(m["t"])
                for j, m in enumerate(window_notes)
                if j > idx and int(m["string"]) == ns
            ),
            default=end_sec,
        )
        max_non_overlap = max(0.08, next_same_t - nt - 0.025)
        box_w = min(max_non_overlap, max(0.14, min(end_sec - nt, nd)))
        rect = patches.FancyBboxPatch(
            (nt, ns - 0.33),
            box_w,
            0.66,
            boxstyle="round,pad=0.03,rounding_size=0.06",
            facecolor=STRING_COLORS[ns],
            edgecolor="#ff4d4f" if prev_jump else "#ffffff",
            linewidth=2.0 if prev_jump else 0.7,
            alpha=0.90,
            zorder=4,
        )
        ax_tab.add_patch(rect)
        ax_tab.text(
            nt + 0.03,
            ns,
            f"#{idx}:{nf}·{n['noteName']}",
            color="#ffffff",
            fontsize=6.8,
            fontweight="bold",
            ha="left",
            va="center",
            zorder=5,
        )

    ax_spec.set_ylim(y_lo, y_hi)
    ax_spec.set_xlim(start_sec, end_sec)
    ax_spec.set_ylabel("MIDI Pitch", color="#e6edf3", fontweight="bold")
    ax_spec.set_title(
        f"{title} ({start_sec:.1f}s - {end_sec:.1f}s | {len(window_notes)} notes)",
        loc="left",
        color="#f0f6fc",
        fontsize=11,
        fontweight="bold",
    )
    ax_spec.grid(alpha=0.18, color="#ffffff")

    ax_tab.set_ylim(-0.6, 5.95)
    ax_tab.set_ylabel("Guitar String", color="#e6edf3", fontweight="bold")
    ax_tab.set_xlabel("Song Time (seconds)", color="#e6edf3", fontweight="bold")
    ax_tab.grid(axis="x", alpha=0.16, color="#ffffff")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=125, facecolor=fig.get_facecolor())
    plt.close(fig)
    return window_notes


def _voicing_ergonomics(cand_notes: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute compact fretboard ergonomic summary stats for a voicing window."""
    frets = [int(n.get("fret", n.get("f", 0))) for n in cand_notes]
    strings = [int(n.get("string", n.get("s", 0))) for n in cand_notes]
    times = [float(n.get("t", n.get("time", 0.0))) for n in cand_notes]
    nz = [f for f in frets if f > 0]
    span = (max(nz) - min(nz)) if nz else 0
    med = float(np.median(nz)) if nz else 0.0
    opens = sum(1 for f in frets if f == 0)
    str_changes = sum(
        1
        for i in range(1, len(strings))
        if strings[i] != strings[i - 1] and abs(times[i] - times[i - 1]) > 0.035
    )
    barre_pairs = sum(
        1
        for i in range(len(cand_notes))
        for j in range(i + 1, len(cand_notes))
        if abs(times[i] - times[j]) <= 0.035
        and frets[i] == frets[j]
        and frets[i] > 0
        and abs(strings[i] - strings[j]) == 1
    )
    return {
        "min_fret": min(nz) if nz else 0,
        "max_fret": max(nz) if nz else 0,
        "med_fret": round(med, 1),
        "span": span,
        "opens": opens,
        "str_changes": str_changes,
        "barre_pairs": barre_pairs,
    }


def render_ab_voicing_comparison_sheet(
    notes_a: list[dict[str, Any]],
    notes_b: list[dict[str, Any]],
    audio: np.ndarray,
    sample_rate: int,
    start_sec: float,
    end_sec: float,
    output_path: Path,
    *,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    title: str = "A vs B Fretboard Voicing Comparison",
    origin_sec: float = 0.0,
) -> None:
    """Render a 3-lane CQT + Voicing A + Voicing B image for pairwise judging."""
    db, _flux, hop_sec = compute_stereo_cqt_and_flux(audio, sample_rate)
    times = origin_sec + np.arange(db.shape[1], dtype=np.float32) * hop_sec

    fig, (ax_spec, ax_a, ax_b) = plt.subplots(
        3,
        1,
        figsize=(14, 8.8),
        sharex=True,
        gridspec_kw={"height_ratios": [1.15, 1.0, 1.0]},
        layout="constrained",
    )
    fig.patch.set_facecolor("#0d1117")
    for ax in (ax_spec, ax_a, ax_b):
        ax.set_facecolor("#090d12")
        ax.tick_params(colors="#c9d1d9")
        for spine in ax.spines.values():
            spine.set_color("#30363d")

    mask = (times >= start_sec) & (times <= end_sec)
    if np.any(mask):
        t_sub = times[mask]
        ax_spec.imshow(
            db[:, mask],
            origin="lower",
            aspect="auto",
            cmap="magma",
            vmin=-44,
            vmax=0,
            extent=(float(t_sub[0]), float(t_sub[-1]), 35.5, 95.5),
        )
    pitches = [
        int(
            n.get(
                "midi",
                open_midi[int(n.get("string", n.get("s", 0)))]
                + int(n.get("fret", n.get("f", 0))),
            )
        )
        for n in notes_a
    ]
    y_lo = max(36, min(pitches) - 5) if pitches else 40
    y_hi = min(92, max(pitches) + 6) if pitches else 82
    ax_spec.set_ylim(y_lo, y_hi)
    ax_spec.set_xlim(start_sec, end_sec)
    ax_spec.set_ylabel("MIDI", color="#e6edf3", fontweight="bold")
    ax_spec.set_title(
        f"{title} ({start_sec:.1f}s - {end_sec:.1f}s)",
        loc="left",
        color="#f0f6fc",
        fontsize=11,
        fontweight="bold",
    )

    for ax, label, cand_notes in (
        (ax_a, "VOICING A", notes_a),
        (ax_b, "VOICING B", notes_b),
    ):
        for s in range(6):
            ax.axhline(s, color="#30363d", lw=1.0, zorder=1)
        ax.set_yticks(range(6))
        ax.set_yticklabels(_string_labels(open_midi), fontweight="bold", fontsize=9)
        for tl, col in zip(ax.get_yticklabels(), STRING_COLORS):
            tl.set_color(col)
        erg = _voicing_ergonomics(cand_notes)
        ax.set_title(
            f"{label}  |  frets {erg['min_fret']}-{erg['max_fret']} "
            f"(span={erg['span']}, open={erg['opens']})",
            loc="left",
            color="#79c0ff" if "A" in label else "#f2cc60",
            fontsize=10,
            fontweight="bold",
        )
        for idx, n in enumerate(cand_notes):
            nt = float(n.get("t", n.get("time", 0.0)))
            nd = float(n.get("d", n.get("sus", 0.15)))
            ns = int(n.get("string", n.get("s", 0)))
            nf = int(n.get("fret", n.get("f", 0)))
            nm = int(n.get("midi", open_midi[ns] + nf))
            rect = patches.FancyBboxPatch(
                (nt, ns - 0.33),
                max(0.11, min(end_sec - nt, nd)),
                0.66,
                boxstyle="round,pad=0.03,rounding_size=0.06",
                facecolor=STRING_COLORS[ns],
                edgecolor="#ffffff",
                linewidth=0.8,
                alpha=0.90,
                zorder=4,
            )
            ax.add_patch(rect)
            ax.text(
                nt + 0.02,
                ns,
                f"{nf}·{midi_to_note_name(nm)}",
                color="#ffffff",
                fontsize=7.2,
                fontweight="bold",
                ha="left",
                va="center",
                zorder=5,
            )
        ax.set_ylim(-0.6, 5.7)
        ax.grid(axis="x", alpha=0.16, color="#ffffff")

    ax_b.set_xlabel("Song Time (seconds)", color="#e6edf3", fontweight="bold")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)


def render_suspect_micro_crop_sheet(
    window_notes: list[dict[str, Any]],
    suspect: dict[str, Any],
    audio: np.ndarray,
    sample_rate: int,
    output_path: Path,
    *,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    origin_sec: float = 0.0,
    half_window_sec: float = 0.85,
) -> tuple[float, float]:
    """Render a zoomed 1.7s CQT + tab micro-crop highlighting one flagged suspect."""
    t_center = float(suspect["t"])
    midi_target = int(suspect["midi"])
    d_target = float(suspect.get("d", 0.2))
    start_sec = max(origin_sec, t_center - half_window_sec)
    end_sec = t_center + half_window_sec

    db, _flux, hop_sec = compute_stereo_cqt_and_flux(audio, sample_rate)
    times = origin_sec + np.arange(db.shape[1], dtype=np.float32) * hop_sec
    mask = (times >= start_sec) & (times <= end_sec)

    fig, (ax_spec, ax_tab) = plt.subplots(
        2,
        1,
        figsize=(10.5, 6.2),
        sharex=True,
        gridspec_kw={"height_ratios": [1.7, 1.0]},
        layout="constrained",
    )
    fig.patch.set_facecolor("#0d1117")
    for ax in (ax_spec, ax_tab):
        ax.set_facecolor("#090d12")
        ax.tick_params(colors="#c9d1d9")
        for spine in ax.spines.values():
            spine.set_color("#30363d")

    if np.any(mask):
        t_sub = times[mask]
        ax_spec.imshow(
            db[:, mask],
            origin="lower",
            aspect="auto",
            cmap="magma",
            vmin=-44,
            vmax=0,
            extent=(float(t_sub[0]), float(t_sub[-1]), 35.5, 95.5),
        )

    for s in range(6):
        ax_tab.axhline(s, color="#30363d", lw=1.0, zorder=1)
    ax_tab.set_yticks(range(6))
    ax_tab.set_yticklabels(_string_labels(open_midi), fontweight="bold", fontsize=9)
    for tl, col in zip(ax_tab.get_yticklabels(), STRING_COLORS):
        tl.set_color(col)

    local_pitches = [midi_target]
    suspect_idx = suspect.get("idx")
    merge_idx = suspect.get("merge_idx")

    for n in window_notes:
        nt = float(n["t"])
        nd = float(n["d"])
        if nt + nd < start_sec or nt > end_sec:
            continue
        nm = int(n["midi"])
        ns = int(n["string"])
        nf = int(n["fret"])
        local_pitches.append(nm)
        is_focus = n["idx"] in (suspect_idx, merge_idx)
        col_spec = "#ffea00" if is_focus else "#00ffcc"
        ax_spec.hlines(
            nm,
            max(start_sec, nt),
            min(end_sec, nt + max(0.04, nd)),
            colors=col_spec,
            lw=3.2 if is_focus else 1.8,
            alpha=0.95,
            zorder=6 if is_focus else 4,
        )
        ax_spec.plot(
            nt,
            nm,
            "o",
            color="#ff00ff" if is_focus else "#ffee00",
            ms=6 if is_focus else 4,
            zorder=7,
        )
        ax_spec.text(
            nt,
            nm + 0.65,
            f"#{n['idx']}:{nf}·{n['noteName']}",
            color="#ffea00" if is_focus else "#ffffff",
            fontsize=7.5 if is_focus else 6.8,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", fc="#000000", alpha=0.72, ec="none"),
            zorder=8,
        )
        rect = patches.FancyBboxPatch(
            (nt, ns - 0.32),
            max(0.06, min(end_sec - nt, nd)),
            0.64,
            boxstyle="round,pad=0.02,rounding_size=0.04",
            facecolor=STRING_COLORS[ns],
            edgecolor="#ffea00" if is_focus else "#ffffff",
            linewidth=2.4 if is_focus else 0.7,
            alpha=0.95 if is_focus else 0.75,
            zorder=5 if is_focus else 3,
        )
        ax_tab.add_patch(rect)
        ax_tab.text(
            nt + 0.015,
            ns,
            f"#{n['idx']}:{nf}·{n['noteName']}",
            color="#ffffff",
            fontsize=7.2,
            fontweight="bold",
            va="center",
            zorder=6,
        )

    focus_w = max(0.14, min(0.65, d_target + 0.08))
    focus_box = patches.Rectangle(
        (t_center - 0.04, midi_target - 1.15),
        focus_w,
        2.3,
        linewidth=2.2,
        edgecolor="#ffea00",
        facecolor="none",
        linestyle="--",
        zorder=9,
    )
    ax_spec.add_patch(focus_box)
    ax_spec.axvline(t_center, color="#ffea00", lw=1.1, ls=":", alpha=0.85)
    ax_tab.axvline(t_center, color="#ffea00", lw=1.1, ls=":", alpha=0.85)

    y_lo = max(36, min(local_pitches) - 5)
    y_hi = min(92, max(local_pitches) + 6)
    ax_spec.set_ylim(y_lo, y_hi)
    ax_spec.set_xlim(start_sec, end_sec)
    ax_spec.set_ylabel("MIDI Pitch", color="#e6edf3", fontweight="bold")
    kind = str(suspect.get("kind", "AUDIT"))
    note_label = str(suspect.get("note", midi_to_note_name(midi_target)))
    if kind == "POSSIBLE_VIBRATO_SPLIT":
        crop_title = (
            f"ATTACK AUDIT: #{suspect.get('idx')} -> #{suspect.get('merge_idx')} "
            f"({note_label}, MIDI {midi_target}) at t={t_center:.3f}s"
        )
    elif kind == "UNCOVERED_CQT_RIDGE":
        crop_title = (
            f"ONSET AUDIT: {note_label} (MIDI {midi_target}) at t={t_center:.3f}s"
        )
    elif kind == "TECHNIQUE_AUDIT":
        crop_title = (
            f"ARTICULATION AUDIT: #{suspect.get('idx')} ({note_label}) "
            f"at t={t_center:.3f}s"
        )
    else:
        crop_title = (
            f"NOTE AUDIT: #{suspect.get('idx')} ({note_label}, MIDI {midi_target}) "
            f"at t={t_center:.3f}s"
        )
    ax_spec.set_title(
        crop_title,
        loc="left",
        color="#ffea00",
        fontsize=10.5,
        fontweight="bold",
    )
    ax_tab.set_ylim(-0.6, 5.7)
    ax_tab.set_ylabel("String", color="#e6edf3", fontweight="bold")
    ax_tab.set_xlabel("Song Time (seconds)", color="#e6edf3", fontweight="bold")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=125, facecolor=fig.get_facecolor())
    plt.close(fig)
    return start_sec, end_sec
