from __future__ import annotations

import os
from typing import Any

from matplotlib.axes import Axes
from src.models.chart import NOTE_ALIASES, normalize_note_coordinates

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.ml.crnn_postprocessor import (
    FRAME_DURATION,
    extract_notes_from_logits,
)

STRING_COLORS: list[str] = [
    "#E63946",  # String 0 (Red)
    "#FFB703",  # String 1 (Yellow/Gold)
    "#219EBC",  # String 2 (Blue)
    "#FB8500",  # String 3 (Orange)
    "#52B788",  # String 4 (Green)
    "#9D4EDD",  # String 5 (Purple)
]

STRING_LABELS: list[str] = [
    "String 0 (E2)",
    "String 1 (A2)",
    "String 2 (D3)",
    "String 3 (G3)",
    "String 4 (B3)",
    "String 5 (E4)",
]


def _normalize_note(note: Any) -> dict[str, Any]:
    """Extract standard note attributes from dictionary, object, or Pydantic model.

    Parameters
    ----------
    note : Any
        Note event representation (dict, object, or Pydantic model).

    Returns
    -------
    dict[str, Any]
        Normalized dict with keys 'time', 'string', 'fret', 'sus', and 'confidence'.
    """
    if not isinstance(note, dict):
        fields = {name for aliases in NOTE_ALIASES.values() for name in aliases}
        fields.add("confidence")
        note = {name: getattr(note, name) for name in fields if hasattr(note, name)}
    normalized = normalize_note_coordinates(note)
    return {
        "time": round(normalized["time"], 4),
        "string": normalized["string"],
        "fret": normalized["fret"],
        "sus": round(normalized["sus"], 4),
        "confidence": round(float(note.get("confidence", 1.0)), 4),
    }


def _convert_input_to_notes(
    raw_notes: list[dict[str, Any]] | list[Any] | np.ndarray,
) -> tuple[list[dict[str, Any]], np.ndarray | None]:
    """Convert input notes or numpy array logits into a normalized note list.

    Parameters
    ----------
    raw_notes : list[dict[str, Any]] | list[Any] | np.ndarray
        Note events or 3D numpy array logits of shape ``(frames, 6, 20)``.

    Returns
    -------
    tuple[list[dict[str, Any]], np.ndarray | None]
        A tuple of ``(normalized_notes, heatmap_array)``.
    """
    if isinstance(raw_notes, np.ndarray):
        if raw_notes.ndim == 3:
            notes = extract_notes_from_logits(raw_notes)
            heatmap = np.max(raw_notes, axis=2).T
            return notes, heatmap
        elif raw_notes.ndim == 2:
            return [], raw_notes.T
        else:
            return [], None

    normalized_notes = [_normalize_note(n) for n in raw_notes]
    return normalized_notes, None


def _plot_panel(
    ax: Axes,
    notes: list[dict[str, Any]],
    heatmap: np.ndarray | None,
    panel_title: str,
) -> None:
    """Plot a single note panel on the provided matplotlib Axes.

    Parameters
    ----------
    ax : plt.Axes
        Matplotlib Axes to draw on.
    notes : list[dict[str, Any]]
        Normalized note events list.
    heatmap : np.ndarray | None
        Optional 2D array of shape ``(6, frames)`` to render as background heatmap.
    panel_title : str
        Subplot title label.
    """
    ax.set_title(panel_title, fontsize=12, fontweight="bold", pad=6)
    ax.set_yticks(range(6))
    ax.set_yticklabels(STRING_LABELS, fontsize=9)
    ax.set_ylim(-0.6, 5.6)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.set_ylabel("String", fontsize=10)

    if heatmap is not None and heatmap.size > 0:
        frames = heatmap.shape[1]
        extent = (0.0, frames * FRAME_DURATION, -0.5, 5.5)
        ax.imshow(
            heatmap,
            aspect="auto",
            origin="lower",
            extent=extent,
            cmap="plasma",
            alpha=0.45,
        )

    for note in notes:
        time = note["time"]
        string_idx = min(max(note["string"], 0), 5)
        fret = note["fret"]
        sus = note["sus"]
        color = STRING_COLORS[string_idx]

        if sus > 0.0:
            ax.plot(
                [time, time + sus],
                [string_idx, string_idx],
                color=color,
                linewidth=3.0,
                alpha=0.75,
                zorder=2,
            )

        ax.scatter(
            time,
            string_idx,
            color=color,
            s=50,
            edgecolors="black",
            linewidths=0.8,
            zorder=3,
        )
        ax.annotate(
            str(fret),
            (time, string_idx),
            xytext=(0, 4),
            textcoords="offset points",
            fontsize=8,
            fontweight="bold",
            ha="center",
            va="bottom",
            color="black",
            zorder=4,
        )


def plot_chart_comparison(
    crnn_notes: list[dict[str, Any]] | list[Any] | np.ndarray,
    gemma_notes: list[dict[str, Any]] | list[Any],
    ground_truth_notes: list[dict[str, Any]] | list[Any],
    output_path: str,
    title: str = "Chart Evaluation Comparison",
) -> str:
    """Render a 3-panel stacked timeline plot comparing chart generation layers.

    Compares note onset events, string assignments, and fret numbers across
    CRNN predictions, Gemma generated outputs, and Ground Truth targets.

    Parameters
    ----------
    crnn_notes : list[dict[str, Any]] | list[Any] | np.ndarray
        CRNN predictions as note dictionaries/objects or 3D numpy array logits.
    gemma_notes : list[dict[str, Any]] | list[Any]
        Gemma generated note dictionaries/objects.
    ground_truth_notes : list[dict[str, Any]] | list[Any]
        Ground Truth chart target note dictionaries/objects.
    output_path : str
        Output file path for the generated PNG plot.
    title : str, optional
        Overall chart comparison title, by default "Chart Evaluation Comparison".

    Returns
    -------
    str
        Absolute file path string of the saved plot.
    """
    crnn_list, crnn_heatmap = _convert_input_to_notes(crnn_notes)
    gemma_list, _ = _convert_input_to_notes(gemma_notes)
    gt_list, _ = _convert_input_to_notes(ground_truth_notes)

    fig, (ax_crnn, ax_gemma, ax_gt) = plt.subplots(
        3, 1, figsize=(14, 9), sharex=True, sharey=True
    )
    fig.suptitle(title, fontsize=15, fontweight="bold")

    _plot_panel(ax_crnn, crnn_list, crnn_heatmap, "CRNN Predictions / Heatmap")
    _plot_panel(ax_gemma, gemma_list, None, "Gemma Generated Notes")
    _plot_panel(ax_gt, gt_list, None, "Ground Truth Annotations")

    ax_gt.set_xlabel("Time (seconds)", fontsize=11, fontweight="bold")
    plt.tight_layout()

    abs_output_path = os.path.abspath(output_path)
    parent_dir = os.path.dirname(abs_output_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    fig.savefig(abs_output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return abs_output_path
