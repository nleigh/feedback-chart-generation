from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.training.visualize_charts import plot_chart_comparison


@dataclass
class DummyNote:
    time: float
    string: int
    fret: int
    sus: float
    confidence: float = 1.0


class TestVisualizeCharts:
    """Test suite for chart visualization plot_chart_comparison function."""

    def test_plot_chart_comparison_with_dicts(self, tmp_path: Path) -> None:
        """Verify plot_chart_comparison generates a valid PNG file from note dictionaries."""
        crnn_notes = [
            {"time": 0.5, "string": 0, "fret": 5, "sus": 0.25, "confidence": 0.95},
            {"time": 1.0, "string": 2, "fret": 7, "sus": 0.5, "confidence": 0.88},
        ]
        gemma_notes = [
            {"time": 0.5, "string": 0, "fret": 5, "sus": 0.25},
            {"time": 1.0, "string": 2, "fret": 7, "sus": 0.5},
            {"time": 1.75, "string": 4, "fret": 12, "sus": 0.0},
        ]
        ground_truth_notes = [
            {"time": 0.5, "string": 0, "fret": 5, "sus": 0.3},
            {"time": 1.0, "string": 2, "fret": 7, "sus": 0.5},
            {"time": 1.75, "string": 4, "fret": 12, "sus": 0.1},
        ]

        output_file = str(tmp_path / "chart_comparison.png")
        result_path = plot_chart_comparison(
            crnn_notes=crnn_notes,
            gemma_notes=gemma_notes,
            ground_truth_notes=ground_truth_notes,
            output_path=output_file,
            title="Unit Test Evaluation Comparison",
        )

        assert result_path == os.path.abspath(output_file)
        assert os.path.exists(result_path)
        assert os.path.getsize(result_path) > 0

    def test_plot_chart_comparison_with_objects(self, tmp_path: Path) -> None:
        """Verify plot_chart_comparison handles object note instances."""
        crnn_notes = [DummyNote(time=0.5, string=0, fret=5, sus=0.25)]
        gemma_notes = [DummyNote(time=0.5, string=0, fret=5, sus=0.25)]
        ground_truth_notes = [DummyNote(time=0.5, string=0, fret=5, sus=0.25)]

        output_file = str(tmp_path / "obj_comparison.png")
        result_path = plot_chart_comparison(
            crnn_notes=crnn_notes,
            gemma_notes=gemma_notes,
            ground_truth_notes=ground_truth_notes,
            output_path=output_file,
        )

        assert os.path.exists(result_path)
        assert os.path.getsize(result_path) > 0

    def test_plot_chart_comparison_with_numpy_array(self, tmp_path: Path) -> None:
        """Verify plot_chart_comparison handles 3D numpy array CRNN prediction heatmaps."""
        frames = 100
        logits = np.zeros((frames, 6, 20), dtype=np.float32)
        logits[25, 0, 5] = 0.95
        logits[26, 0, 5] = 0.90
        logits[50, 3, 10] = 0.85

        gemma_notes = [{"time": 0.5, "string": 0, "fret": 5, "sus": 0.2}]
        ground_truth_notes = [{"time": 0.5, "string": 0, "fret": 5, "sus": 0.2}]

        output_file = str(tmp_path / "heatmap_comparison.png")
        result_path = plot_chart_comparison(
            crnn_notes=logits,
            gemma_notes=gemma_notes,
            ground_truth_notes=ground_truth_notes,
            output_path=output_file,
        )

        assert os.path.exists(result_path)
        assert os.path.getsize(result_path) > 0

    def test_plot_chart_comparison_with_2d_and_invalid_numpy_arrays(
        self, tmp_path: Path
    ) -> None:
        """Verify plot_chart_comparison handles 2D and invalid dimensional numpy arrays."""
        heatmap_2d = np.zeros((100, 6), dtype=np.float32)
        invalid_1d = np.zeros((100,), dtype=np.float32)

        output_file_2d = str(tmp_path / "2d_comparison.png")
        path_2d = plot_chart_comparison(
            crnn_notes=heatmap_2d,
            gemma_notes=[],
            ground_truth_notes=[],
            output_path=output_file_2d,
        )
        assert os.path.exists(path_2d)

        output_file_invalid = str(tmp_path / "invalid_comparison.png")
        path_invalid = plot_chart_comparison(
            crnn_notes=invalid_1d,
            gemma_notes=[],
            ground_truth_notes=[],
            output_path=output_file_invalid,
        )
        assert os.path.exists(path_invalid)

    def test_plot_chart_comparison_alternative_key_schema(self, tmp_path: Path) -> None:
        """Verify plot_chart_comparison handles alternative note schemas ('t', 'd')."""
        crnn_notes = [{"t": 0.2, "string": 1, "fret": 3, "d": 0.4}]
        gemma_notes = [{"t": 0.2, "string": 1, "fret": 3, "d": 0.4}]
        ground_truth_notes = [{"t": 0.2, "string": 1, "fret": 3, "d": 0.4}]

        output_file = str(tmp_path / "alt_schema_comparison.png")
        result_path = plot_chart_comparison(
            crnn_notes=crnn_notes,
            gemma_notes=gemma_notes,
            ground_truth_notes=ground_truth_notes,
            output_path=output_file,
        )

        assert os.path.exists(result_path)
        assert os.path.getsize(result_path) > 0
