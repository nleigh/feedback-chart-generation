from __future__ import annotations

import json
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)


class CoTGenerator:
    """Generates synthetic Chain-of-Thought reasoning for Gemma fine-tuning.

    Builds heuristic reasoning strings from aligned audio-chart windows,
    describing note density and string activity for each window.
    """

    def __init__(
        self,
        window_description_template: str = "Analyze the guitar notes in this {duration}s window.",
    ):
        self.template = window_description_template

    def generate_reasoning(self, window: dict[str, Any]) -> str:
        """Generate a synthetic CoT reasoning string for one window.

        Parameters
        ----------
        window:
            Aligned window with ``start_time``, ``end_time``, and ``notes``
            keys. Missing keys fall back to empty-chart defaults.

        Returns
        -------
        str
            A non-empty reasoning string describing the window content.
        """
        notes = window.get("notes") or []
        start = window.get("start_time", 0.0)
        end = window.get("end_time", start)
        duration = round(end - start, 2)
        count = len(notes)

        if count == 0:
            return (
                f"The audio in this {duration}s window ({start}s-{end}s) "
                "contains no significant guitar notes. "
                "I will output an empty chart."
            )
        density = "sparse" if count < 5 else "dense"
        string_list = _note_strings(notes)
        return (
            f"In this {duration}s window ({start}s-{end}s), I detect a {density} "
            f"sequence of {count} notes. "
            f"The notes appear to be primarily {string_list} string activity. "
            "I am selecting these notes as they match the rhythmic profile "
            "of the audio."
        )

    def process_aligned_windows(
        self, aligned_windows: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Convert aligned windows into CoT dataset entries.

        Parameters
        ----------
        aligned_windows:
            List of window dicts with timing and ``notes`` keys.

        Returns
        -------
        list[dict[str, Any]]
            Entries with ``prompt``, ``reasoning``, and ``target`` keys.
        """
        dataset = []
        for window in aligned_windows:
            start = window.get("start_time", 0.0)
            end = window.get("end_time", start)
            duration = round(end - start, 2)
            try:
                prompt = self.template.format(duration=duration)
            except (KeyError, IndexError, ValueError):
                prompt = self.template
            reasoning = self.generate_reasoning(window)
            target = window.get("notes") or []
            dataset.append({"prompt": prompt, "reasoning": reasoning, "target": target})

        return dataset


def _note_strings(notes: list[Any]) -> str:
    """Return a sorted, comma-separated string-index summary for notes."""
    values = sorted(
        {int(note.get("string", 0)) if isinstance(note, dict) else 0 for note in notes}
    )
    return ", ".join(str(value) for value in values)


def generate_synthetic_reasoning(
    crnn_notes: list[dict[str, Any]],
    target_notes: list[dict[str, Any]],
) -> str:
    """Generate a synthetic Chain-of-Thought reasoning string for Gemma training.

    Describes how the final target notes were reconciled from the local
    (CRNN) transcription, providing a rationale that pairs with the target
    chart for multimodal fine-tuning.

    Parameters
    ----------
    crnn_notes : list[dict[str, Any]]
        Local CRNN note candidates, each with ``time``/``string``/``fret`` keys.
    target_notes : list[dict[str, Any]]
        Final verified notes (``TabNote`` model dumps), each with a ``string`` key.

    Returns
    -------
    str
        A non-empty, deterministic reasoning string.
    """
    crnn_count = len(crnn_notes)
    target_count = len(target_notes)

    def _strings(notes: list[dict[str, Any]]) -> str:
        values = sorted({int(note.get("string", 0)) for note in notes})
        return ", ".join(str(value) for value in values) if values else "none"

    if target_count == 0:
        return (
            f"The local CRNN model proposed {crnn_count} candidate note(s). "
            "I cross-checked each against the audio and found none confident "
            "enough to retain, so the final chart is empty."
        )

    if crnn_count == 0:
        return (
            "The local CRNN model produced no candidates. I inferred the final "
            f"chart of {target_count} note(s) directly from the audio, with "
            f"activity concentrated on strings {_strings(target_notes)}."
        )

    if target_count == crnn_count:
        return (
            f"The local CRNN model proposed {crnn_count} note(s). I verified each "
            f"against the audio and retained all {target_count}, with activity "
            f"concentrated on strings {_strings(target_notes)}."
        )

    if target_count < crnn_count:
        dropped = crnn_count - target_count
        return (
            f"The local CRNN model proposed {crnn_count} candidate note(s). I "
            f"verified each against the audio and dropped {dropped} spurious or "
            f"low-confidence note(s), retaining {target_count} note(s) with "
            f"activity concentrated on strings {_strings(target_notes)}."
        )

    added = target_count - crnn_count
    return (
        f"The local CRNN model proposed {crnn_count} candidate note(s). I verified "
        f"each against the audio and added {added} note(s) that were audible but "
        f"missed locally, yielding {target_count} note(s) with activity "
        f"concentrated on strings {_strings(target_notes)}."
    )


def generate_cot_dataset(input_json_path: str, output_json_path: str) -> None:
    """
    Reads aligned windows from a JSON file and writes a CoT dataset to another.
    """
    if not os.path.exists(input_json_path):
        logger.error(f"Input file {input_json_path} does not exist.")
        return

    with open(input_json_path, "r", encoding="utf-8") as f:
        windows = json.load(f)

    generator = CoTGenerator()
    dataset = generator.process_aligned_windows(windows)

    os.makedirs(os.path.dirname(os.path.abspath(output_json_path)), exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2)

    logger.info(
        f"Generated {len(dataset)} CoT reasoning examples to {output_json_path}"
    )


if __name__ == "__main__":
    # Example usage for local testing
    # generate_cot_dataset("test_aligned_windows.json", "test_cot_dataset.json")
    pass
