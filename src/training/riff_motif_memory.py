"""Song-level context and recurrent riff motif memory buffer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from src.models.chart import CanonicalNote


@dataclass
class RiffMotif:
    """A recurring musical motif/pattern identified within a song."""

    motif_id: str
    notes: list[CanonicalNote]
    start_time: float
    duration: float
    repetition_count: int = 1


class RiffMotifMemory:
    """Song-level memory buffer storing repeated riff patterns for contextual conditioning."""

    def __init__(self, similarity_threshold: float = 0.85) -> None:
        if not (0.0 <= similarity_threshold <= 1.0):
            raise ValueError(
                f"similarity_threshold must be between 0.0 and 1.0, got {similarity_threshold}"
            )
        self.similarity_threshold = similarity_threshold
        self.motifs: list[RiffMotif] = []

    def register_motif(
        self,
        motif_id: str,
        notes: Sequence[CanonicalNote],
        start_time: float,
        duration: float,
    ) -> RiffMotif:
        """Register a discovered riff motif into the memory buffer."""
        motif = RiffMotif(
            motif_id=motif_id,
            notes=list(notes),
            start_time=start_time,
            duration=duration,
        )
        self.motifs.append(motif)
        return motif

    def find_matching_motif(
        self, query_notes: Sequence[CanonicalNote]
    ) -> RiffMotif | None:
        """Find the closest existing motif pattern matching the query notes."""
        if not self.motifs or not query_notes:
            return None

        # Compare notes pitch/string sequence
        for motif in self.motifs:
            if len(motif.notes) == len(query_notes):
                matches = sum(
                    1
                    for n1, n2 in zip(motif.notes, query_notes)
                    if n1.string == n2.string and n1.fret == n2.fret
                )
                if matches / len(query_notes) >= self.similarity_threshold:
                    motif.repetition_count += 1
                    return motif

        return None
