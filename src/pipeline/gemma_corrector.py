"""Confidence-gated Gemma post-CRNN corrector with safe fallback."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import math
from typing import Literal

from src.models.chart import NoteEvent, QAChartCorrection

logger = logging.getLogger(__name__)


@dataclass
class CorrectionDecision:
    """Audit record for a single correction decision."""

    window_index: int
    status: Literal["accepted", "rejected", "fallback"]
    confidence: float | None
    reason: str
    original_notes_count: int
    corrected_notes_count: int


@dataclass
class CorrectionResult:
    """Overall outcome of post-CRNN chart refinement."""

    notes: list[NoteEvent]
    is_modified: bool
    decisions: list[CorrectionDecision] = field(default_factory=list)


class GemmaCorrector:
    """Post-CRNN multimodal refinement pipeline stage."""

    def __init__(
        self,
        enabled: bool = False,
        confidence_threshold: float = 0.85,
    ) -> None:
        if (
            isinstance(confidence_threshold, bool)
            or not math.isfinite(confidence_threshold)
            or not 0 <= confidence_threshold <= 1
        ):
            raise ValueError(
                "QA confidence threshold must be finite and between zero and one"
            )
        self.enabled = enabled
        self.confidence_threshold = confidence_threshold

    def apply_corrections(
        self,
        original_notes: list[NoteEvent],
        qa_response: QAChartCorrection | None = None,
        window_index: int = 0,
    ) -> CorrectionResult:
        """Evaluate QA response and return refined notes or safe fallback."""
        if not self.enabled:
            logger.info("Gemma corrector is disabled; returning original CRNN notes.")
            return CorrectionResult(
                notes=original_notes,
                is_modified=False,
                decisions=[
                    CorrectionDecision(
                        window_index=window_index,
                        status="fallback",
                        confidence=0.0,
                        reason="Gemma corrector disabled by feature flag",
                        original_notes_count=len(original_notes),
                        corrected_notes_count=0,
                    )
                ],
            )

        if qa_response is None:
            logger.warning("No QA response received; falling back to original notes.")
            return CorrectionResult(
                notes=original_notes,
                is_modified=False,
                decisions=[
                    CorrectionDecision(
                        window_index=window_index,
                        status="fallback",
                        confidence=0.0,
                        reason="QA response is None",
                        original_notes_count=len(original_notes),
                        corrected_notes_count=0,
                    )
                ],
            )

        try:
            qa_response = QAChartCorrection.model_validate(qa_response.model_dump())
        except ValueError:
            return CorrectionResult(
                notes=original_notes,
                is_modified=False,
                decisions=[
                    CorrectionDecision(
                        window_index=window_index,
                        status="rejected",
                        confidence=None,
                        reason="Invalid QA response",
                        original_notes_count=len(original_notes),
                        corrected_notes_count=0,
                    )
                ],
            )

        if (
            qa_response.confidence is None
            or qa_response.confidence < self.confidence_threshold
        ):
            reason = (
                "Confidence unavailable"
                if qa_response.confidence is None
                else f"Confidence below threshold {self.confidence_threshold}"
            )
            logger.info("%s; rejecting corrections.", reason)
            return CorrectionResult(
                notes=original_notes,
                is_modified=False,
                decisions=[
                    CorrectionDecision(
                        window_index=window_index,
                        status="rejected",
                        confidence=qa_response.confidence,
                        reason=reason,
                        original_notes_count=len(original_notes),
                        corrected_notes_count=len(qa_response.corrections),
                    )
                ],
            )

        logger.info(
            f"Accepted {len(qa_response.corrections)} QA corrections "
            f"(confidence: {qa_response.confidence:.3f})."
        )
        return CorrectionResult(
            notes=qa_response.corrections,
            is_modified=True,
            decisions=[
                CorrectionDecision(
                    window_index=window_index,
                    status="accepted",
                    confidence=qa_response.confidence,
                    reason=qa_response.reasoning,
                    original_notes_count=len(original_notes),
                    corrected_notes_count=len(qa_response.corrections),
                )
            ],
        )
