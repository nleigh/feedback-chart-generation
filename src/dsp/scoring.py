"""Scoring module for real-time play-along hit/miss evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class HitEvaluation:
    """Structure representing a single note hit evaluation.

    Attributes:
        rating: Rating string ("PERFECT", "GOOD", "MISS").
        cents_error: Difference in pitch in cents.
        time_delta_ms: Difference in timing in milliseconds.
        points: Points awarded for this note hit.
        streak: Current updated streak count.
        multiplier: Current updated streak multiplier.
    """

    rating: str
    cents_error: float
    time_delta_ms: float
    points: int
    streak: int
    multiplier: int


@dataclass
class PlayAlongScoreEngine:
    """Manages hit scoring, streaks, multipliers, and accuracy calculations.

    Attributes:
        perfect_cents_max: Maximum cents detuning for PERFECT rating (default 15.0).
        good_cents_max: Maximum cents detuning for GOOD rating (default 30.0).
        perfect_time_ms: Maximum timing delta for PERFECT rating (default 25.0 ms).
        good_time_ms: Maximum timing delta for GOOD rating (default 50.0 ms).
        streak_step: Number of hits per multiplier increase (default 10).
        max_multiplier: Maximum score multiplier cap (default 4).
    """

    perfect_cents_max: float = 15.0
    good_cents_max: float = 30.0
    perfect_time_ms: float = 25.0
    good_time_ms: float = 50.0
    streak_step: int = 10
    max_multiplier: int = 4

    score: int = field(default=0, init=False)
    streak: int = field(default=0, init=False)
    multiplier: int = field(default=1, init=False)
    hits_count: int = field(default=0, init=False)
    misses_count: int = field(default=0, init=False)

    def evaluate_note_hit(
        self,
        detected_midi: int,
        target_midi: int,
        cents_offset: float = 0.0,
        time_delta_ms: float = 0.0,
    ) -> HitEvaluation:
        """Evaluate player note hit against target note specifications.

        Args:
            detected_midi: Detected MIDI pitch number.
            target_midi: Expected target MIDI note from chart.
            cents_offset: Detuning offset in cents.
            time_delta_ms: Timing offset in milliseconds.

        Returns:
            HitEvaluation result dataclass.
        """
        midi_diff = abs(detected_midi - target_midi)
        abs_cents = abs(cents_offset)
        abs_time = abs(time_delta_ms)

        if (
            midi_diff == 0
            and abs_cents <= self.perfect_cents_max
            and abs_time <= self.perfect_time_ms
        ):
            rating = "PERFECT"
            base_points = 100
        elif (
            midi_diff == 0
            and abs_cents <= self.good_cents_max
            and abs_time <= self.good_time_ms
        ):
            rating = "GOOD"
            base_points = 50
        else:
            rating = "MISS"
            base_points = 0

        if rating in ("PERFECT", "GOOD"):
            self.streak += 1
            self.hits_count += 1
            step = max(1, self.streak_step)
            self.multiplier = min(self.max_multiplier, 1 + (self.streak // step))
            points = base_points * self.multiplier
            self.score += points
        else:
            self.streak = 0
            self.multiplier = 1
            self.misses_count += 1
            points = 0

        return HitEvaluation(
            rating=rating,
            cents_error=cents_offset,
            time_delta_ms=time_delta_ms,
            points=points,
            streak=self.streak,
            multiplier=self.multiplier,
        )

    def get_accuracy_percentage(self) -> float:
        """Calculate current overall accuracy percentage.

        Returns:
            Accuracy percentage (0.0 to 100.0).
        """
        total = self.hits_count + self.misses_count
        if total == 0:
            return 100.0
        return (self.hits_count / total) * 100.0

    def reset(self) -> None:
        """Reset score session counters to initial values."""
        self.score = 0
        self.streak = 0
        self.multiplier = 1
        self.hits_count = 0
        self.misses_count = 0
