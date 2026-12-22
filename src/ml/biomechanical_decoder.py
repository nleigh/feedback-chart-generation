"""Biomechanical Viterbi and hand-position beam search decoder for guitar tablature."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from src.models.tuning import STANDARD_OPEN_MIDI

STANDARD_TUNING: list[int] = list(STANDARD_OPEN_MIDI)
_NUT_FRET_UNIT: float = 1.0 - (2.0 ** (-1.0 / 12.0))


def physical_fret_distance(fret_a: float, fret_b: float) -> float:
    """Compute logarithmic fretboard distance normalized to nut-to-fret-1 width."""
    fa = max(0.0, float(fret_a))
    fb = max(0.0, float(fret_b))
    pos_a = 1.0 - (2.0 ** (-fa / 12.0))
    pos_b = 1.0 - (2.0 ** (-fb / 12.0))
    return abs(pos_b - pos_a) / _NUT_FRET_UNIT


def directional_physical_fret_distance(
    fret_from: float,
    fret_to: float,
    *,
    up_weight: float = 0.85,
    down_weight: float = 1.10,
) -> float:
    """Compute asymmetric physical fretboard shift distance (up-neck easier than down)."""
    dist = physical_fret_distance(fret_from, fret_to)
    if fret_to > fret_from:
        return dist * up_weight
    if fret_to < fret_from:
        return dist * down_weight
    return 0.0


@dataclass(frozen=True)
class FingeringPosition:
    """A specific (string, fret) note choice on the guitar fretboard."""

    string: int
    fret: int
    time: float = 0.0


def compute_hand_span_cost(
    pos1: FingeringPosition,
    pos2: FingeringPosition,
    dt: float = 0.0,
    hand_box_limit: int = 4,
    string_crossing_weight: float = 1.0,
    velocity_weight: float = 0.5,
    *,
    use_physical_fret_distance: bool = True,
) -> float:
    """Compute biomechanical transition penalty between two sequential fingerings.

    Args:
        pos1: Source fingering position.
        pos2: Destination fingering position.
        dt: Time delta in seconds between note onsets.
        hand_box_limit: Maximum natural hand span in frets (default 4).
        string_crossing_weight: Multiplier for non-adjacent string jumps.
        velocity_weight: Multiplier for fast neck position shifts.
        use_physical_fret_distance: Use logarithmic directional fret distance.

    Returns:
        Biomechanical transition energy cost.
    """
    if pos1.fret == 0 or pos2.fret == 0:
        return 0.0

    fret_dist = abs(pos1.fret - pos2.fret)
    string_dist = abs(pos1.string - pos2.string)
    crossing_penalty = max(0, string_dist - 1) * 0.5 * string_crossing_weight

    if use_physical_fret_distance:
        phys_dist = directional_physical_fret_distance(pos1.fret, pos2.fret)
        span_penalty = 0.0
        if fret_dist > hand_box_limit:
            span_penalty = (
                max(0.0, phys_dist - physical_fret_distance(0.0, float(hand_box_limit)))
                * 2.5
            )
            span_penalty = max(span_penalty, (fret_dist - hand_box_limit) * 1.25)
        velocity_penalty = 0.0
        if dt > 0.0:
            velocity = phys_dist / max(dt, 0.05)
            if velocity > 16.0:
                velocity_penalty = (velocity - 16.0) * 0.06 * velocity_weight
        return phys_dist * 0.45 + span_penalty + crossing_penalty + velocity_penalty

    span_penalty = 0.0
    if fret_dist > hand_box_limit:
        span_penalty = (fret_dist - hand_box_limit) * 2.5

    velocity_penalty = 0.0
    if dt > 0.0:
        velocity = fret_dist / max(dt, 0.05)
        if velocity > 20.0:
            velocity_penalty = (velocity - 20.0) * 0.05 * velocity_weight

    return fret_dist * 0.4 + span_penalty + crossing_penalty + velocity_penalty


def compute_chord_span_cost(
    positions: Sequence[FingeringPosition],
    hand_box_limit: int = 4,
) -> float:
    """Compute simultaneous physical playability penalty for a chord.

    Args:
        positions: Collection of simultaneous note choices.
        hand_box_limit: Maximum allowed fret reach across strings.

    Returns:
        Playability violation penalty (0.0 if perfectly playable).
    """
    if len(positions) <= 1:
        return 0.0

    # Check for string collisions (two frets on the same physical string)
    strings = [p.string for p in positions]
    if len(strings) != len(set(strings)):
        return 100.0

    fretted = [p.fret for p in positions if p.fret > 0]
    if len(fretted) <= 1:
        return 0.0

    span = max(fretted) - min(fretted)
    if span > hand_box_limit:
        return float((span - hand_box_limit) * 10.0)
    return 0.0


def get_candidate_fingerings_for_midi(
    midi_pitch: int,
    tuning: Sequence[int] = STANDARD_TUNING,
    max_fret: int = 24,
) -> list[FingeringPosition]:
    """Find all valid (string, fret) positions that produce a given MIDI pitch.

    Args:
        midi_pitch: Integer MIDI note number (e.g., 60 for middle C).
        tuning: MIDI notes for open strings.
        max_fret: Highest available fret on the fretboard.

    Returns:
        List of physically possible FingeringPositions.
    """
    candidates: list[FingeringPosition] = []
    for string_idx, open_pitch in enumerate(tuning):
        fret = midi_pitch - open_pitch
        if 0 <= fret <= max_fret:
            candidates.append(FingeringPosition(string=string_idx, fret=fret))
    return candidates


class BiomechanicalDecoder:
    """Viterbi / Beam Search decoder optimizing playable hand positions."""

    def __init__(
        self,
        beam_width: int = 5,
        hand_box_limit: int = 4,
        string_crossing_weight: float = 1.0,
        velocity_weight: float = 0.5,
        tuning: Sequence[int] | None = None,
    ) -> None:
        self.beam_width = beam_width
        self.hand_box_limit = hand_box_limit
        self.string_crossing_weight = string_crossing_weight
        self.velocity_weight = velocity_weight
        self.tuning = list(tuning) if tuning is not None else list(STANDARD_TUNING)

    def decode_sequence(
        self, candidate_sequence: Sequence[list[tuple[FingeringPosition, float]]]
    ) -> list[FingeringPosition]:
        """Decode a sequence of candidate note emissions using Viterbi dynamic programming."""
        if not candidate_sequence:
            return []

        beams: list[tuple[float, list[FingeringPosition]]] = [
            (-math.log(max(prob, 1e-6)), [pos]) for pos, prob in candidate_sequence[0]
        ]
        beams.sort(key=lambda x: x[0])
        beams = beams[: self.beam_width]

        for step_idx, step_candidates in enumerate(candidate_sequence[1:], start=1):
            new_beams: list[tuple[float, list[FingeringPosition]]] = []

            for prev_cost, prev_path in beams:
                last_pos = prev_path[-1]

                for curr_pos, prob in step_candidates:
                    emission_cost = -math.log(max(prob, 1e-6))
                    dt = max(0.0, curr_pos.time - last_pos.time)
                    transition_cost = compute_hand_span_cost(
                        last_pos,
                        curr_pos,
                        dt=dt,
                        hand_box_limit=self.hand_box_limit,
                        string_crossing_weight=self.string_crossing_weight,
                        velocity_weight=self.velocity_weight,
                    )
                    total_cost = prev_cost + emission_cost + transition_cost
                    new_beams.append((total_cost, prev_path + [curr_pos]))

            new_beams.sort(key=lambda x: x[0])
            beams = new_beams[: self.beam_width]

        return beams[0][1] if beams else []

    def optimize_note_sequence(
        self, notes: list[dict], time_tolerance: float = 0.02
    ) -> list[dict]:
        """Optimize a list of extracted notes into an ergonomically optimal sequence.

        Args:
            notes: List of note dicts with keys 'time', 'string', 'fret', 'sus', 'confidence'.
            time_tolerance: Window in seconds to group simultaneous notes into chords.

        Returns:
            New list of note dicts with resolved string/fret fingerings.
        """
        if not notes:
            return []

        sorted_notes = sorted(notes, key=lambda n: n["time"])

        # Group notes into temporal frames / chords
        frames: list[list[dict]] = []
        current_frame: list[dict] = [sorted_notes[0]]

        for note in sorted_notes[1:]:
            if note["time"] - current_frame[0]["time"] <= time_tolerance:
                current_frame.append(note)
            else:
                frames.append(current_frame)
                current_frame = [note]
        if current_frame:
            frames.append(current_frame)

        frame_candidates = [self._build_frame_candidates(frame) for frame in frames]
        best_frames = self._decode_frame_sequence(frame_candidates)

        optimized_notes: list[dict] = []
        for positions, frame in zip(best_frames, frames):
            for pos, orig in zip(positions, frame):
                opt_note = dict(orig)
                opt_note["string"] = pos.string
                opt_note["fret"] = pos.fret
                opt_note["expectedMidi"] = self.tuning[pos.string] + pos.fret
                optimized_notes.append(opt_note)

        optimized_notes.sort(key=lambda n: (n["time"], n["string"], n["fret"]))

        return optimized_notes

    def _build_frame_candidates(
        self, frame: Sequence[dict]
    ) -> list[tuple[tuple[FingeringPosition, ...], float]]:
        candidates: list[tuple[tuple[FingeringPosition, ...], float]] = [((), 0.0)]
        candidate_limit = max(self.beam_width * 8, 32)

        for note in frame:
            string = int(note["string"])
            fret = int(note["fret"])
            note_time = float(note["time"])
            confidence = float(note.get("confidence", 0.8))
            midi_pitch = self.tuning[string] + fret
            alternatives = get_candidate_fingerings_for_midi(midi_pitch, self.tuning)

            expanded: list[tuple[tuple[FingeringPosition, ...], float]] = []
            for positions, cost in candidates:
                for alternative in alternatives:
                    position = FingeringPosition(
                        string=alternative.string,
                        fret=alternative.fret,
                        time=note_time,
                    )
                    probability = (
                        confidence
                        if alternative.string == string and alternative.fret == fret
                        else confidence * 0.7
                    )
                    new_positions = positions + (position,)
                    total_cost = (
                        cost
                        - math.log(max(probability, 1e-6))
                        + compute_chord_span_cost(
                            new_positions, hand_box_limit=self.hand_box_limit
                        )
                    )
                    expanded.append((new_positions, total_cost))

            expanded.sort(key=lambda item: item[1])
            candidates = expanded[:candidate_limit]

        return candidates

    def _decode_frame_sequence(
        self,
        candidate_sequence: Sequence[list[tuple[tuple[FingeringPosition, ...], float]]],
    ) -> list[tuple[FingeringPosition, ...]]:
        if not candidate_sequence or not candidate_sequence[0]:
            return []

        beams: list[tuple[float, list[tuple[FingeringPosition, ...]]]] = [
            (candidate_cost, [positions])
            for positions, candidate_cost in candidate_sequence[0]
        ]
        beams.sort(key=lambda item: item[0])
        beams = beams[: self.beam_width]

        for step_candidates in candidate_sequence[1:]:
            new_beams: list[tuple[float, list[tuple[FingeringPosition, ...]]]] = []
            for previous_cost, previous_path in beams:
                previous_positions = previous_path[-1]
                for current_positions, candidate_cost in step_candidates:
                    transition_cost = self._compute_frame_transition_cost(
                        previous_positions, current_positions
                    )
                    new_beams.append(
                        (
                            previous_cost + candidate_cost + transition_cost,
                            previous_path + [current_positions],
                        )
                    )

            new_beams.sort(key=lambda item: item[0])
            beams = new_beams[: self.beam_width]

        return beams[0][1] if beams else []

    def _compute_frame_transition_cost(
        self,
        previous_positions: Sequence[FingeringPosition],
        current_positions: Sequence[FingeringPosition],
    ) -> float:
        if not previous_positions or not current_positions:
            return 0.0

        total_cost = 0.0
        for current in current_positions:
            transition_costs = [
                compute_hand_span_cost(
                    previous,
                    current,
                    dt=max(0.0, current.time - previous.time),
                    hand_box_limit=self.hand_box_limit,
                    string_crossing_weight=self.string_crossing_weight,
                    velocity_weight=self.velocity_weight,
                )
                for previous in previous_positions
            ]
            total_cost += min(transition_costs)

        return total_cost / len(current_positions)

    def compute_playability_metrics(
        self, notes: Sequence[dict], time_tolerance: float = 0.02
    ) -> dict[str, float]:
        """Compute playability statistics and physical violation rates across notes.

        Returns:
            Dictionary containing 'playability_accuracy', 'violations_count',
            'hand_span_violations', and 'string_collision_violations'.
        """
        if not notes:
            return {
                "playability_accuracy": 1.0,
                "violations_count": 0.0,
                "hand_span_violations": 0.0,
                "string_collision_violations": 0.0,
            }

        sorted_notes = sorted(notes, key=lambda n: n["time"])
        frames: list[list[dict]] = []
        current_frame: list[dict] = [sorted_notes[0]]

        for note in sorted_notes[1:]:
            if note["time"] - current_frame[0]["time"] <= time_tolerance:
                current_frame.append(note)
            else:
                frames.append(current_frame)
                current_frame = [note]
        if current_frame:
            frames.append(current_frame)

        span_violations = 0
        collision_violations = 0

        for frame in frames:
            positions = [
                FingeringPosition(
                    string=int(n["string"]),
                    fret=int(n["fret"]),
                    time=float(n["time"]),
                )
                for n in frame
            ]
            cost = compute_chord_span_cost(positions, self.hand_box_limit)
            if cost >= 100.0:
                collision_violations += 1
            elif cost > 0.0:
                span_violations += 1

        total_violations = span_violations + collision_violations
        accuracy = max(0.0, 1.0 - (total_violations / max(1, len(frames))))

        return {
            "playability_accuracy": round(accuracy, 4),
            "violations_count": float(total_violations),
            "hand_span_violations": float(span_violations),
            "string_collision_violations": float(collision_violations),
        }
