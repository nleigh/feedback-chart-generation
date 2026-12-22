from __future__ import annotations

from typing import Any

import torch

from src.models.tuning import STANDARD_OPEN_MIDI

DEFAULT_OPEN_STRING_MIDI: tuple[int, ...] = STANDARD_OPEN_MIDI


class FretboardViterbiDecoder:
    """Dynamic programming and Viterbi voicing decoder for guitar tablature.

    Decodes frame-wise string/fret probability tensors into physically playable
    tablature by modeling guitar hand positions, pitch-preserving emission costs,
    unison resolution, and smooth hand transitions along the neck.

    Attributes:
        num_strings: Number of instrument strings (default 6).
        num_frets: Number of frets per string (default 20).
        max_hand_span: Maximum comfortable fret reach without shifting (default 4).
        max_fret_jump: Maximum hand movement between frames without penalty (default 5).
        jump_penalty: Score deducted per fret of movement beyond max_fret_jump.
        open_string_midi: MIDI note numbers for open strings.
        open_transition_damping: Multiplier reducing shift penalty during open strings/rests.
        span_penalty: Penalty per fret for notes falling outside the current hand box.
    """

    def __init__(
        self,
        num_strings: int = 6,
        num_frets: int = 20,
        max_hand_span: int = 4,
        max_fret_jump: int = 5,
        jump_penalty: float = 0.08,
        open_string_midi: list[int] | tuple[int, ...] | None = None,
        open_transition_damping: float = 0.2,
        span_penalty: float = 0.25,
    ) -> None:
        """Initialize the Viterbi voicing decoder with physical constraints."""
        if num_strings <= 0:
            raise ValueError("num_strings must be positive")
        if num_frets <= 0:
            raise ValueError("num_frets must be positive")
        if max_hand_span <= 0:
            raise ValueError("max_hand_span must be positive")

        self.num_strings = num_strings
        self.num_frets = num_frets
        self.max_hand_span = max_hand_span
        self.max_fret_jump = max_fret_jump
        self.jump_penalty = jump_penalty
        self.open_transition_damping = open_transition_damping
        self.span_penalty = span_penalty

        if open_string_midi is None:
            self.open_string_midi = DEFAULT_OPEN_STRING_MIDI[:num_strings]
        else:
            if len(open_string_midi) != num_strings:
                raise ValueError(
                    f"open_string_midi length ({len(open_string_midi)}) "
                    f"must match num_strings ({num_strings})"
                )
            self.open_string_midi = tuple(open_string_midi)

        self._pitch_map = self._build_pitch_map()
        self.num_hand_positions = max(1, self.num_frets - self.max_hand_span + 1)

    def _build_pitch_map(self) -> dict[int, list[tuple[int, int]]]:
        """Build mapping from MIDI pitch to list of (string, fret) coordinates."""
        pitch_map: dict[int, list[tuple[int, int]]] = {}
        for s_idx, open_midi in enumerate(self.open_string_midi):
            for f_idx in range(self.num_frets):
                midi_val = open_midi + f_idx
                if midi_val not in pitch_map:
                    pitch_map[midi_val] = []
                pitch_map[midi_val].append((s_idx, f_idx))
        return pitch_map

    def get_pitch_map(self) -> dict[int, list[tuple[int, int]]]:
        """Return the pitch-to-coordinates dictionary.

        Returns:
            Dictionary mapping MIDI note numbers to list of (string, fret) tuples.
        """
        return self._pitch_map

    def pitch_for_string_fret(self, string_idx: int, fret: int) -> int:
        """Calculate MIDI pitch for a given string and fret.

        Args:
            string_idx: 0-indexed string index.
            fret: Fret index (0 for open string).

        Returns:
            MIDI note number.
        """
        if string_idx < 0 or string_idx >= self.num_strings:
            raise ValueError(f"Invalid string_idx: {string_idx}")
        return self.open_string_midi[string_idx] + fret

    def resolve_unisons(
        self,
        probabilities: torch.Tensor,
        threshold: float = 0.5,
    ) -> torch.Tensor:
        """Resolve unison pitch ambiguities across strings within each frame.

        When multiple strings indicate high activation for identical musical pitches,
        this suppresses lower-confidence ghost activations on redundant strings.

        Args:
            probabilities: Tensor shaped ``(frames, strings, frets)``.
            threshold: Minimum probability for active consideration.

        Returns:
            Cleaned probability tensor with unison conflicts resolved.
        """
        if probabilities.ndim != 3:
            raise ValueError("probabilities must have shape (frames, strings, frets)")
        frames, strings, frets = probabilities.shape
        if frames == 0:
            return probabilities.clone()

        resolved = probabilities.clone()
        for pitch, coords in self._pitch_map.items():
            valid_coords = [(s, f) for (s, f) in coords if s < strings and f < frets]
            if len(valid_coords) <= 1:
                continue

            for t in range(frames):
                probs = [float(resolved[t, s, f].item()) for (s, f) in valid_coords]
                active = [
                    (prob, s, f)
                    for prob, (s, f) in zip(probs, valid_coords)
                    if prob >= threshold
                ]
                if len(active) > 1:
                    active.sort(key=lambda x: x[0], reverse=True)
                    best_prob, best_s, best_f = active[0]
                    for other_prob, other_s, other_f in active[1:]:
                        if other_prob < best_prob:
                            resolved[t, other_s, other_f] = 0.0

        return resolved

    def compute_playability_violations(self, decoded: torch.Tensor) -> float:
        """Compute the fraction of frames violating physical guitar constraints.

        Violations include:
        1. More than one fret active on a single string.
        2. Non-zero fretted notes having a fret span greater than max_hand_span.

        Args:
            decoded: Boolean tensor shaped ``(frames, strings, frets)``.

        Returns:
            Playability violation rate as a float between 0.0 and 1.0.
        """
        if decoded.ndim != 3 or decoded.shape[0] == 0:
            return 0.0

        notes_per_string = decoded.sum(dim=-1)
        multi_fret = (notes_per_string > 1).any(dim=-1)

        frets_count = decoded.shape[-1]
        fret_grid = torch.arange(frets_count, device=decoded.device)

        fretted_mask = decoded.clone()
        if frets_count > 0:
            fretted_mask[:, :, 0] = False

        has_fretted = fretted_mask.any(dim=-1).any(dim=-1)
        active_frets = fretted_mask * fret_grid
        highest = active_frets.max(dim=-1).values.max(dim=-1).values
        masked = torch.where(fretted_mask, fret_grid, frets_count)
        lowest = masked.min(dim=-1).values.min(dim=-1).values
        fret_span = torch.where(has_fretted, highest - lowest, 0)

        invalid_frames = multi_fret | (fret_span > self.max_hand_span)
        return float(invalid_frames.float().mean().item())

    def decode(
        self,
        probabilities: torch.Tensor,
        threshold: float = 0.5,
        resolve_unisons: bool = True,
    ) -> torch.Tensor:
        """Decode frame-wise probabilities into playable tablature via Viterbi smoothing.

        Args:
            probabilities: Tensor shaped ``(frames, strings, frets)``.
            threshold: Minimum probability for an active note.
            resolve_unisons: Whether to apply unison ambiguity resolution.

        Returns:
            Boolean tensor with shape ``(frames, strings, frets)`` representing the
            optimal physically playable tablature.
        """
        if probabilities.ndim != 3:
            raise ValueError("probabilities must have shape (frames, strings, frets)")
        frames, strings, frets = probabilities.shape
        if frames == 0:
            return torch.zeros_like(probabilities, dtype=torch.bool)

        prob_tensor = probabilities
        if resolve_unisons:
            prob_tensor = self.resolve_unisons(prob_tensor, threshold=threshold)

        device = prob_tensor.device
        dtype = prob_tensor.dtype

        hand_positions = torch.arange(
            1, self.num_hand_positions + 1, device=device, dtype=dtype
        )
        num_pos = self.num_hand_positions

        fret_indices = torch.arange(frets, device=device, dtype=dtype)
        is_open = fret_indices == 0
        under_reach = torch.clamp(
            hand_positions[:, None] - fret_indices[None, :], min=0
        )
        over_reach = torch.clamp(
            fret_indices[None, :] - (hand_positions[:, None] + self.max_hand_span),
            min=0,
        )
        reach_penalty = (
            torch.where(is_open[None, :], 0.0, under_reach + over_reach)
            * self.span_penalty
        )

        silence_prob = torch.full(
            (frames, strings, 1),
            threshold,
            dtype=dtype,
            device=device,
        )
        prob_with_silence = torch.cat((silence_prob, prob_tensor), dim=-1).clamp_min(
            1e-8
        )
        log_prob_with_silence = prob_with_silence.log()

        candidate_fret_costs = (
            -log_prob_with_silence[:, :, None, 1:] + reach_penalty[None, None, :, :]
        )
        silence_costs = -log_prob_with_silence[:, :, 0:1].expand(-1, -1, num_pos)

        fret_scores = -candidate_fret_costs
        best_fret_scores, best_fret_indices = fret_scores.max(dim=-1)

        fret_probs_gathered = torch.gather(
            prob_tensor[:, :, None, :].expand(-1, -1, num_pos, -1),
            dim=-1,
            index=best_fret_indices.unsqueeze(-1),
        ).squeeze(-1)
        is_active = fret_probs_gathered >= threshold
        silence_score = -silence_costs
        string_pos_scores = torch.where(is_active, best_fret_scores, silence_score)
        emission_scores = string_pos_scores.sum(dim=1)

        pos_grid = torch.arange(num_pos, device=device, dtype=dtype)
        pos_dist = (pos_grid[:, None] - pos_grid[None, :]).abs()
        base_transition = (
            -torch.clamp(pos_dist - self.max_fret_jump, min=0) * self.jump_penalty
        )

        has_active_fretted_notes = (
            (prob_tensor[:, :, 1:] >= threshold).any(dim=-1).any(dim=-1)
            if frets > 1
            else torch.zeros(frames, dtype=torch.bool, device=device)
        )
        only_open_or_silent = ~has_active_fretted_notes

        viterbi_scores = emission_scores[0].clone()
        backpointers: list[torch.Tensor] = []

        for t in range(1, frames):
            trans = base_transition
            if only_open_or_silent[t]:
                trans = base_transition * self.open_transition_damping
            candidates = viterbi_scores[:, None] + trans
            best_prev_scores, prev_pos = candidates.max(dim=0)
            viterbi_scores = best_prev_scores + emission_scores[t]
            backpointers.append(prev_pos)

        best_last_pos = int(viterbi_scores.argmax().item())
        optimal_positions = [best_last_pos]
        for prev_pos_tensor in reversed(backpointers):
            best_last_pos = int(prev_pos_tensor[best_last_pos].item())
            optimal_positions.append(best_last_pos)
        optimal_positions.reverse()

        output = torch.zeros_like(probabilities, dtype=torch.bool)
        for t, pos_idx in enumerate(optimal_positions):
            for s in range(strings):
                chosen_fret = int(best_fret_indices[t, s, pos_idx].item())
                if prob_tensor[t, s, chosen_fret] >= threshold:
                    output[t, s, chosen_fret] = True

        return output

    def decode_to_notes(
        self,
        probabilities: torch.Tensor,
        threshold: float = 0.5,
        frame_duration: float = 512 / 22050,
    ) -> list[dict[str, Any]]:
        """Decode probabilities and format directly into structured note events.

        Args:
            probabilities: Tensor shaped ``(frames, strings, frets)``.
            threshold: Minimum probability threshold for note onsets.
            frame_duration: Duration of a single analysis frame in seconds.

        Returns:
            List of note event dictionaries sorted by time, string, and fret.
        """
        decoded = self.decode(probabilities, threshold=threshold)
        frames, strings, frets = decoded.shape
        notes: list[dict[str, Any]] = []

        for s in range(strings):
            fret_timeline = decoded[:, s, :]
            active_frames = fret_timeline.any(dim=-1)

            t = 0
            while t < frames:
                if active_frames[t]:
                    fret = int(fret_timeline[t].nonzero(as_tuple=False)[0].item())
                    onset_t = t
                    while t < frames and decoded[t, s, fret]:
                        t += 1
                    sustain_frames = t - onset_t
                    confidence = float(probabilities[onset_t, s, fret].item())
                    notes.append(
                        {
                            "time": round(onset_t * frame_duration, 4),
                            "string": s,
                            "fret": fret,
                            "sus": round(sustain_frames * frame_duration, 4),
                            "confidence": round(confidence, 4),
                        }
                    )
                else:
                    t += 1

        notes.sort(key=lambda n: (n["time"], n["string"], n["fret"]))
        return notes


def decode_fretboard(
    probabilities: torch.Tensor,
    threshold: float = 0.5,
    max_fret_jump: int = 5,
    jump_penalty: float = 0.08,
    max_hand_span: int = 4,
    unison_resolution: bool = True,
    open_string_midi: list[int] | tuple[int, ...] | None = None,
    open_transition_damping: float = 0.2,
) -> torch.Tensor:
    """Decode frame probabilities with per-string and hand-continuity constraints.

    Args:
        probabilities: Tensor shaped ``(frames, strings, frets)``.
        threshold: Minimum probability for an active note.
        max_fret_jump: Largest unpenalized adjacent-frame fret movement.
        jump_penalty: Score deducted per fret beyond ``max_fret_jump``.
        max_hand_span: Maximum fret distance reachable in one hand position.
        unison_resolution: Whether to resolve duplicate pitch conflicts across strings.
        open_string_midi: Optional custom open string MIDI pitches.
        open_transition_damping: Multiplier reducing shift penalty on open notes/silence.

    Returns:
        Boolean tensor with the same shape and at most one fret per string/frame.
    """
    if probabilities.ndim != 3:
        raise ValueError("probabilities must have shape (frames, strings, frets)")

    frames, strings, frets = probabilities.shape
    if frames == 0:
        return torch.zeros_like(probabilities, dtype=torch.bool)

    decoder = FretboardViterbiDecoder(
        num_strings=strings,
        num_frets=frets,
        max_hand_span=max_hand_span,
        max_fret_jump=max_fret_jump,
        jump_penalty=jump_penalty,
        open_string_midi=open_string_midi,
        open_transition_damping=open_transition_damping,
    )
    return decoder.decode(
        probabilities,
        threshold=threshold,
        resolve_unisons=unison_resolution,
    )
