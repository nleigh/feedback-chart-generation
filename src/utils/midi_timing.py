"""Validate synchronous MuScriptor MIDI timing for inference and training."""

from __future__ import annotations

from io import BytesIO


def normalize_conductor_tempos(payload: bytes) -> bytes:
    """Drop repeated conductor tempos from instrument tracks without moving notes."""
    import mido

    midi = mido.MidiFile(file=BytesIO(payload))
    if midi.type == 0:
        return payload
    if midi.type != 1 or not midi.tracks:
        raise ValueError("Expected a synchronous MuScriptor MIDI")
    tempos: set[tuple[int, int]] = set()
    for index, track in enumerate(midi.tracks):
        tick = 0
        carry = 0
        kept = []
        for message in track:
            tick += message.time
            if message.type == "set_tempo":
                if index == 0:
                    tempos.add((tick, message.tempo))
                else:
                    if (tick, message.tempo) not in tempos:
                        raise ValueError("Conflicting MuScriptor MIDI tempo")
                    carry += message.time
                    continue
            kept.append(message.copy(time=message.time + carry))
            carry = 0
        track[:] = kept
    output = BytesIO()
    midi.save(file=output)
    return output.getvalue()
