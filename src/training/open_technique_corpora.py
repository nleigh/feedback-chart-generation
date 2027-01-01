"""Format adapters for open electric-guitar technique corpora (EG-IPT and GOAT).

Both adapters parse locally supplied, already-extracted corpora only — nothing
is ever downloaded here (obtain explicit user confirmation of dataset size and
destination before fetching).

* **EG-IPT** (Zenodo ``15205644``, ~29.8 GB extracted) provides 52,320
  monophonic single-note performances (96 kHz/24-bit) across 19 electric-guitar
  techniques by one professional guitarist. Pitch evidence comes from a root
  ``metadata.csv`` / ``annotations.json`` sidecar or from filename tokens
  (``midi40`` or note names such as ``E2``); the technique label is the first
  normalized directory component under the extraction root.
* **GOAT** (Zenodo ``15690894``, arXiv:2509.22655) pairs direct-injection guitar
  recordings with per-player tablature sidecars (Guitar Pro ``.gp5``/``.gp``,
  MusicXML, jams, or JSON token encodings). The player identity is the first
  directory component under the extraction root, keeping pooled manifests
  player-disjoint.
"""

from __future__ import annotations

import csv
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

AUDIO_SUFFIXES = frozenset({".wav", ".flac", ".mp3", ".aif", ".aiff", ".ogg"})
GOAT_TAB_SUFFIXES = (".gp5", ".gp", ".musicxml", ".xml", ".jams", ".json")
EG_IPT_PERFORMER = "EG-IPT professional guitarist"
EG_IPT_UNLABELED = "unlabeled"

_EG_IPT_MIDI_TOKEN = re.compile(r"midi[_\-]?(\d{1,3})", re.IGNORECASE)
_EG_IPT_NOTE_TOKEN = re.compile(
    r"(?<![A-Za-z0-9])([A-Ga-g](?:#|b)?)(\d)(?![A-Za-z0-9])"
)
_NOTE_SEMITONES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_CSV_FILE_KEYS = ("file", "filename", "name", "audio")
_CSV_PITCH_KEYS = ("pitch_midi", "midi", "pitch", "midi_pitch")
_CSV_TECHNIQUE_KEYS = ("technique", "label", "ipt", "category")


@dataclass(frozen=True)
class OpenTechniqueRecording:
    """One locally available technique-corpus recording with parsed metadata."""

    audio: Path
    artist: str
    technique: str
    pitch_midi: int | None
    duration_sec: float | None
    tab_path: Path | None = None


def _normalize_label(text: str) -> str:
    """Canonicalize a directory or metadata label into snake_case."""
    return re.sub(r"[^a-z0-9]+", "_", text.casefold()).strip("_")


def matches_dataset(value: str, label: str, record: str) -> bool:
    """Match common dataset names, record links and Zenodo DOI spellings."""
    text = unicodedata.normalize("NFKC", value).casefold().strip()
    text = re.split(r"[?#]", text, maxsplit=1)[0]
    canonical = "".join(c for c in text if c.isalnum())
    return canonical == _normalize_label(label).replace("_", "") or bool(
        re.fullmatch(
            rf"(?:(?:https?)?(?:www)?zenodoorgrecords?|"
            rf"(?:(?:https?)?(?:dx)?doiorg|doi)?105281zenodo|zenodo)?{record}",
            canonical,
        )
    )


def requires_technique_mask(row: dict[str, Any]) -> bool:
    """Require explicit label coverage for partial corpora, including AG-PT-set."""
    if row.get("label_coverage") == "tablature_and_masked_techniques":
        return True
    if "verified_techniques" in row or any(
        "verified_techniques" in n for n in row.get("lead_notes") or []
    ):
        return True
    return any(
        matches_dataset(str(row.get(key, "")), "AG-PT-set", "10159492")
        for key in ("dataset", "dataset_id", "source_dataset", "corpus")
    )


def _audio_files(root: Path) -> Iterator[Path]:
    for candidate in sorted(root.rglob("*")):
        if candidate.is_file() and candidate.suffix.lower() in AUDIO_SUFFIXES:
            yield candidate


def _duration_seconds(audio: Path) -> float | None:
    """Read the stream duration from the audio header without decoding samples."""
    try:
        import soundfile as sf

        info = sf.info(str(audio))
        if info.duration > 0:
            return float(info.duration)
    except Exception:
        return None
    return None


def _note_name_to_midi(name: str, octave: str) -> int | None:
    """Convert a scientific pitch token such as ``E2`` or ``A#3`` to MIDI."""
    steps = _NOTE_SEMITONES.get(name[0].upper())
    if steps is None:
        return None
    value = 12 * (int(octave) + 1) + steps
    for accidental in name[1:]:
        value += 1 if accidental == "#" else -1
    return value if 0 <= value <= 127 else None


def _pitch_from_filename(stem: str) -> int | None:
    """Extract MIDI pitch evidence from ``midiNN`` or note-name filename tokens."""
    match = _EG_IPT_MIDI_TOKEN.search(stem)
    if match is not None:
        value = int(match.group(1))
        if 0 <= value <= 127:
            return value
    for candidate in _EG_IPT_NOTE_TOKEN.finditer(stem):
        note_value = _note_name_to_midi(candidate.group(1), candidate.group(2))
        if note_value is not None:
            return note_value
    return None


def _row_lookup(row: dict[str, str], keys: tuple[str, ...]) -> str | None:
    for key in keys:
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return None


def _load_eg_ipt_metadata(root: Path) -> dict[str, dict[str, Any]]:
    """Load root-level ``metadata.csv`` / ``annotations.json`` pitch evidence."""
    index: dict[str, dict[str, Any]] = {}
    csv_path = root / "metadata.csv"
    if csv_path.is_file():
        with csv_path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                normalized = {
                    (key or "").strip().lower(): (value or "").strip()
                    for key, value in row.items()
                }
                name = _row_lookup(normalized, _CSV_FILE_KEYS)
                if not name:
                    continue
                pitch = _row_lookup(normalized, _CSV_PITCH_KEYS)
                technique = _row_lookup(normalized, _CSV_TECHNIQUE_KEYS)
                index[Path(name).name] = {
                    "pitch_midi": int(pitch) if pitch and pitch.isdigit() else None,
                    "technique": technique,
                }
    json_path = root / "annotations.json"
    if json_path.is_file():
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError("EG-IPT annotations.json must be a JSON array")
        for row in payload:
            if not isinstance(row, dict):
                continue
            name = row.get("file") or row.get("filename") or row.get("name")
            if not name:
                continue
            index[Path(str(name)).name] = {
                "pitch_midi": (
                    int(row["pitch_midi"])
                    if row.get("pitch_midi") is not None
                    else None
                ),
                "technique": (str(row["technique"]) if row.get("technique") else None),
            }
    return index


def iter_eg_ipt_recordings(root: Path) -> Iterator[OpenTechniqueRecording]:
    """Yield EG-IPT single-note recordings discovered under an extracted root.

    Args:
        root: Directory containing the extracted EG-IPT tree.

    Yields:
        One :class:`OpenTechniqueRecording` per audio file. ``pitch_midi`` is
        ``None`` when neither sidecar metadata nor a filename token carries pitch
        evidence, and ``duration_sec`` is ``None`` when the header is unreadable.

    Raises:
        ValueError: If ``annotations.json`` is not a JSON array.
    """
    if not root.is_dir():
        raise ValueError(f"EG-IPT root is not a directory: {root}")
    metadata = _load_eg_ipt_metadata(root)
    for audio in _audio_files(root):
        relative = audio.relative_to(root)
        parts = relative.parts
        technique = (
            _normalize_label(parts[0])
            if len(parts) > 1 and parts[0] != "metadata"
            else EG_IPT_UNLABELED
        )
        entry = metadata.get(audio.name, {})
        if entry.get("technique"):
            technique = _normalize_label(str(entry["technique"]))
        pitch = entry.get("pitch_midi")
        if pitch is None:
            pitch = _pitch_from_filename(audio.stem)
        yield OpenTechniqueRecording(
            audio=audio,
            artist=EG_IPT_PERFORMER,
            technique=technique,
            pitch_midi=int(pitch) if pitch is not None else None,
            duration_sec=_duration_seconds(audio),
        )


def _goat_tab_sidecar(audio: Path) -> Path | None:
    """Find the highest-priority tablature sidecar for one GOAT recording."""
    for suffix in GOAT_TAB_SUFFIXES:
        candidate = audio.with_suffix(suffix)
        if candidate.is_file():
            return candidate
    return None


def iter_goat_recordings(root: Path) -> Iterator[OpenTechniqueRecording]:
    """Yield GOAT recordings that have a tablature sidecar, keyed by player.

    Audio without a sidecar is skipped (enumerable via
    :func:`unpaired_goat_audio`). The player identity is the first directory
    component under ``root`` so pooled manifests stay player-disjoint.

    Args:
        root: Directory containing the locally supplied GOAT extraction.

    Yields:
        One :class:`OpenTechniqueRecording` per paired recording with
        ``tab_path`` set and ``pitch_midi``/``technique`` left to the tab reader.

    Raises:
        ValueError: If ``root`` is not a directory.
    """
    if not root.is_dir():
        raise ValueError(f"GOAT root is not a directory: {root}")
    for audio in _audio_files(root):
        tab_path = _goat_tab_sidecar(audio)
        if tab_path is None:
            continue
        relative = audio.relative_to(root)
        player = relative.parts[0] if len(relative.parts) > 1 else ""
        yield OpenTechniqueRecording(
            audio=audio,
            artist=_normalize_label(player) if player else "",
            technique="",
            pitch_midi=None,
            duration_sec=_duration_seconds(audio),
            tab_path=tab_path,
        )


def unpaired_goat_audio(root: Path) -> list[Path]:
    """List GOAT audio files that lack any recognized tablature sidecar."""
    return [audio for audio in _audio_files(root) if _goat_tab_sidecar(audio) is None]
