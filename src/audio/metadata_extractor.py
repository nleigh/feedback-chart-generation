from __future__ import annotations

import os
from pathlib import Path
import re
from typing import Any

from src.models.metadata import SongMetadata
from src.utils.logger import setup_logger

try:
    import av
except ImportError:
    av = None  # type: ignore[assignment]

logger = setup_logger("feedback.metadata_extractor")


def parse_filename_and_path(audio_path: str) -> dict[str, Any]:
    """Extract candidate artist, title, and album from path and filename conventions.

    Supports patterns like:
      - ``03 - The Blower's Daughter.mp3`` -> title: "The Blower's Daughter"
      - ``Damien Rice - The Blower's Daughter.mp3`` -> artist: "Damien Rice", title: "The Blower's Daughter"
      - ``.../Damien Rice/Albums/[2002] - O/03 - The Blower's Daughter.mp3``
    """
    raw_path = Path(audio_path)
    stem = raw_path.stem

    artist = "Unknown Artist"
    title = stem
    album = "Unknown Album"
    year = 2000

    # 1. Check track prefix: e.g. "03 - Song Title" or "03. Song Title"
    track_match = re.match(r"^\d{1,3}\s*[-._]\s*(.+)$", stem)
    if track_match:
        title = track_match.group(1).strip()
    elif " - " in stem:
        parts = stem.split(" - ", 1)
        artist = parts[0].strip()
        title = parts[1].strip()

    # 2. Only infer Album/Artist from directory structure if structured like a music collection
    parent_name = raw_path.parent.name if len(raw_path.parts) > 1 else ""
    if parent_name:
        year_match = re.search(r"\[(\d{4})\]|\((\d{4})\)", parent_name)
        if year_match:
            try:
                year_val = int(year_match.group(1) or year_match.group(2))
                if 1900 <= year_val <= 2100:
                    year = year_val
            except (ValueError, TypeError):
                pass
            clean_parent = re.sub(
                r"\[\d{4}\]\s*[-_]?|\(\d{4}\)", "", parent_name
            ).strip()
            if clean_parent:
                album = clean_parent

        # If grandparent is 'Albums', then great-grandparent is artist
        if len(raw_path.parts) > 3 and raw_path.parts[-3].lower() == "albums":
            artist_candidate = raw_path.parts[-4].strip()
            if artist_candidate and artist == "Unknown Artist":
                artist = artist_candidate

    return {
        "artist": artist,
        "title": title,
        "album": album,
        "year": year,
    }


def extract_audio_metadata(
    audio_path: str, default_tempo: float = 120.0
) -> SongMetadata:
    """Extract structured SongMetadata from audio file tags or path heuristics.

    Parameters
    ----------
    audio_path : str
        Absolute or relative path to the audio file.
    default_tempo : float, optional
        Fallback tempo in BPM if not detectable (default 120.0).

    Returns
    -------
    SongMetadata
        Canonical Pydantic model with title, artist, album, year, and tempo.
    """
    path_str = os.path.abspath(audio_path)
    fallback = parse_filename_and_path(audio_path)

    artist = fallback["artist"]
    title = fallback["title"]
    album = fallback["album"]
    year = fallback["year"]
    tempo = default_tempo

    # 1. Attempt PyAV container metadata extraction
    if av is not None:
        try:
            container = av.open(path_str)
            try:
                meta = container.metadata or {}

                if meta.get("artist"):
                    artist = str(meta["artist"]).strip()
                elif meta.get("album_artist"):
                    artist = str(meta["album_artist"]).strip()

                if meta.get("title"):
                    title = str(meta["title"]).strip()

                if meta.get("album"):
                    album = str(meta["album"]).strip()

                date_str = str(meta.get("date") or meta.get("year") or "").strip()
                if date_str:
                    date_match = re.search(r"\b(19\d\d|20\d\d)\b", date_str)
                    if date_match:
                        parsed_year = int(date_match.group(1))
                        if 1900 <= parsed_year <= 2100:
                            year = parsed_year
            finally:
                container.close()
        except Exception as e:
            logger.debug(
                "PyAV metadata extraction skipped or failed for %s: %s", path_str, e
            )

    # 2. Ensure year and tempo are valid constraints
    valid_year = max(1900, min(2100, year))
    valid_tempo = max(20.0, tempo)

    return SongMetadata(
        title=title or "Unknown Title",
        artist=artist or "Unknown Artist",
        album=album or "Unknown Album",
        year=valid_year,
        tempo=valid_tempo,
    )
