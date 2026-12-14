"""Rich FeedPak manifest metadata resolution from CLI overrides and local catalogs."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

_YT_ID_RE = re.compile(r"\[([A-Za-z0-9_-]{11})\]")
_LEADING_TRACK_RE = re.compile(r"^0*(\d{1,3})\s*[-._]\s*")
_PLACEHOLDER_ALBUMS = {"", "tart lead chart", "unknown album"}

_KNOWN_ARTIST_GENRES: dict[str, list[str]] = {
    "the black keys": ["Blues Rock", "Garage Rock"],
    "jack white": ["Garage Rock", "Blues Rock"],
    "the arcs": ["Psychedelic Rock", "Garage Rock"],
    "r.l. burnside": ["Hill Country Blues", "Blues"],
    "junior kimbrough": ["Hill Country Blues", "Blues"],
    "ranie burnette": ["Hill Country Blues", "Blues"],
    "justice der": ["Lo-Fi", "Guitar Instrumental"],
    "fifi bisnar": ["Guitar Loop", "Indie"],
    "fkj": ["Electronic", "Nu-Jazz"],
    "marc rebillet": ["Electronic", "Funk"],
    "tom misch": ["Neo-Soul", "Jazz"],
}


def _strip_artist_prefix(playlist_title: str, artist: str) -> str:
    cleaned = playlist_title.strip()
    if not cleaned:
        return ""
    if artist and cleaned.lower().startswith(artist.lower()):
        tail = cleaned[len(artist) :].lstrip(" -–—:'\"")
        tail = re.sub(r"\s+album$", "", tail, flags=re.IGNORECASE).strip("'\" ")
        if tail:
            return tail
    return cleaned


def _parse_year(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value if 1900 <= value <= 2100 else None
    if isinstance(value, str):
        m = re.search(r"(19\d{2}|20\d{2})", value)
        if m:
            year = int(m.group(1))
            if 1900 <= year <= 2100:
                return year
    return None


def _load_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def resolve_rich_song_metadata(
    audio_path: Path,
    *,
    title: str,
    artist: str,
    album: str | None = None,
    year: int | None = None,
    track: int | None = None,
    disc: int | None = None,
    genres: list[str] | None = None,
    authors: list[dict[str, str]] | None = None,
    mbid: str | None = None,
    isrc: str | None = None,
) -> dict[str, Any]:
    """Resolve rich FeedPak manifest metadata from explicit overrides and local catalogs."""
    resolved_album = (album or "").strip() or None
    resolved_year = _parse_year(year)
    resolved_track = int(track) if isinstance(track, int) and track >= 1 else None
    resolved_disc = int(disc) if isinstance(disc, int) and disc >= 1 else None
    resolved_genres = [g.strip() for g in (genres or []) if g and g.strip()]
    resolved_authors = [
        {
            "name": str(a["name"]).strip(),
            **({"role": str(a["role"]).strip()} if a.get("role") else {}),
        }
        for a in (authors or [])
        if isinstance(a, dict) and str(a.get("name") or "").strip()
    ]

    yt_match = _YT_ID_RE.search(audio_path.name)
    vid = yt_match.group(1) if yt_match else None

    if resolved_track is None:
        tm = _LEADING_TRACK_RE.match(audio_path.stem)
        if tm:
            num = int(tm.group(1))
            if 1 <= num <= 999:
                resolved_track = num

    search_roots: list[Path] = [audio_path.parent]
    if audio_path.parent.parent != audio_path.parent:
        search_roots.append(audio_path.parent.parent)
    if audio_path.parent.parent.parent != audio_path.parent.parent:
        search_roots.append(audio_path.parent.parent.parent)

    for root in search_roots:
        concert = _load_json_safe(root / "concert_manifest.json")
        if concert:
            if resolved_album is None and isinstance(concert.get("album"), str):
                resolved_album = concert["album"].strip() or None
            if resolved_year is None:
                resolved_year = _parse_year(concert.get("year"))
            if resolved_track is None:
                for tr in concert.get("tracks") or []:
                    if not isinstance(tr, dict):
                        continue
                    tr_title = str(tr.get("title") or "").strip().lower()
                    if tr_title and tr_title in title.lower():
                        idx = tr.get("index")
                        if isinstance(idx, int) and idx >= 1:
                            resolved_track = idx
                            break

        mf = _load_json_safe(root / "manifest.json")
        if mf:
            pl_title = str(mf.get("playlist_title") or "").strip()
            if resolved_album is None and pl_title:
                resolved_album = _strip_artist_prefix(pl_title, artist) or None
            if resolved_track is None and vid:
                for tr in mf.get("tracks") or []:
                    if isinstance(tr, dict) and tr.get("id") == vid:
                        idx = tr.get("index")
                        if isinstance(idx, int) and idx >= 1:
                            resolved_track = idx
                        break

        info_candidates: list[Path] = []
        if vid:
            info_candidates.extend(
                [root / f"{vid}.info.json", root / "meta" / f"{vid}.info.json"]
            )
        else:
            info_candidates.extend(sorted(root.glob("*.info.json"))[:1])
        for info_path in info_candidates:
            info = _load_json_safe(info_path)
            if not info:
                continue
            if resolved_album is None:
                cand_album = str(info.get("album") or "").strip()
                if not cand_album:
                    uploader = str(info.get("uploader") or "").strip()
                    if uploader and uploader.lower() != artist.lower():
                        cand_album = f"{uploader} Sessions"
                    elif uploader:
                        cand_album = f"{uploader} Covers"
                if cand_album:
                    resolved_album = cand_album
            if resolved_year is None:
                resolved_year = _parse_year(
                    info.get("release_year")
                    or info.get("release_date")
                    or info.get("upload_date")
                )
            if resolved_track is None and isinstance(info.get("track_number"), int):
                if info["track_number"] >= 1:
                    resolved_track = info["track_number"]
            if not resolved_genres:
                raw_cats = info.get("categories") or []
                non_musical_cats = {
                    "music",
                    "people & blogs",
                    "entertainment",
                    "education",
                    "film & animation",
                    "howto & style",
                    "gaming",
                    "science & technology",
                    "news & politics",
                }
                if isinstance(raw_cats, list):
                    for cat in raw_cats:
                        if (
                            isinstance(cat, str)
                            and cat.strip()
                            and cat.strip().lower() not in non_musical_cats
                        ):
                            resolved_genres.append(cat.strip())
                            break

    if resolved_album is None:
        folder_name = audio_path.parent.name.strip()
        if folder_name and folder_name.lower() not in {
            "audio",
            "covers",
            "originals",
            "songs",
            "segments",
            "refreshed-sources",
            "scratch",
            "output",
            artist.lower(),
            "music to chart",
        }:
            resolved_album = folder_name

    if not resolved_genres:
        resolved_genres = list(_KNOWN_ARTIST_GENRES.get(artist.strip().lower(), []))

    if not resolved_authors:
        resolved_authors = [
            {"name": "FeedBack Chart Pipeline", "role": "transcription"}
        ]

    out: dict[str, Any] = {}
    if resolved_album and resolved_album.lower() not in _PLACEHOLDER_ALBUMS:
        out["album"] = resolved_album
    if resolved_year is not None:
        out["year"] = resolved_year
    if resolved_track is not None:
        out["track"] = resolved_track
    if resolved_disc is not None:
        out["disc"] = resolved_disc
    if resolved_genres:
        out["genres"] = resolved_genres
    if resolved_authors:
        out["authors"] = resolved_authors
    if mbid and mbid.strip():
        out["mbid"] = mbid.strip()
    if isrc and isrc.strip():
        out["isrc"] = isrc.strip()
    return out
