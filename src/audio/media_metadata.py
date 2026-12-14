"""Audio tag cleanup, mutagen embedded metadata/art extraction, and 512x512 cover generator."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_INVISIBLES_RE = re.compile(
    r"[\ufeff\u200b-\u200f\u202a-\u202e\u2060-\u2064\x00-\x08\x0b\x0c\x0e-\x1f\x7f]"
)
_MEDIA_SUFFIX_RE = re.compile(
    r"\s*[\(\[](?:official\s+)?(?:music\s+)?(?:video\s?clip|videoclip|video|lyric video|"
    r"visuali[sz]er|audio|lyrics?|hd|hq|4k|mp3[_ -]?\d{2,3}k?)[\)\]]",
    re.IGNORECASE,
)
_MEDIA_ID_RE = re.compile(r"\s*\[[A-Za-z0-9_-]{11}\]$")
_CHANNEL_SUFFIX_RE = re.compile(
    r"\s*(?:VEVO|-\s*Topic|(?:official\s*)?channel|official(?:\s+music)?)$",
    re.IGNORECASE,
)


def repair_mojibake_and_invisibles(text: str) -> str:
    """Strip BOM/zero-width characters and repair cp1252-decoded UTF-8 mojibake."""
    cleaned = _INVISIBLES_RE.sub("", text or "").strip()
    if cleaned and any(tok in cleaned for tok in ("Ã", "Â", "â€")):
        for enc in ("cp1252", "latin-1"):
            try:
                return cleaned.encode(enc, errors="strict").decode("utf-8")
            except (UnicodeEncodeError, UnicodeDecodeError):
                continue
    return cleaned


def clean_media_artist_title(
    artist: str,
    title: str,
    *,
    filename_stem: str = "",
) -> tuple[str, str]:
    """Clean channel suffixes, media tags, bracketed IDs, and duplicated artist prefixes."""
    art = repair_mojibake_and_invisibles(artist)
    tit = repair_mojibake_and_invisibles(title)
    art = _CHANNEL_SUFFIX_RE.sub("", art).strip()
    tit = _MEDIA_SUFFIX_RE.sub("", tit).strip()
    tit = _MEDIA_ID_RE.sub("", tit).strip()
    tit = re.sub(
        r"\s+(?:official\s+(?:music\s+|lyric\s+)?video|official\s+audio|lyric\s+video)$",
        "",
        tit,
        flags=re.IGNORECASE,
    ).strip()

    if art and tit:
        pattern = r"\s*".join(re.escape(tok) for tok in art.split())
        match = re.match(
            r"^\s*" + pattern + r"\s*[-:|–—]\s*(?=\S)", tit, flags=re.IGNORECASE
        )
        if match and len(tit) > match.end():
            tit = tit[match.end() :].strip()

    if len(tit) > 2 and tit[0] in "\"“'‘«" and tit[-1] in "\"”'’»":
        tit = tit[1:-1].strip()

    if (not art or not tit) and filename_stem:
        stem = re.sub(r"\s+[–—]\s+", " - ", filename_stem.replace("_", " ")).strip()
        if " - " in stem:
            parts = [p.strip() for p in stem.split(" - ")]
            if not art:
                art = re.sub(r"^\d{1,3}[ .-]+", "", parts[0]).strip()
            if not tit:
                tit = _MEDIA_ID_RE.sub("", _MEDIA_SUFFIX_RE.sub("", parts[-1])).strip()
    return art or "Unknown Artist", tit or (filename_stem or "Untitled")


def extract_audio_metadata(audio_path: Path | str) -> dict[str, Any]:
    """Read artist, title, album, year, and embedded cover art bytes (via mutagen if installed)."""
    path = Path(audio_path)
    meta: dict[str, Any] = {
        "artist": "",
        "title": "",
        "album": "",
        "year": None,
        "cover_bytes": None,
    }
    try:
        import mutagen

        easy = mutagen.File(str(path), easy=True)
        if easy and easy.tags:
            for key in ("artist", "albumartist", "title", "album", "date"):
                vals = easy.tags.get(key) or []
                joined = " / ".join(str(v).strip() for v in vals if str(v).strip())
                if joined:
                    meta[key] = repair_mojibake_and_invisibles(joined)
            if not meta["artist"] and meta.get("albumartist"):
                meta["artist"] = str(meta["albumartist"])
            year_match = re.search(r"(19|20)\d\d", str(meta.get("date", "")))
            if year_match:
                meta["year"] = int(year_match.group(0))

        raw_file = mutagen.File(str(path))
        if raw_file is not None:
            tags = getattr(raw_file, "tags", None)
            if tags is not None:
                for k in tags.keys():
                    if str(k).startswith("APIC"):
                        meta["cover_bytes"] = bytes(tags[k].data)
                        break
                if meta["cover_bytes"] is None and "covr" in tags:
                    meta["cover_bytes"] = bytes(tags["covr"][0])
            if meta["cover_bytes"] is None and getattr(raw_file, "pictures", None):
                meta["cover_bytes"] = bytes(raw_file.pictures[0].data)
    except Exception:
        pass

    artist, title = clean_media_artist_title(
        str(meta["artist"]), str(meta["title"]), filename_stem=path.stem
    )
    meta["artist"] = artist
    meta["title"] = title
    return meta


def create_square_cover_png(
    dest_path: Path | str,
    *,
    artist: str,
    title: str,
    image_bytes: bytes | None = None,
) -> tuple[Path, str]:
    """Create a 512x512 PNG cover from embedded image bytes or a deterministic gradient card."""
    out = Path(dest_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img: Image.Image | None = None
    source = "generated"

    resolved_bytes = image_bytes

    if resolved_bytes:
        try:
            img = Image.open(io.BytesIO(resolved_bytes)).convert("RGB")
            w, h = img.size
            side = min(w, h)
            img = img.crop(
                ((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2)
            ).resize((512, 512))
            if source == "generated":
                source = "embedded_or_downloaded"
        except Exception:
            img = None
            source = "generated"

    if img is None:
        seed = sum(ord(ch) for ch in f"{artist}{title}")
        c1 = np.array([40 + seed % 80, 30 + (seed // 7) % 60, 70 + (seed // 13) % 100])
        c2 = c1[::-1] // 2
        ramp = np.linspace(0.0, 1.0, 512)[:, None, None]
        canvas = np.repeat(
            (c1 * (1.0 - ramp) + c2 * ramp).astype(np.uint8), 512, axis=1
        )
        img = Image.fromarray(canvas)
        draw = ImageDraw.Draw(img)
        font_lg = ImageFont.load_default()
        font_sm = ImageFont.load_default()
        for text, y_pos, fnt in ((title, 210, font_lg), (artist, 260, font_sm)):
            short = text if len(text) <= 28 else text[:27] + "..."
            tw = draw.textlength(short, font=fnt)
            draw.text(
                ((512.0 - tw) / 2.0, y_pos), short, fill=(240, 240, 240), font=fnt
            )

    img.save(str(out), "PNG")
    return out, source
