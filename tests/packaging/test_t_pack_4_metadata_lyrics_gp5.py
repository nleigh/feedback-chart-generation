"""Tests for T-PACK-4 centOffset, metadata/art, and GP5 helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from src.audio.media_metadata import (
    clean_media_artist_title,
    create_square_cover_png,
    repair_mojibake_and_invisibles,
)
from src.formatting.gp5_exporter import cp1252_safe
from src.ml.guitar_acoustics import estimate_concert_pitch_cents


class TestTPack4MetadataCentOffsetGp5:
    """Verify T-PACK-4 concert-pitch cents, cover PNG, and GP5 safety."""

    def test_estimate_concert_pitch_cents_threshold_30(self) -> None:
        sr = 22050
        t = np.arange(int(2.0 * sr), dtype=np.float32) / float(sr)
        # A=431 Hz (~ -35.8 cents): should apply TuningPitch != 440
        f_flat = 431.0
        sig_flat = (
            0.5 * np.sin(2.0 * np.pi * f_flat * t)
            + 0.2 * np.sin(2.0 * np.pi * 2.0 * f_flat * t)
        ).astype(np.float32)
        res_flat = estimate_concert_pitch_cents(sig_flat, sr)
        assert -40.0 <= res_flat["cents"] <= -31.0
        assert res_flat["applied_cent_offset"] <= -30.0
        assert 429.0 <= res_flat["tuning_pitch_hz"] <= 433.0

        # A=437 Hz (~ -11.8 cents): below 30-cent threshold -> keep 440.0 Hz
        f_near = 437.0
        sig_near = (0.5 * np.sin(2.0 * np.pi * f_near * t)).astype(np.float32)
        res_near = estimate_concert_pitch_cents(sig_near, sr)
        assert res_near["applied_cent_offset"] == 0.0
        assert res_near["tuning_pitch_hz"] == 440.0

    def test_media_tag_cleanup_mojibake_gp5_cp1252_and_cover_png(
        self, tmp_path: Path
    ) -> None:
        assert repair_mojibake_and_invisibles("\ufeffEdiciÃ³n\u200b") == "Edición"
        art, tit = clean_media_artist_title(
            "LosPlanetasVEVO",
            "LosPlanetas - Segundo Premio (Official Video) [dQw4w9WgXcQ]",
        )
        assert art == "LosPlanetas"
        assert tit == "Segundo Premio"

        # Polish + Japanese characters safely transliterated for GP5 cp1252
        safe_gp = cp1252_safe("Łódź 東京")
        assert safe_gp.encode("cp1252")

        cover_path, src = create_square_cover_png(
            tmp_path / "cover.png", artist=art, title=tit
        )
        assert src == "generated"
        with Image.open(cover_path) as im:
            assert im.size == (512, 512)
