"""T-R26-4 frozen MuScriptor Layer-19 tap, stitching, cache, and fusion hooks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from torch import nn
from torch.nn import ModuleList

from src.ml.muscriptor_transcriber import (
    MUSCRIPTOR_TAP_LAYER_INDEX,
    assert_isolated_training_source,
    capture_encoder_block_features,
    extract_muscriptor_layer19_features,
    project_muscriptor_latents,
    resolve_encoder_block,
    stitch_muscriptor_windows,
)
from src.ml.tart_audiofret import (
    AudioFeatureConfig,
    AudioFeatureExtractor,
)
from src.ml.temporal_technique_head import (
    TemporalGuitarTechniqueHead,
    fit_temporal_technique_head,
    load_temporal_technique_head,
    save_temporal_technique_head,
    select_muscriptor_latent_window,
)

SAMPLE_RATE = 16000
FRAME_RATE = 100
HOP = SAMPLE_RATE // FRAME_RATE
FEATURE_DIM = 8
N_BLOCKS = 24


class _MockBlock(nn.Module):
    """Encoder block; only index 18 scales so the tap point is identifiable."""

    def __init__(self, index: int) -> None:
        super().__init__()
        self.index = index
        self.register_buffer("scale", torch.tensor(19.0 if index == 18 else 1.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale


class _MockTransformer(nn.Module):
    def __init__(self, layers: ModuleList) -> None:
        super().__init__()
        self.layers = layers


class _MockEncoder(nn.Module):
    """24-layer mock whose forward maps a chunk to ``(1, T_100hz, FEATURE_DIM)``."""

    def __init__(self) -> None:
        super().__init__()
        self.transformer = _MockTransformer(
            ModuleList(_MockBlock(i) for i in range(N_BLOCKS))
        )
        self.call_count = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.transformer.layers:
            x = block(x)
        return x


def _chunk_forward(model: _MockEncoder, chunk: np.ndarray) -> torch.Tensor:
    """Run one existing mock encoder pass, marking each window with its call index.

    Emits the real encoder's ``n_samples // HOP + 1`` frame convention with
    edge-held boundary frames (encoders never emit exact zero tails).
    """
    n_frames = max(1, chunk.shape[0] // HOP + 1)
    frame_values = np.empty(n_frames, dtype=np.float32)
    for i in range(n_frames):
        segment = chunk[i * HOP : min((i + 1) * HOP, chunk.shape[0])]
        if segment.size:
            frame_values[i] = segment.mean()
        else:
            frame_values[i] = frame_values[i - 1] if i else 0.0
    frames = torch.from_numpy(frame_values) + model.call_count * 10.0
    model.call_count += 1
    x = torch.stack([frames] * FEATURE_DIM, dim=-1)
    return model(x)


def _write_tone(path: Path, seconds: float = 10.4, rate: int = SAMPLE_RATE) -> Path:
    samples = np.full(int(seconds * rate), 0.5, dtype=np.float32)
    sf.write(path, samples, rate)
    return path


class TestResolveEncoderBlock:
    def test_resolves_zero_indexed_block_18(self) -> None:
        model = _MockEncoder()
        block = resolve_encoder_block(model, MUSCRIPTOR_TAP_LAYER_INDEX)
        assert block is model.transformer.layers[18]
        assert block.scale == 19.0

    def test_rejects_out_of_range_and_negative(self) -> None:
        model = _MockEncoder()
        with pytest.raises(ValueError, match="0-indexed"):
            resolve_encoder_block(model, -1)
        with pytest.raises(ValueError, match="outside"):
            resolve_encoder_block(model, 24)

    def test_rejects_model_without_layer_stack(self) -> None:
        with pytest.raises(ValueError, match="transformer.layers"):
            resolve_encoder_block(nn.Linear(2, 2), 0)


class TestHookCapture:
    def test_hook_captures_block_18_not_neighbours(self) -> None:
        model = _MockEncoder()
        chunk = np.full(8000, 0.5, dtype=np.float32)
        captured = capture_encoder_block_features(
            model, lambda: _chunk_forward(model, chunk), MUSCRIPTOR_TAP_LAYER_INDEX
        )
        assert captured.dtype == np.float32
        assert captured.ndim == 2
        assert captured.shape[0] == 8000 // HOP + 1
        assert np.allclose(captured[:, 0], 0.5 * 19.0, atol=1e-4)
        assert not np.allclose(captured[:, 0], 0.5 * 18.0, atol=1e-3)
        assert not np.allclose(captured[:, 0], 0.5 * 20.0, atol=1e-3)

    def test_hooks_removed_after_success(self) -> None:
        model = _MockEncoder()
        chunk = np.full(1600, 0.25, dtype=np.float32)
        capture_encoder_block_features(
            model, lambda: _chunk_forward(model, chunk), MUSCRIPTOR_TAP_LAYER_INDEX
        )
        assert all(len(m._forward_hooks) == 0 for _, m in model.named_modules())

    def test_hooks_removed_after_forward_raises(self) -> None:
        model = _MockEncoder()

        def _boom() -> None:
            raise RuntimeError("encoder crash")

        with pytest.raises(RuntimeError, match="encoder crash"):
            capture_encoder_block_features(model, _boom, MUSCRIPTOR_TAP_LAYER_INDEX)
        assert all(len(m._forward_hooks) == 0 for _, m in model.named_modules())

    def test_missing_capture_raises(self) -> None:
        model = _MockEncoder()
        with pytest.raises(RuntimeError, match="captured nothing"):
            capture_encoder_block_features(model, lambda: None, 18)


class TestWindowStitching:
    def test_overlap_alignment_at_100hz(self) -> None:
        windows = [np.full((501, 2), float(k), dtype=np.float32) for k in range(3)]
        stitched = stitch_muscriptor_windows(
            windows, advance_frames=500, total_frames=1040
        )
        assert stitched.shape == (1040, 2)
        assert stitched[0, 0] == 0.0
        assert stitched[500, 0] == 0.0
        assert stitched[501, 0] == 1.0
        assert stitched[1000, 0] == 1.0
        assert stitched[1001, 0] == 2.0

    def test_stitch_rejects_empty_and_ragged(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            stitch_muscriptor_windows([], advance_frames=500)
        with pytest.raises(ValueError, match="feature dimension"):
            stitch_muscriptor_windows(
                [np.zeros((10, 2)), np.zeros((10, 3))], advance_frames=5
            )


class TestExtractLayer19Features:
    def test_shapes_and_single_pass_per_window(self, tmp_path: Path) -> None:
        audio = _write_tone(tmp_path / "tone.wav", seconds=10.4)
        model = _MockEncoder()
        features = extract_muscriptor_layer19_features(
            audio,
            MUSCRIPTOR_TAP_LAYER_INDEX,
            None,
            model=model,
            forward=lambda chunk: _chunk_forward(model, chunk),
        )
        assert features.dtype == np.float16
        assert features.shape == (1040, FEATURE_DIM)
        assert model.call_count == 3
        assert np.allclose(features[0, 0], 0.5 * 19.0, atol=0.02)

    def test_marker_alignment_across_windows(self, tmp_path: Path) -> None:
        audio = _write_tone(tmp_path / "tone.wav", seconds=10.4)
        model = _MockEncoder()
        features = extract_muscriptor_layer19_features(
            audio,
            MUSCRIPTOR_TAP_LAYER_INDEX,
            None,
            model=model,
            forward=lambda chunk: _chunk_forward(model, chunk),
        ).astype(np.float32)
        assert np.allclose(features[500, 0], 0.5 * 19.0, atol=0.02)
        assert np.allclose(features[501, 0], (0.5 + 10.0) * 19.0, atol=0.5)

    def test_cache_hit_and_sha_invalidation(self, tmp_path: Path) -> None:
        audio = _write_tone(tmp_path / "tone.wav", seconds=0.5)
        cache = tmp_path / "tap.npz"
        model = _MockEncoder()

        def _forward(chunk: np.ndarray) -> torch.Tensor:
            return _chunk_forward(model, chunk)

        first = extract_muscriptor_layer19_features(
            audio, 18, cache, model=model, forward=_forward
        )
        assert cache.is_file()
        calls_after_first = model.call_count
        second = extract_muscriptor_layer19_features(
            audio, 18, cache, model=model, forward=_forward
        )
        assert model.call_count == calls_after_first
        assert np.array_equal(first, second)

        model.transformer.layers[18].scale.fill_(7.0)
        changed = extract_muscriptor_layer19_features(
            audio, 18, cache, model=model, forward=_forward
        )
        assert model.call_count == calls_after_first + 1
        assert not np.array_equal(first, changed)
        calls_after_first = model.call_count
        _write_tone(audio, seconds=0.55)
        third = extract_muscriptor_layer19_features(
            audio, 18, cache, model=model, forward=_forward
        )
        assert model.call_count == calls_after_first + 1
        assert third.shape[0] != first.shape[0]

    def test_cache_invalidated_by_layer_and_projection(self, tmp_path: Path) -> None:
        audio = _write_tone(tmp_path / "tone.wav", seconds=0.5)
        cache = tmp_path / "tap.npz"
        model = _MockEncoder()
        extract_muscriptor_layer19_features(
            audio, 18, cache, model=model, forward=lambda c: _chunk_forward(model, c)
        )
        calls = model.call_count
        extract_muscriptor_layer19_features(
            audio, 17, cache, model=model, forward=lambda c: _chunk_forward(model, c)
        )
        assert model.call_count == calls + 1
        projected = extract_muscriptor_layer19_features(
            audio,
            18,
            cache,
            model=model,
            forward=lambda c: _chunk_forward(model, c),
            project_dim=256,
        )
        assert model.call_count == calls + 2
        assert projected.shape[1] == 256
        with np.load(cache) as stored:
            assert np.asarray(stored["projection"]).shape == (FEATURE_DIM, 256)

    @pytest.mark.parametrize("field", ["features", "projection", "receipt"])
    def test_receipt_rebuilds_modified_output(self, tmp_path: Path, field: str) -> None:
        audio = _write_tone(tmp_path / "tone.wav", seconds=0.5)
        cache = tmp_path / "tap.npz"
        model = _MockEncoder()

        def run() -> np.ndarray:
            return extract_muscriptor_layer19_features(
                audio,
                18,
                cache,
                model=model,
                forward=lambda c: _chunk_forward(model, c),
                project_dim=4,
                model_sha256="a" * 64,
            )

        run()
        with np.load(cache) as stored:
            data = dict(stored)
        if field == "receipt":
            del data[field]
        else:
            data[field][0, 0] += 1
        np.savez(cache, **data)
        repaired = run()
        assert np.array_equal(repaired, run())
        assert model.call_count == 2
        model.transformer.layers[18].scale.fill_(7.0)
        run()
        assert model.call_count == 3

    def test_failed_refresh_preserves_receipt(self, tmp_path: Path) -> None:
        audio = _write_tone(tmp_path / "tone.wav", seconds=0.5)
        cache = tmp_path / "tap.npz"
        model = _MockEncoder()
        extract_muscriptor_layer19_features(
            audio, 18, cache, model=model, forward=lambda c: _chunk_forward(model, c)
        )
        original = cache.read_bytes()

        def change_source(chunk: np.ndarray) -> torch.Tensor:
            _write_tone(audio, seconds=0.6)
            return _chunk_forward(model, chunk)

        with pytest.raises(ValueError, match="inputs changed"):
            extract_muscriptor_layer19_features(
                audio, 18, cache, model=model, forward=change_source, force=True
            )
        assert cache.read_bytes() == original

    def test_force_recomputes(self, tmp_path: Path) -> None:
        audio = _write_tone(tmp_path / "tone.wav", seconds=0.5)
        cache = tmp_path / "tap.npz"
        model = _MockEncoder()
        extract_muscriptor_layer19_features(
            audio, 18, cache, model=model, forward=lambda c: _chunk_forward(model, c)
        )
        calls = model.call_count
        extract_muscriptor_layer19_features(
            audio,
            18,
            cache,
            model=model,
            forward=lambda c: _chunk_forward(model, c),
            force=True,
        )
        assert model.call_count == calls + 1

    def test_respects_explicit_model_sha(self, tmp_path: Path) -> None:
        audio = _write_tone(tmp_path / "tone.wav", seconds=0.5)
        cache = tmp_path / "tap.npz"
        model = _MockEncoder()
        extract_muscriptor_layer19_features(
            audio,
            18,
            cache,
            model=model,
            forward=lambda c: _chunk_forward(model, c),
            model_sha256="weights-A",
        )
        calls = model.call_count
        extract_muscriptor_layer19_features(
            audio,
            18,
            cache,
            model=model,
            forward=lambda c: _chunk_forward(model, c),
            model_sha256="weights-B",
        )
        assert model.call_count == calls + 1

    def test_requires_model_and_forward_together(self, tmp_path: Path) -> None:
        audio = _write_tone(tmp_path / "tone.wav", seconds=0.5)
        model = _MockEncoder()
        with pytest.raises(ValueError, match="both"):
            extract_muscriptor_layer19_features(audio, 18, None, model=model)
        with pytest.raises(RuntimeError, match="in-process"):
            extract_muscriptor_layer19_features(audio, 18, None)

    def test_hooks_removed_after_full_extract(self, tmp_path: Path) -> None:
        audio = _write_tone(tmp_path / "tone.wav", seconds=0.5)
        model = _MockEncoder()
        extract_muscriptor_layer19_features(
            audio, 18, None, model=model, forward=lambda c: _chunk_forward(model, c)
        )
        assert all(len(m._forward_hooks) == 0 for _, m in model.named_modules())


class TestProjection:
    def test_projection_is_deterministic_and_shaped(self) -> None:
        feats = np.random.default_rng(0).standard_normal((37, 64)).astype(np.float16)
        proj_a, matrix_a = project_muscriptor_latents(feats, 256, seed=7)
        proj_b, matrix_b = project_muscriptor_latents(feats, 256, seed=7)
        assert proj_a.shape == (37, 256)
        assert proj_a.dtype == np.float16
        assert matrix_a.shape == (64, 256)
        assert np.array_equal(proj_a, proj_b)
        assert np.array_equal(matrix_a, matrix_b)
        with pytest.raises(ValueError, match="positive"):
            project_muscriptor_latents(feats, 0)


class TestLatentWindowHelper:
    def test_window_pads_and_clamps(self) -> None:
        assert select_muscriptor_latent_window(1.0, 1.5) == (95, 155)
        assert select_muscriptor_latent_window(1.0, 1.5, n_frames=120) == (95, 120)
        assert select_muscriptor_latent_window(0.01, 0.02)[0] == 0
        assert select_muscriptor_latent_window(-0.1, -0.05) == (0, 0)


class TestTechniqueHeadFusion:
    def test_plain_head_architecture_unchanged(self) -> None:
        torch.manual_seed(0)
        head = TemporalGuitarTechniqueHead()
        assert sum(p.numel() for p in head.parameters()) == 135_755
        assert not hasattr(head, "muscriptor_latent_proj")

    def test_fusion_head_projects_and_pools(self) -> None:
        torch.manual_seed(0)
        head = TemporalGuitarTechniqueHead(latent_dim=1024).eval()
        assert isinstance(head.muscriptor_latent_proj, nn.Linear)
        assert head.muscriptor_latent_proj.in_features == 1024
        assert head.muscriptor_latent_proj.out_features == 256
        frames = torch.randn(2, 20, 92)
        mask = torch.ones(2, 20, dtype=torch.bool)
        static = torch.randn(2, 4)
        latents = torch.randn(2, 30, 1024)
        latent_mask = torch.ones(2, 30, dtype=torch.bool)
        latent_mask[1, 10:] = False
        with torch.no_grad():
            logits = head(frames, mask, static, latents, latent_mask)
        assert logits.shape == (2, len(head.classes))
        assert torch.isfinite(logits).all()

    def test_fusion_requires_latents_and_dims(self) -> None:
        torch.manual_seed(0)
        head = TemporalGuitarTechniqueHead(latent_dim=1024).eval()
        plain = TemporalGuitarTechniqueHead().eval()
        frames = torch.randn(1, 12, 92)
        mask = torch.ones(1, 12, dtype=torch.bool)
        static = torch.randn(1, 4)
        with pytest.raises(ValueError, match="requires latents"):
            head(frames, mask, static)
        with pytest.raises(ValueError, match="non-fusion head"):
            plain(frames, mask, static, torch.randn(1, 5, 1024))
        with pytest.raises(ValueError, match=r"\(B, L, 1024\)"):
            head._pool_latents(torch.randn(1, 5, 512), None)

    def test_fusion_checkpoint_round_trip(self, tmp_path: Path) -> None:
        torch.manual_seed(0)
        head = TemporalGuitarTechniqueHead(latent_dim=1024).eval()
        head.thresholds = {name: 0.62 for name in head.classes}
        frames = torch.randn(1, 12, 92)
        mask = torch.ones(1, 12, dtype=torch.bool)
        static = torch.randn(1, 4)
        latents = torch.randn(1, 8, 1024)
        path = save_temporal_technique_head(tmp_path / "fusion.pt", head)
        loaded = load_temporal_technique_head(path)
        assert loaded.latent_dim == 1024
        assert loaded.config_dict()["latent_proj_dim"] == 256
        with torch.no_grad():
            before = head(frames, mask, static, latents)
            after = loaded(frames, mask, static, latents)
        assert torch.allclose(before, after, atol=1e-6)
        assert loaded.thresholds == head.thresholds

    def test_legacy_checkpoint_still_loads(self, tmp_path: Path) -> None:
        torch.manual_seed(0)
        plain = TemporalGuitarTechniqueHead()
        path = save_temporal_technique_head(tmp_path / "plain.pt", plain)
        loaded = load_temporal_technique_head(path)
        assert loaded.latent_dim is None
        assert sum(p.numel() for p in loaded.parameters()) == 135_755

    def test_fit_rejects_full_mix_sources(self) -> None:
        frames = np.zeros((4, 8, 92), dtype=np.float32)
        masks = np.ones((4, 8), dtype=bool)
        statics = np.zeros((4, 4), dtype=np.float32)
        labels = np.zeros((4, 10), dtype=np.float32)
        with pytest.raises(ValueError, match="full-mix"):
            fit_temporal_technique_head(
                frames, masks, statics, labels, source_kind="osu_mania"
            )

    def test_fit_with_latents_builds_fusion_head(self) -> None:
        rng = np.random.default_rng(0)
        frames = rng.standard_normal((12, 8, 92)).astype(np.float32)
        masks = np.ones((12, 8), dtype=bool)
        statics = rng.standard_normal((12, 4)).astype(np.float32)
        labels = np.zeros((12, 10), dtype=np.float32)
        latents = rng.standard_normal((12, 6, 1024)).astype(np.float32)
        head, metrics = fit_temporal_technique_head(
            frames,
            masks,
            statics,
            labels,
            epochs=1,
            latents=latents,
        )
        assert head.latent_dim == 1024
        assert metrics["parameter_count"] > 250_000


class TestAudioFretLatentConditioning:
    def _mel_pitch(self, n: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
        mel = torch.randn(n, 1, 64, 18)
        pitch = torch.tensor([60] * n, dtype=torch.long)
        return mel, pitch

    def test_default_extractor_has_no_latent_branch(self) -> None:
        ext = AudioFeatureExtractor(AudioFeatureConfig())
        assert ext.muscriptor_latent_proj is None
        mel, pitch = self._mel_pitch()
        with torch.no_grad():
            emb = ext(mel, pitch)
        assert emb.shape == (2, 256)

    def test_latent_extractor_shape_and_window(self) -> None:
        config = AudioFeatureConfig(use_muscriptor_latents=True)
        ext = AudioFeatureExtractor(config)
        assert ext.latent_context_frames == 20
        feats = np.arange(100 * 4, dtype=np.float32).reshape(100, 4)
        notes = [{"start": 0.5, "pitch": 60}, {"start": 0.0, "pitch": 62}]
        windows = ext.extract_batch_latents(feats, notes)
        assert windows.shape == (2, 20, 4)
        assert windows[0, 0, 0] == 46 * 4
        assert windows[0, 19, 0] == 65 * 4
        assert windows[1, 0, 0] == 0.0
        assert torch.all(windows[1, :4] == 0.0)
        assert windows[1, 19, 0] == 15 * 4

    def test_capture_preserves_batch_time_dim_when_feature_dim_exceeds_time(
        self,
    ) -> None:
        class _WideLayer(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x

        class _WideModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = torch.nn.ModuleList([_WideLayer() for _ in range(24)])

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                for layer in self.layers:
                    x = layer(x)
                return x

        wide = _WideModel()
        dummy = torch.zeros((1, 501, 1024), dtype=torch.float32)
        captured = capture_encoder_block_features(
            wide, lambda: wide(dummy), layer_index=18
        )
        assert captured.shape == (501, 1024)

    def test_zero_latents_add_projection_bias(self) -> None:
        torch.manual_seed(0)
        ext_on = AudioFeatureExtractor(
            AudioFeatureConfig(use_muscriptor_latents=True)
        ).eval()
        torch.manual_seed(0)
        ext_off = AudioFeatureExtractor(AudioFeatureConfig()).eval()
        mel, pitch = self._mel_pitch()
        with torch.no_grad():
            base = ext_off(mel, pitch)
            biased = ext_on(mel, pitch, latents=torch.zeros(2, 20, 1024))
        expected = base + ext_on.muscriptor_latent_proj.bias
        assert torch.allclose(biased, expected, atol=1e-5)

    def test_contract_errors(self) -> None:
        ext = AudioFeatureExtractor(AudioFeatureConfig(use_muscriptor_latents=True))
        mel, pitch = self._mel_pitch()
        with pytest.raises(ValueError, match="requires projected"):
            ext(mel, pitch)
        plain = AudioFeatureExtractor(AudioFeatureConfig())
        with pytest.raises(ValueError, match="non-latent extractor"):
            plain(mel, pitch, latents=torch.zeros(2, 20, 1024))
        with pytest.raises(ValueError, match="use_muscriptor_latents=False"):
            plain.extract_batch_latents(np.zeros((10, 4)), [{"start": 0.0}])

    def test_guardrail_rejects_full_mix(self) -> None:
        for kind in ("osu_mania", "full_mix", "rhythm_game_chart"):
            with pytest.raises(ValueError, match="negative-transfer"):
                assert_isolated_training_source(kind)
        assert_isolated_training_source("isolated_guitar_stem")
