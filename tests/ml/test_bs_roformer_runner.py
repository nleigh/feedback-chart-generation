from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from src.ml import bs_roformer_runner as runner
from src.pipeline.stem_cache import file_digest


def _adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> runner.BSRoformerAdapter:
    monkeypatch.setattr(runner, "_runtime_receipt", lambda: {"inference_double": True})
    weights = tmp_path / "weights.ckpt"
    config = tmp_path / "config.yaml"
    weights.write_bytes(b"test weights, not a trained model")
    config.write_text("test configuration")
    monkeypatch.setattr(runner, "SW_CHECKPOINT_SHA256", file_digest(weights))
    monkeypatch.setattr(runner, "SW_CONFIG_SHA256", file_digest(config))
    usage = tmp_path / "usage.json"
    usage.write_text(
        json.dumps(
            {
                "schema": "checkpoint-usage-v1",
                "checkpoint_sha256": file_digest(weights),
                "decision": "approved",
                "allowed_uses": ["local_research"],
                "reviewer": "unit test fixture",
                "evidence_url": "fixture://terms",
                "terms": "synthetic test bytes only",
            }
        )
    )
    return runner.BSRoformerAdapter(
        checkpoint_path=weights,
        config_path=config,
        usage_receipt_path=usage,
        output_dir=tmp_path / "runs",
    )


class TestBSRoformerAdapter:
    """Test real audio conversion and lifecycle with controlled inference."""

    @pytest.mark.parametrize("rate,channels", [(44100, 2), (48000, 1), (22050, 2)])
    def test_convert_named_outputs_backing_receipt_and_release(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rate: int, channels: int
    ) -> None:
        adapter = _adapter(tmp_path, monkeypatch)
        source = tmp_path / "input.wav"
        sf.write(source, np.full((rate // 100, channels), 0.2), rate, subtype="FLOAT")
        events = []

        class Session:
            def load(self) -> None:
                events.append("load")

            def infer(
                self, input_dir: str, *, store_dir: Path, output_format: str
            ) -> SimpleNamespace:
                staged = Path(input_dir) / "input.wav"
                audio, sr = sf.read(staged, always_2d=True)
                expected = ((rate // 100) * 44100 + rate - 1) // rate
                assert sr == 44100 and audio.shape == (expected, 2)
                assert output_format == "wav_float32"
                outputs = []
                for name in reversed(sorted(runner.SOURCES | {"instrumental"})):
                    path = store_dir / f"input_{name}.wav"
                    value = 100 if name in {"guitar", "instrumental"} else 0.1
                    samples = np.full_like(audio, value)
                    if name == "guitar":
                        samples[: len(samples) // 2] *= -1
                    sf.write(path, samples, sr, subtype="FLOAT")
                    outputs.append(
                        {
                            "input_path": str(staged),
                            "output_id": name,
                            "output_path": str(path),
                        }
                    )
                events.append("infer")
                return SimpleNamespace(as_dict=lambda: {"outputs": outputs})

            def release(self) -> None:
                events.append("release")

        def factory(**kwargs: object) -> Session:
            assert kwargs["model_path"] == adapter.checkpoint
            assert kwargs["config_path"] == adapter.config
            assert kwargs["device"] == "cpu"
            return Session()

        monkeypatch.setattr(runner, "_session", factory)
        stems = adapter.separate(str(source))
        assert events == ["load", "infer", "release"]
        assert set(stems) == runner.SOURCES | {"backing"}
        backing, _ = sf.read(stems["backing"])
        assert np.max(backing) == pytest.approx(10 ** (-1 / 20))
        assert adapter.last_receipt["input_sha256"] == file_digest(source)
        assert not adapter.last_receipt["production_qualified"]
        assert (Path(stems["guitar"]).parent / "receipt.json").exists()
        assert not list(adapter.output_dir.glob("*/input-*"))
        adapter.release()
        assert events[-1] == "release" and events.count("release") == 1

    @pytest.mark.parametrize(
        "fault", ["weights", "config", "unknown_terms", "wrong_terms", "missing_terms"]
    )
    def test_rejects_before_loading(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
    ) -> None:
        adapter = _adapter(tmp_path, monkeypatch)
        if fault == "weights":
            adapter.checkpoint.write_bytes(b"different")
        elif fault == "config":
            adapter.config.write_text("different")
        elif fault == "missing_terms":
            adapter.usage_receipt.unlink()
        else:
            usage = json.loads(adapter.usage_receipt.read_text())
            usage["decision" if fault == "unknown_terms" else "checkpoint_sha256"] = (
                "unknown"
            )
            adapter.usage_receipt.write_text(json.dumps(usage))
        monkeypatch.setattr(
            runner, "_session", lambda **kw: pytest.fail("Loaded before admission")
        )
        with pytest.raises((ValueError, FileNotFoundError)):
            adapter.separate(str(tmp_path / "not-read.wav"))
        assert adapter.last_receipt is None

    @pytest.mark.parametrize(
        "fault", ["load", "missing", "escape", "nonfinite", "changed_artifact"]
    )
    def test_failure_releases_and_does_not_write_receipt(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
    ) -> None:
        adapter = _adapter(tmp_path, monkeypatch)
        source = tmp_path / "input.wav"
        sf.write(source, np.zeros((441, 2)), 44100)
        released = []

        def load() -> None:
            if fault == "load":
                raise RuntimeError("load failed")

        def infer(input_dir: str, **kwargs: object) -> SimpleNamespace:
            outputs = []
            for name in runner.SOURCES:
                if fault == "missing" and name == "guitar":
                    continue
                path = Path(kwargs["store_dir"]) / f"{name}.wav"
                audio = np.zeros((441, 2))
                if fault == "nonfinite":
                    audio[0] = np.nan
                sf.write(path, audio, 44100, subtype="FLOAT")
                outputs.append(
                    {
                        "input_path": str(Path(input_dir) / "input.wav"),
                        "output_id": name,
                        "output_path": str(source if fault == "escape" else path),
                    }
                )
            if fault == "changed_artifact":
                adapter.config.write_text("changed during inference")
            return SimpleNamespace(as_dict=lambda: {"outputs": outputs})

        monkeypatch.setattr(
            runner,
            "_session",
            lambda **kw: SimpleNamespace(
                load=load, infer=infer, release=lambda: released.append(True)
            ),
        )
        with pytest.raises((RuntimeError, ValueError)):
            adapter.separate(str(source))
        assert released == [True]
        assert adapter.last_receipt is None
        assert not list(adapter.output_dir.glob("*/receipt.json"))
