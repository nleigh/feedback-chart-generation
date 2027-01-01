"""Exercise Stem Fission routing without loading GPU models."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from src.audio import stem_fission_runner as runner
from src.audio import stem_fission_worker as worker
from src.pipeline.contracts import AudioInput, StemBundle
from src.pipeline.preset_loader import load_preset
from src.pipeline.registry import default_registry
from src.pipeline.stages.separation import RoformerSeparator


def test_cli_and_segment_reuse_follow_explicit_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.pipeline import chart_long_audio_cli as long_cli
    from src.pipeline import chart_song_cli, song_workflow
    from src.pipeline.registry import current_pipeline

    monkeypatch.setattr(long_cli, "_recipe_identity", lambda _: {"source": "same"})
    monkeypatch.setattr(runner, "verified_identity", lambda: {"runtime": "new"})
    assert long_cli._chart_identity((), "auto") == {"source": "same"}
    assert long_cli._chart_identity((), "stem_fission") == {
        "source": "same",
        "stem_fission": {"runtime": "new"},
    }
    child = long_cli.build_chart_song_command(
        Path("segment.wav"),
        part_work_dir=tmp_path,
        title="Track",
        artist="Artist",
        separator="stem_fission",
    )
    assert child[child.index("--separator") + 1] == "stem_fission"
    selected: list[str | None] = []

    def chart(*args: object, **kwargs: object) -> dict[str, object]:
        config, _ = current_pipeline()
        selected.append(config.separator)
        return {}

    monkeypatch.setattr(song_workflow, "chart_song", chart)
    chart_song_cli.main(["segment.wav", "--separator", "stem_fission"])
    assert selected == ["stem_fission"]


def test_worker_preflight_reports_unusable_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import Mock

    monkeypatch.setattr(runner, "available", lambda: True)
    monkeypatch.setattr(runner, "verified_identity", lambda: {})
    probe = Mock()
    monkeypatch.setattr(runner.subprocess, "run", probe)
    assert runner.preflight_problems() == []
    assert probe.call_args.args[0][-1] == "--check-runtime"
    probe.side_effect = runner.subprocess.TimeoutExpired("worker", 30)
    assert any("CUDA" in issue for issue in runner.preflight_problems())


def test_hybrid_preserves_guitar_and_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mix = tmp_path / "mix.wav"
    audio = AudioInput(mix, mix, 44100, 2.0)
    base = {key: tmp_path / key for key in (*runner.STEMS, "guitar", "piano")}
    fused = tmp_path / "roformer_guitar_fused.wav"
    bundle = StemBundle(audio, fused, base, "bs_roformer")
    monkeypatch.setattr(RoformerSeparator, "separate", lambda *_: bundle)
    raw = {key: tmp_path / "new" / key for key in runner.STEMS}
    monkeypatch.setattr(runner, "separate", lambda *_: raw)
    recipe = load_preset(separator="stem_fission")
    assert recipe.pipeline_config().separator == "stem_fission"
    assert load_preset().pipeline_config().separator is None
    plugin = default_registry().resolve("separator", "stem_fission")
    result = plugin.separate(audio, tmp_path)
    assert result.guitar == fused
    assert result.backend == "stem_fission"
    for key in ("other", "guitar", "piano"):
        assert result.stems[key] == base[key]
    for key in ("bass", "drums", "vocals"):
        assert result.stems[key] == raw[key]


def test_checkpoint_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "resolve_models_dir", lambda: tmp_path)
    monkeypatch.setattr(runner, "_python", lambda: Path(__file__))
    assert not runner.available()
    for path in runner._weights():
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        runner.separate(tmp_path / "mix.wav", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_hybrid_rejects_missing_roformer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mix = tmp_path / "mix.wav"
    audio = AudioInput(mix, mix, 44100, 2.0)
    monkeypatch.setattr(
        RoformerSeparator, "separate", lambda *_: StemBundle(audio, mix)
    )
    plugin = default_registry().resolve("separator", "stem_fission")
    with pytest.raises(RuntimeError, match="BS-Roformer"):
        plugin.separate(audio, tmp_path)


def test_worker_keeps_stereo_and_rejects_misalignment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock

    mix = tmp_path / "mix.wav"
    samples = np.array([[0.0, 0.75], [-0.25, -0.5]], dtype="float32")
    sf.write(mix, samples, 48000, subtype="FLOAT")
    separator = Mock()
    torch = Mock()
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(
        sys.modules, "stem_fission", SimpleNamespace(StemSeparator=separator)
    )
    tensor = Mock()
    tensor.cpu.return_value.numpy.return_value = samples.T
    model = separator.from_pretrained.return_value
    model.separate.return_value = dict.fromkeys(runner.STEMS, tensor)
    worker.run(mix, tmp_path, tmp_path)
    separator.from_pretrained.assert_called_once_with(
        "v1-Large",
        quality="highest",
        device="cuda",
        dtype=torch.float32,
        weights_dir=tmp_path,
    )
    np.testing.assert_array_equal(torch.from_numpy.call_args.args[0], samples.T)
    for stem in runner.STEMS:
        data, rate = sf.read(tmp_path / f"{stem}.wav")
        assert rate == 48000
        np.testing.assert_array_equal(data, samples)
    tensor.cpu.return_value.numpy.return_value = samples.T[:, :-1]
    with pytest.raises(ValueError, match="Invalid Stem Fission output"):
        worker.run(mix, tmp_path, tmp_path)


def test_worker_rejects_long_input_before_loading_model(tmp_path: Path) -> None:
    mix = tmp_path / "mix.wav"
    sf.write(mix, np.zeros(6010), 10)
    with pytest.raises(ValueError, match="chart-long"):
        worker.run(mix, tmp_path, tmp_path)


def test_verified_reuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mix = tmp_path / "mix.wav"
    mix.write_bytes(b"mix")
    output = tmp_path / "stems"
    identity = {"version": 1}
    monkeypatch.setattr(runner, "verified_identity", lambda: identity)
    calls = []

    def infer(args: list[str], *, check: bool) -> None:
        assert check
        calls.append(args)
        for name in runner.STEMS:
            (Path(args[4]) / f"{name}.wav").write_bytes(name.encode())

    monkeypatch.setattr(runner.subprocess, "run", infer)
    paths = runner.separate(mix, output)
    assert runner.separate(mix, output) == paths
    assert len(calls) == 1
    paths["vocals"].write_bytes(b"changed")
    runner.separate(mix, output)
    assert paths["vocals"].read_bytes() == b"vocals"
    mix.write_bytes(b"different mix")
    runner.separate(mix, output)
    identity["version"] = 2
    runner.separate(mix, output)
    assert len(calls) == 4
    with pytest.raises(ValueError, match="overwrite"):
        runner.separate(paths["bass"], output)


def test_partial_failure_preserves_existing_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mix = tmp_path / "mix.wav"
    mix.write_bytes(b"mix")
    previous = tmp_path / "vocals.wav"
    previous.write_bytes(b"original")
    monkeypatch.setattr(runner, "verified_identity", lambda: {})

    def partial(args: list[str], *, check: bool) -> None:
        (Path(args[4]) / "vocals.wav").write_bytes(b"incomplete")

    monkeypatch.setattr(runner.subprocess, "run", partial)
    with pytest.raises(FileNotFoundError):
        runner.separate(mix, tmp_path)
    assert previous.read_bytes() == b"original"


def test_changed_worker_identity_prevents_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mix = tmp_path / "mix.wav"
    mix.write_bytes(b"audio")
    identities = iter([{"runtime": "original"}, {"runtime": "changed"}])
    monkeypatch.setattr(runner, "verified_identity", lambda: next(identities))

    def infer(args: list[str], *, check: bool) -> None:
        for name in runner.STEMS:
            (Path(args[4]) / f"{name}.wav").write_bytes(name.encode())

    monkeypatch.setattr(runner.subprocess, "run", infer)
    with pytest.raises(ValueError, match="separator changed"):
        runner.separate(mix, tmp_path)
    assert not (tmp_path / "vocals.wav").exists()
    assert not (tmp_path / "stem_fission.json").exists()


def test_roformer_comparison(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.audio import multimodal_stem_fusion

    mix = tmp_path / "mix.wav"
    stems = {key: tmp_path / f"{key}.wav" for key in ("bass", "other")}
    for path, frame in [
        (mix, [0.3, 0.1]),
        (stems["bass"], [0.75, -0.5]),
        (stems["other"], [0.75, 0.25]),
    ]:
        sf.write(path, np.array([frame]), 44100, subtype="FLOAT")
    monkeypatch.setattr(runner, "separate", lambda *_: stems)
    sources: dict[str, Path] = {}

    def split(source: Path, dest: Path) -> tuple[Path, dict[str, object]]:
        sources[dest.name] = source
        return dest / "guitar.wav", {"stems_map": {"piano": dest / "piano.wav"}}

    monkeypatch.setattr(
        multimodal_stem_fusion, "separate_guitar_stem_with_roformer_if_available", split
    )
    result = runner.compare_roformer(mix, tmp_path)
    assert sources["direct"] == mix
    assert sources["other"] == stems["other"]
    assert set(result) == {"direct", "other", "bass_other"}
    data, rate = sf.read(sources["bass_other"])
    assert rate == 44100
    np.testing.assert_array_equal(data, [[1.5, -0.25]])
    sf.write(stems["bass"], data, 48000, subtype="FLOAT")
    with pytest.raises(ValueError, match="aligned"):
        runner.compare_roformer(mix, tmp_path)
