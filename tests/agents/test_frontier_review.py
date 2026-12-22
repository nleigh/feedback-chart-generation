"""Regression tests for real submissions, session receipts and pending reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import httpx
import pytest

from src.agents.frontier_review import complete_frontier_review
from src.pipeline.stem_cache import file_digest
from src.pipeline import chart_song_cli
from src.pipeline.chart_long_audio_cli import build_chart_song_command
from src.pipeline.qa_status import describe_qa_completion
from tests.package_fixtures import write_package


def _fixture(work: Path, mode: str = "frontier") -> Path:
    chart = work / "chart.feedpak"
    write_package(chart, title="private title")
    status = describe_qa_completion(mode, local_model=None, audit=[])
    status["feedpak_sha256"] = file_digest(chart)
    report = dict(
        feedpak=str(chart),
        qa_completion=status,
        lead_rhythm_separation={
            "attribution": {
                "events": [dict(t=0.1, pitch=43, guitar=-90, fused=-36, other=-36)]
            }
        },
    )
    (work / "chart_report.json").write_text(json.dumps(report))
    return chart


def _response() -> dict[str, Any]:
    return dict(
        verdict="revise",
        findings=[
            dict(time=0.1, role="lead", evidence="Low note", action="Check source")
        ],
        limitations="Tab only",
    )


def test_default_frontier_does_not_submit_even_with_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fixture(tmp_path)
    result = json.loads((tmp_path / "chart_report.json").read_bytes())
    chart = Mock(return_value=result)
    monkeypatch.setattr("src.pipeline.song_workflow.chart_song", chart)
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret")
    monkeypatch.setattr(
        "src.agents.frontier_review.complete_frontier_review",
        Mock(side_effect=AssertionError),
    )
    chart_song_cli.main(
        ["song.wav", "--work-dir", str(tmp_path), "--qa-mode", "frontier"]
    )
    assert chart.call_args.kwargs["qa_mode"] == "frontier"
    assert result["qa_completion"]["status"] == "pending_review"
    assert not result["qa_completion"]["completed"]


def test_long_audio_can_keep_every_part_in_session(tmp_path: Path) -> None:
    command = build_chart_song_command(
        tmp_path / "part.wav",
        part_work_dir=tmp_path,
        title="Song",
        artist="Artist",
        qa_mode="frontier",
        frontier_provider="session",
    )
    assert command[command.index("--frontier-provider") + 1] == "session"


def test_stale_report_blocks_submission_before_transport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chart = _fixture(tmp_path)
    chart.write_bytes(b"new content")
    monkeypatch.setattr(httpx, "post", Mock(side_effect=AssertionError))
    with pytest.raises(ValueError, match="digest"):
        complete_frontier_review(chart, tmp_path, provider="auto")


@pytest.mark.parametrize("provider", ["openai", "gemini", "anthropic"])
def test_chart_cli_submits_only_numeric_chart_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    chart = _fixture(tmp_path)
    report = tmp_path / "chart_report.json"
    monkeypatch.setattr(
        "src.pipeline.song_workflow.chart_song",
        Mock(return_value=json.loads(report.read_bytes())),
    )
    monkeypatch.setenv(provider.upper() + "_API_KEY", "test-secret")

    def post(url: str, **options: Any) -> httpx.Response:
        prompt = options["json"]["messages"][0]["content"]
        assert "[0.1,0,3,0.2,43]" in prompt
        assert "-90.0,-36.0" in prompt
        for value in (
            "private title",
            "test-secret",
            "feedpak",
            "fixture.wav",
            str(tmp_path),
        ):
            assert value not in prompt
        text = json.dumps(_response())
        if provider == "anthropic":
            assert url.endswith("/messages")
            assert options["headers"]["x-api-key"] == "test-secret"
            body = {
                "content": [{"type": "text", "text": text}],
                "stop_reason": "end_turn",
            }
        else:
            assert url.endswith("/chat/completions")
            assert options["headers"]["Authorization"] == "Bearer test-secret"
            body = {
                "choices": [{"finish_reason": "stop", "message": {"content": text}}]
            }
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    chart_song_cli.main(
        [
            "song.wav",
            "--work-dir",
            str(tmp_path),
            "--qa-mode",
            "frontier",
            "--frontier-provider",
            provider,
        ]
    )
    status = json.loads(report.read_bytes())["qa_completion"]
    assert status["completed"] and status["verdict"] == "revise"
    receipt = Path(status["review_receipt"]).read_text()
    assert "test-secret" not in receipt
    assert json.loads(receipt)["feedpak_sha256"] == file_digest(chart)
    assert json.loads(receipt)["provider"] == provider


@pytest.mark.parametrize(
    "failure", ["network", "malformed", "truncated", "missing_key", "changed"]
)
def test_failed_review_remains_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    chart = _fixture(tmp_path)
    monkeypatch.setattr(
        "src.agents.frontier_qa.get_env",
        lambda key: "" if failure == "missing_key" else "test-secret",
    )

    def post(url: str, **kwargs: Any) -> httpx.Response:
        if failure == "network":
            raise httpx.ConnectError("test-secret")
        if failure == "changed":
            chart.write_bytes(b"replacement")
        body = {
            "choices": [
                {
                    "finish_reason": "length" if failure == "truncated" else "stop",
                    "message": {
                        "content": "{}"
                        if failure == "malformed"
                        else json.dumps(_response())
                    },
                }
            ]
        }
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    with pytest.raises((RuntimeError, ValueError)) as exc:
        complete_frontier_review(chart, tmp_path, provider="openai")
    assert "test-secret" not in str(exc.value)
    status = json.loads((tmp_path / "chart_report.json").read_bytes())["qa_completion"]
    assert status["status"] == "pending_review" and not status["completed"]
    assert not list(tmp_path.glob("frontier-*.json"))


def test_session_verifies_hash_and_keeps_local_review_separate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chart = _fixture(tmp_path, "both")
    session = tmp_path / "session.json"
    content = dict(**_response(), reviewer="Session", feedpak_sha256="0" * 64)
    monkeypatch.setattr(httpx, "post", Mock(side_effect=AssertionError))
    session.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="digest"):
        complete_frontier_review(chart, tmp_path, session_review=session)
    content["feedpak_sha256"] = file_digest(chart)
    session.write_text(json.dumps(content))
    receipt = complete_frontier_review(chart, tmp_path, session_review=session)
    assert receipt["external_api_called"] is False
    status = json.loads((tmp_path / "chart_report.json").read_bytes())["qa_completion"]
    assert status["frontier"] == "reviewed" and not status["completed"]


def test_session_option_is_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fixture(tmp_path)
    report = tmp_path / "chart_report.json"
    monkeypatch.setattr(
        "src.pipeline.song_workflow.chart_song",
        Mock(return_value=json.loads(report.read_bytes())),
    )
    monkeypatch.setattr(httpx, "post", Mock(side_effect=AssertionError))
    chart_song_cli.main(
        [
            "song.wav",
            "--work-dir",
            str(tmp_path),
            "--qa-mode",
            "frontier",
            "--frontier-provider",
            "session",
        ]
    )
    assert (
        json.loads(report.read_bytes())["qa_completion"]["status"] == "pending_review"
    )


def test_long_review_accepts_only_bound_receipt(tmp_path: Path) -> None:
    """Permit completion of a pending session without accepting changed bytes."""
    from src.pipeline.chart_long_audio_cli import _report_digest, _artifact_errors

    package = _fixture(tmp_path)
    report = tmp_path / "chart_report.json"
    digest = file_digest(package)
    entry = dict(
        feedpak=str(package),
        feedpak_sha256=digest,
        report_path=str(report),
        report_sha256=_report_digest(json.loads(report.read_bytes())),
    )
    assert "Frontier review pending" in _artifact_errors(entry)
    session = tmp_path / "session.json"
    session.write_text(
        json.dumps(dict(**_response(), reviewer="Session", feedpak_sha256=digest))
    )
    complete_frontier_review(package, tmp_path, session_review=session)
    assert not _artifact_errors(entry)
    status = json.loads(report.read_bytes())["qa_completion"]
    Path(status["review_receipt"]).write_text("{}")
    assert "Missing or changed Frontier receipt" in _artifact_errors(entry)


def test_named_bass_uses_four_string_register(tmp_path: Path) -> None:
    """Derive pitch from the declared instrument even with a custom filename."""
    from zipfile import ZipFile
    import yaml
    from tests.package_fixtures import package_members
    from src.agents.frontier_review import _tab

    members = package_members()
    manifest = yaml.safe_load(members["manifest.yaml"])
    entry = manifest["arrangements"][0]
    entry.update(
        id="bass",
        type="bass",
        file="arrangements/low.json",
        tuning=[-2, 0, 0, 0],
        capo=1,
    )
    with ZipFile(tmp_path / "bass.feedpak", "w") as archive:
        archive.writestr("manifest.yaml", yaml.safe_dump(manifest))
        archive.writestr(
            entry["file"], json.dumps({"notes": [{"t": 1, "s": 0, "f": 3, "d": 0.5}]})
        )
    with ZipFile(tmp_path / "bass.feedpak") as archive:
        assert _tab(archive) == {"bass": [[1.0, 0, 3, 0.5, 30]]}


def test_defer_sync_until_session_clears_exact_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from src.agents.frontier_review import main
    from src.packaging.publication import deliver_reviewed_chart

    package = _fixture(tmp_path)
    library = tmp_path / "library"
    library.mkdir()
    monkeypatch.setenv("FEEDBACK_LIBRARY_DIR", str(library))
    worker = Mock(
        return_value=json.loads((tmp_path / "chart_report.json").read_bytes())
    )
    monkeypatch.setattr("src.pipeline.song_workflow.chart_song", worker)
    chart_song_cli.main(
        [
            "song.wav",
            "--work-dir",
            str(tmp_path),
            "--qa-mode",
            "frontier",
            "--sync-feedback",
        ]
    )
    assert not worker.call_args.kwargs["sync_feedback"]
    assert json.loads(capsys.readouterr().out)["sync_feedback_deferred"]
    session = tmp_path / "session.json"
    response = dict(
        **_response(), reviewer="Session", feedpak_sha256=file_digest(package)
    )
    args = [
        str(package),
        "--work-dir",
        str(tmp_path),
        "--session-review",
        str(session),
        "--sync-feedback",
    ]
    session.write_text(json.dumps(response))
    with pytest.raises(ValueError, match="cleared"):
        main(args)
    assert not list(library.iterdir())
    response["verdict"] = "playtest"
    session.write_text(json.dumps(response))
    main(args)
    assert (library / package.name).read_bytes() == package.read_bytes()
    package.write_bytes(b"changed")
    with pytest.raises(ValueError, match="different package"):
        deliver_reviewed_chart(package, tmp_path)


def test_resume_checks_local_status_and_optional_receipt(tmp_path: Path) -> None:
    from src.pipeline.chart_long_audio_cli import _review_errors

    part = {"feedpak_sha256": "a" * 64}
    status = dict(mode="local", completed=False, status="pending", **part)
    report = dict(qa_mode="local", qa_completion=status)
    assert _review_errors(report, part)
    status.update(completed=True, status="reviewed")
    assert not _review_errors(report, part)
    receipt = tmp_path / "local.json"
    receipt.write_text(json.dumps(part))
    status.update(
        review_receipt=str(receipt), review_receipt_sha256=file_digest(receipt)
    )
    assert not _review_errors(report, part)
    receipt.write_text("{}")
    assert _review_errors(report, part)
    report["qa_mode"] = "both"
    assert _review_errors(report, part)
