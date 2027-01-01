"""API integration tests for the Interactive Collaborative Chart Studio endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from src.api import server
from tests.studio.test_chart_studio import _create_sample_feedpak


class TestStudioAPI:
    """Verify /api/studio list, load, stem streaming, editing, and validated export."""

    def test_studio_endpoints_end_to_end(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("API_TOKEN", "studio-token")
        monkeypatch.delenv("API_TOKENS", raising=False)
        monkeypatch.setenv("API_DEPLOYMENT_MODE", "local")
        monkeypatch.setenv("PIPELINE_ENV", "development")

        monkeypatch.setenv("RS_LOCAL_STUDIO_ORIGIN", "http://127.0.0.1:8765")

        studio_dir = tmp_path / "studio_output"
        _create_sample_feedpak(studio_dir / "sample.feedpak")
        monkeypatch.setattr(server, "_studio_roots", lambda: [studio_dir])

        headers = {
            "Authorization": "Bearer studio-token",
            "Origin": "http://127.0.0.1:8765",
        }
        client = TestClient(
            server.app,
            base_url="http://127.0.0.1:8765",
            client=("127.0.0.1", 50000),
        )

        list_res = client.get("/api/studio/charts", headers=headers)
        assert list_res.status_code == 200
        charts = list_res.json()["charts"]
        assert len(charts) == 1
        cid = charts[0]["chart_id"]

        load_res = client.get(f"/api/studio/charts/{cid}", headers=headers)
        assert load_res.status_code == 200
        loaded = load_res.json()
        assert loaded["title"] == "Sample Track"
        assert len(loaded["notes"]) == 9

        snapshot = {
            key: loaded[key]
            for key in ("arrangement_id", "source_sha256", "open_midi", "capo", "notes")
        }
        url = f"/api/studio/charts/{cid}/validate-snapshot"
        check = client.post(url, headers=headers, json=dict(snapshot, version=1))
        assert check.status_code == 200 and check.json()["note_count"] == 9
        changed = client.post(
            url,
            headers=headers,
            json=dict(snapshot, version=1, source_sha256="0" * 64),
        )
        assert changed.status_code == 400

        stem_res = client.get(f"/api/studio/charts/{cid}/stems/guitar", headers=headers)
        assert stem_res.status_code == 200
        assert stem_res.content.startswith(b"RIFF")

        edit_res = client.post(
            f"/api/studio/charts/{cid}/edit",
            headers=headers,
            json={
                "action": "propagate_fret_anchor",
                "notes": loaded["notes"],
                "open_midi": loaded["open_midi"],
                "region_start": 1.9,
                "region_end": 3.4,
                "target_fret_center": 10.5,
                "similarity_threshold": 0.75,
            },
        )
        assert edit_res.status_code == 200
        edited = edit_res.json()
        assert len(edited["summary"]["propagated_windows"]) >= 2

        monkeypatch.setattr(
            server,
            "export_studio_feedpak",
            lambda chart_id, req, roots: server.export_studio_feedpak.__wrapped__(
                chart_id, req, roots
            )
            if hasattr(server.export_studio_feedpak, "__wrapped__")
            else __import__(
                "src.studio.chart_studio", fromlist=["export_studio_feedpak"]
            ).export_studio_feedpak(
                chart_id,
                req,
                roots,
                export_dir=studio_dir,
                feedback_library_dir=None,
            ),
        )
        exp_res = client.post(
            f"/api/studio/charts/{cid}/export",
            headers=headers,
            json={
                "notes": edited["notes"],
                "beats": loaded["beats"],
                "title": "Sample Track",
                "artist": "Test Artist",
                "sync_feedback": False,
                "output_stem": "Sample Track Edited",
            },
        )
        assert exp_res.status_code == 200
        exp_data = exp_res.json()
        assert exp_data["validated"] is True

        dl_res = client.get(
            f"/api/studio/charts/{exp_data['chart_id']}/download", headers=headers
        )
        assert dl_res.status_code == 200
        assert len(dl_res.content) > 100
        again = client.post(
            f"/api/studio/charts/{cid}/export",
            headers=headers,
            json={
                "notes": edited["notes"],
                "beats": loaded["beats"],
                "title": "Revised Track",
                "artist": "Test Artist",
                "sync_feedback": True,
                "output_stem": "Sample Track Edited",
            },
        )
        assert again.status_code == 200
        assert again.json()["chart_id"] != exp_data["chart_id"]
        assert again.json()["sync_error"]
        assert (
            client.get(
                f"/api/studio/charts/{exp_data['chart_id']}/download", headers=headers
            ).content
            == dl_res.content
        )
