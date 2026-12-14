"""Upload synthetic audio to the container's API and validate its chart artifact."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
from typing import get_args
from zipfile import ZipFile

import httpx
import yaml

from src.models.chord_events import flatten_chord_notes
from src.packaging.validation import validate_package
from src.pipeline.chart_options import (
    BUILTIN_PRESETS,
    VALID_CORROBORATORS,
    StemSeparator,
)
from src.utils.demo import demo_audio


def main(argv: list[str] | None = None) -> None:
    """Exercise API ingress, owned worker execution, publication, and download."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=BUILTIN_PRESETS)
    parser.add_argument("--separator", choices=get_args(StemSeparator))
    parser.add_argument("--corroborator", choices=VALID_CORROBORATORS)
    parser.add_argument(
        "--out", type=Path, help="Save the validated FeedPak and receipt here."
    )
    args = parser.parse_args(argv)
    if sys.platform != "linux":
        raise SystemExit("Run this smoke check in the Linux API container")
    token = os.environ.get("API_TOKEN")
    if not token:
        raise SystemExit("The smoke check requires API_TOKEN in the API container")
    headers = {"Authorization": f"Bearer {token}"}
    form = {"qa_mode": "none"}
    for key in ("preset", "separator", "corroborator"):
        if (value := getattr(args, key)) is not None:
            form[key] = value
    audio = demo_audio()
    with httpx.Client(
        base_url="http://127.0.0.1:8000", headers=headers, trust_env=False
    ) as api:
        home = api.get("/")
        home.raise_for_status()
        if "text/html" not in home.headers.get("content-type", ""):
            raise RuntimeError("The API container did not serve Studio")
        ready = api.get("/readyz")
        ready.raise_for_status()
        response = api.post(
            "/api/process",
            files={"file": ("container-smoke.wav", audio, "audio/wav")},
            data=form,
        )
        response.raise_for_status()
        job_id = response.json()["job_id"]
        deadline = time.monotonic() + 30 * 60
        while time.monotonic() < deadline:
            response = api.get(f"/api/jobs/{job_id}")
            response.raise_for_status()
            job = response.json()
            if job["status"] == "COMPLETED":
                artifact = api.get(f"/api/jobs/{job_id}/artifact", timeout=120)
                artifact.raise_for_status()
                with ZipFile(io.BytesIO(artifact.content)) as archive:
                    validate_package(archive)
                    manifest = yaml.safe_load(archive.read("manifest.yaml"))
                    count = sum(
                        len(
                            flatten_chord_notes(json.loads(archive.read(entry["file"])))
                        )
                        for entry in manifest["arrangements"]
                        if entry.get("type") == "lead"
                    )
                if not count:
                    raise RuntimeError("Synthetic upload produced no lead notes")
                if args.out is not None:
                    args.out.mkdir(parents=True, exist_ok=True)
                    (args.out / f"{job_id}.feedpak").write_bytes(artifact.content)
                    receipt = {
                        "job_id": job_id,
                        "platform": sys.platform,
                        "chart_options": form,
                        "ready": ready.json(),
                        "model_summary": job.get("model_summary"),
                        "lead_notes": count,
                        "audio_sha256": hashlib.sha256(audio).hexdigest(),
                        "artifact_sha256": hashlib.sha256(artifact.content).hexdigest(),
                    }
                    (args.out / f"{job_id}.json").write_text(
                        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
                    )
                print(
                    f"Validated container FeedPak for job {job_id} ({count} lead notes)"
                )
                return
            if job["status"] in {"FAILED", "CANCELLED"}:
                raise RuntimeError(f"Job {job_id} ended with status {job['status']}")
            time.sleep(2)
    raise TimeoutError(f"Job {job_id} exceeded the chart smoke deadline")


if __name__ == "__main__":
    main()
