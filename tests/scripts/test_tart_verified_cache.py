from __future__ import annotations

import json
from pathlib import Path

from scripts.tart_transcribe import _cached_tab, _tab_fingerprints


def test_cache_requires_matching_run_and_output_bytes(tmp_path: Path) -> None:
    """An older model or changed output cannot be reused under the same work root."""
    output = tmp_path / "verified-prior"
    output.mkdir()
    tab = output / "tart.jams"
    priors = output / "tart.audiofret_priors.json"
    tab.write_text("tab", encoding="utf-8")
    priors.write_text("priors", encoding="utf-8")
    identity = {"audiofret_checkpoint": {"sha256": "previous"}, "settings": {"capo": 0}}
    (tmp_path / "verified-cache.json").write_text(
        json.dumps(
            dict(
                identity=identity,
                directory=output.name,
                files=_tab_fingerprints(output),
            )
        ),
        encoding="utf-8",
    )
    assert _cached_tab(tmp_path, identity)["output"] == str(output)
    assert (
        _cached_tab(
            tmp_path, identity | {"audiofret_checkpoint": {"sha256": "different"}}
        )
        is None
    )
    assert _cached_tab(tmp_path, identity | {"settings": {"capo": 2}}) is None
    priors.write_text("changed", encoding="utf-8")
    assert _cached_tab(tmp_path, identity) is None
