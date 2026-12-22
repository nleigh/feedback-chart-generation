from __future__ import annotations

import json
import os
from typing import Any

import yaml

from src.models.feedpak_manifest import FeedPakManifest


class _NoAliasSafeDumper(yaml.SafeDumper):
    def ignore_aliases(self, data: Any) -> bool:
        return True


def build_manifest(metadata: dict[str, Any], fmt: str = "yaml") -> str:
    """Build a FeedPak manifest string in YAML or JSON format from song metadata.

    Produces a formatted manifest strictly formatted to the FeedPak .feedpak spec
    with required top-level keys: ``format_version``, ``title``, ``artist``,
    ``duration``, ``arrangements``, ``stems``, and ``stem_separation``.

    Parameters
    ----------
    metadata:
        Dictionary with keys ``title``, ``artist``, ``duration``,
        ``arrangements``, and ``stems``.
    fmt:
        Output format, either ``"yaml"`` or ``"json"`` (default: ``"yaml"``).

    Returns
    -------
    str
        YAML or JSON-formatted manifest string ready for writing.
    """
    stem_separation = {
        "engine": "demucs",
        "model": "htdemucs_6s",
        "version": "1.0.0",
    }

    arrangements_input = metadata.get("arrangements", [])
    arrangements_output = []

    for arr in arrangements_input:
        if isinstance(arr, str):
            arr_dict: dict[str, Any] = {"file": arr, "name": arr}
        else:
            arr_dict = dict(arr)

        if "type" not in arr_dict:
            name_lower = str(arr_dict.get("name", "")).lower()
            if "rhythm" in name_lower:
                arr_dict["type"] = "rhythm"
            elif "bass" in name_lower:
                arr_dict["type"] = "bass"
            elif "vocal" in name_lower or "lyric" in name_lower:
                arr_dict["type"] = "vocals"
            else:
                arr_dict["type"] = "lead"
        if "tuning" not in arr_dict:
            arr_dict["tuning"] = (
                [0, 0, 0, 0] if arr_dict.get("type") == "bass" else [0, 0, 0, 0, 0, 0]
            )
        if "capo" not in arr_dict:
            arr_dict["capo"] = 0

        if "name" not in arr_dict:
            arr_dict["name"] = str(arr_dict.get("file", "arrangement"))
        if "file" not in arr_dict:
            slug = str(arr_dict["name"]).strip().lower().replace(" ", "_")
            arr_dict["file"] = f"arrangements/{slug}.json"
        if "id" not in arr_dict:
            arr_dict["id"] = str(arr_dict["name"]).strip().lower().replace(" ", "_")

        arrangements_output.append(arr_dict)

    stems_input = metadata.get("stems", [])
    stems_output: list[dict[str, Any]] = []
    for stem in stems_input:
        if isinstance(stem, str):
            stem_name = os.path.basename(stem)
            stem_id = os.path.splitext(stem_name)[0] or stem
            stem_entry: dict[str, Any] = {"id": stem_id, "file": stem}
        else:
            stem_entry = dict(stem)
            if "id" not in stem_entry:
                stem_file = str(stem_entry.get("file", ""))
                stem_name = os.path.basename(stem_file)
                stem_entry["id"] = os.path.splitext(stem_name)[0] or stem_file
        stems_output.append(stem_entry)

    manifest_input: dict[str, Any] = {
        "format_version": metadata.get("format_version", "2.0"),
        "title": metadata.get("title", ""),
        "artist": metadata.get("artist", ""),
        "duration": metadata.get("duration", 0.0),
        "stem_separation": metadata.get("stem_separation", stem_separation),
        "arrangements": arrangements_output,
        "stems": stems_output,
    }

    if "tones" in metadata:
        manifest_input["tones"] = metadata["tones"]
    if "sections" in metadata:
        manifest_input["sections"] = metadata["sections"]
    if "album" in metadata:
        manifest_input["album"] = metadata["album"]
    if "year" in metadata:
        manifest_input["year"] = metadata["year"]
    if "model_provenance" in metadata:
        manifest_input["model_provenance"] = metadata["model_provenance"]

    manifest = FeedPakManifest.model_validate(manifest_input)
    manifest_data = manifest.model_dump(mode="json", exclude_none=True)
    if "model_provenance" not in metadata:
        manifest_data.pop("model_provenance", None)

    if fmt.lower() == "json":
        return json.dumps(manifest_data, indent=2)

    return yaml.dump(
        manifest_data,
        Dumper=_NoAliasSafeDumper,
        default_flow_style=False,
        sort_keys=False,
        allow_unicode=True,
    )


def build_manifest_json(metadata: dict[str, Any]) -> str:
    """Build a JSON-formatted FeedPak manifest string."""
    return build_manifest(metadata, fmt="json")


def extract_tone_changes(xml_content: str) -> list[dict[str, Any]]:
    """Extract <toneChange> nodes from an XML arrangement string.

    Parameters
    ----------
    xml_content:
        String content of arrangement XML.

    Returns
    -------
    list[dict[str, Any]]
        List of tone change timeline objects: ``[{"time": 12.4, "tone": "Tone_Lead"}]``.
    """
    import xml.etree.ElementTree as ET

    tone_changes: list[dict[str, Any]] = []
    if not xml_content or not xml_content.strip():
        return tone_changes

    try:
        root = ET.fromstring(xml_content)

        for elem in (
            root.findall(".//toneChange")
            + root.findall(".//tonechange")
            + root.findall(".//tone")
        ):
            time_str = elem.get("time") or elem.get("startTime")
            if time_str is not None:
                time_val = float(time_str)
                name = elem.get("name") or elem.get("tone") or "default"
                tone_changes.append({"time": round(time_val, 4), "tone": name})

        for container in root.findall(".//tonechanges") + root.findall(
            ".//toneChanges"
        ):
            for tone_element in container:
                time_str = tone_element.get("time") or tone_element.get("startTime")
                if time_str is not None:
                    time_val = float(time_str)
                    name = (
                        tone_element.get("name")
                        or tone_element.get("tone")
                        or "default"
                    )
                    tone_changes.append({"time": round(time_val, 4), "tone": name})

    except Exception:
        pass

    seen: set[tuple[float, str]] = set()
    unique_tc: list[dict[str, Any]] = []

    for tone_change in tone_changes:
        key = (tone_change["time"], tone_change["tone"])
        if key not in seen:
            seen.add(key)
            unique_tc.append(tone_change)

    unique_tc.sort(key=lambda x: x["time"])
    return unique_tc
