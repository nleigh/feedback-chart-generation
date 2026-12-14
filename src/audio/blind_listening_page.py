"""Offline blind audio comparisons with packet-bound findings."""

from __future__ import annotations

from html import escape
from pathlib import Path


def write_blind_listening_page(
    output: Path,
    *,
    title: str,
    instructions: str,
    question: str,
    packet_id: str,
    cases: list[tuple[str, dict[str, str]]],
    choices: tuple[str, ...],
    findings_filename: str,
) -> None:
    """Render blind audio cases and a local JSON findings download."""
    options = "".join(f"<option>{escape(choice)}</option>" for choice in choices)
    sections = []
    for case_id, clips in cases:
        case_label = escape(case_id)
        tracks = "".join(
            f'<p>{escape(label)}<br><audio controls preload="none" src="{escape(file)}"></audio></p>'
            for label, file in clips.items()
        )
        sections.append(
            f"<section><h2>{case_label}</h2>{tracks}"
            f'<label for="{case_label}">{escape(question)}</label>'
            f'<select id="{case_label}"><option value="">Choose a finding</option>'
            f"{options}</select></section>"
        )
    heading = escape(title)
    output.write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{heading}</title>"
        "<style>body{font:16px system-ui;max-width:70rem;margin:auto;padding:1rem}"
        "main{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:1rem}"
        "section{border:1px solid #aaa;padding:1rem;border-radius:.5rem}"
        "select{display:block;margin-top:.5rem;font:inherit}</style>"
        f"<h1>{heading}</h1><p>{escape(instructions)}</p>"
        "<main>" + "".join(sections) + '</main><p><button type="button" id="save"'
        f' data-packet="{escape(packet_id)}" data-filename="{escape(findings_filename)}">'
        "Download findings</button></p>"
        "<script>"
        "document.querySelector('#save').addEventListener('click', event => {"
        "const findings = Object.fromEntries(Array.from(document.querySelectorAll('select'),"
        " field => [field.id, field.value || null]));"
        "const {packet, filename} = event.currentTarget.dataset;"
        "const result = {packet_id: packet, findings};"
        "const url = URL.createObjectURL(new Blob([JSON.stringify(result, null, 2)],"
        " {type:'application/json'}));"
        "const link = document.createElement('a');"
        "link.href = url; link.download = filename; link.click();"
        "setTimeout(() => URL.revokeObjectURL(url), 1000);"
        "});</script></html>",
        encoding="utf-8",
    )
