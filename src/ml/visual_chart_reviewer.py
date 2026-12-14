"""Two-lane spectrogram/tab visual review sheets and audio-gated local VLM QA critic."""

from __future__ import annotations

import base64
from collections import Counter
import json
from pathlib import Path
import re
from time import perf_counter
from typing import Any
from urllib import error as url_error
from urllib import request as url_request

import matplotlib
import numpy as np

from src.formatting.chart_serializer import midi_to_note_name
from src.ml.lead_tab_refiner import (
    STANDARD_OPEN_MIDI,
    _cqt_and_flux_note_metrics,
    annotate_note_acoustics,
    compute_stereo_cqt_and_flux,
    valid_guitar_positions,
    viterbi_decode_fretboard,
)
from src.ml.qa_audio_preview import (
    _pcm16_wav_b64 as _pcm16_wav_b64,
    encode_wav_slice_b64 as encode_wav_slice_b64,
    synthesize_tab_preview_wav_b64 as synthesize_tab_preview_wav_b64,
    synthesize_voicing_timbre_wav_b64 as synthesize_voicing_timbre_wav_b64,
)
from src.ml.qa_sheet_renderer import (
    _string_labels as _string_labels,
    _voicing_ergonomics as _voicing_ergonomics,
    render_ab_voicing_comparison_sheet as render_ab_voicing_comparison_sheet,
    render_suspect_micro_crop_sheet as render_suspect_micro_crop_sheet,
    render_two_lane_review_sheet as render_two_lane_review_sheet,
)
from src.ml.vlm_jury_adjudicator import checked_voicing

matplotlib.use("Agg")
from matplotlib import pyplot as plt

STRING_NAMES = ("E2", "A2", "D3", "G3", "B3", "e4")
STRING_COLORS = ("#ef4444", "#eab308", "#3b82f6", "#f97316", "#22c55e", "#a855f7")


def discover_local_vlm_model(
    base_url: str = "http://127.0.0.1:8080/v1",
    timeout_sec: float = 5.0,
) -> str | None:
    """Query an OpenAI-compatible local server for its live advertised model ID."""
    url = base_url.rstrip("/") + "/models"
    try:
        with url_request.urlopen(url, timeout=timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = data.get("data", [])
        if models and isinstance(models[0], dict) and models[0].get("id"):
            return str(models[0]["id"])
    except (url_error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return None
    return None


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract the final JSON object from a model response, stripping think blocks."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        return json.loads(fence_match.group(1))
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        return json.loads(cleaned[start : end + 1])
    raise ValueError("No JSON object found in VLM response")


def review_sheet_with_local_vlm(
    sheet_path: Path,
    window_notes: list[dict[str, Any]],
    *,
    base_url: str = "http://127.0.0.1:8080/v1",
    model_id: str | None = None,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    timeout_sec: float = 180.0,
    max_tokens: int = 4096,
) -> dict[str, Any]:
    """Ask a local vision model to critique a 2-lane audio/tab sheet in strict JSON."""
    live_model = model_id or discover_local_vlm_model(base_url=base_url)
    if not live_model:
        raise RuntimeError(f"No live local VLM model advertised at {base_url}/models")

    img_b64 = base64.b64encode(sheet_path.read_bytes()).decode("ascii")
    compact_notes = [
        {
            "idx": n["idx"],
            "t": n["t"],
            "d": n["d"],
            "s": n["string"],
            "f": n["fret"],
            "midi": n["midi"],
            "note": n["noteName"],
            "alt_sf": [
                [ps, pf] for ps, pf in valid_guitar_positions(int(n["midi"]), open_midi)
            ],
            "cqt_db": n.get("cqt_db", 0.0),
            "cqt_rise": n.get("cqt_rise_db", 0.0),
            "flux": n.get("flux_ratio", 0.0),
        }
        for n in window_notes
    ]
    prompt = (
        "You are a precision guitar tablature audio-vs-chart QA reviewer.\n"
        "Inspect the attached 2-lane image:\n"
        "- TOP LANE: Stereo CQT spectrogram (magma: bright orange/yellow = real audio, "
        "black = silence) overlaid with cyan/red chart bars and yellow onset dots "
        "labeled `#idx:fret·Note`.\n"
        "- BOTTOM LANE: Synchronized 6-string guitar tab (`E2..e4`) with shaded 4-fret "
        "hand boxes (red outline = >4-fret stretch).\n\n"
        "Identify ONLY high-confidence chart errors supported by the visual spectrogram:\n"
        "1. `DELETE_PHANTOM`: a note bar floating over dark/black background with no "
        "matching bright spectral ridge (provide `idx`).\n"
        "2. `MERGE_VIBRATO`: two consecutive same-pitch notes sitting on ONE continuous "
        "unbroken glowing horizontal ribbon with no vertical pick-attack line between "
        "them (provide `idx` of first note and `merge_idx` of second note).\n"
        "3. `RESCUE_RIDGE`: a clearly bright glowing horizontal fundamental ridge in the "
        "lead melody that has NO cyan note bar covering it (provide `t`, `d`, `midi`).\n"
        "4. `REANCHOR_BOX`: a note with a red stretch outline that jumps awkwardly out "
        "of the local 4-fret box — pick `new_string` and `new_fret` ONLY from that "
        "note's pre-computed `alt_sf` list.\n\n"
        "Do NOT invent edits if the chart already matches the spectrogram well. "
        "Return ONLY valid JSON with schema:\n"
        '{"summary": "<1 sentence>", "edits": ['
        '{"action": "DELETE_PHANTOM|MERGE_VIBRATO|RESCUE_RIDGE|REANCHOR_BOX", '
        '"idx": 0, "merge_idx": 1, "t": 0.0, "d": 0.2, "midi": 64, '
        '"new_string": 3, "new_fret": 9, "reason": "..."}]}\n\n'
        f"Window notes JSON:\n{json.dumps(compact_notes)}"
    )

    body = {
        "model": live_model,
        "temperature": 0.1,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{img_b64}"},
                    },
                ],
            }
        ],
    }
    req = url_request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with url_request.urlopen(req, timeout=timeout_sec) as resp:
        raw_resp = json.loads(resp.read().decode("utf-8"))

    message = raw_resp["choices"][0]["message"]
    content = str(message.get("content") or "")
    if not content.strip() and message.get("reasoning_content"):
        content = str(message["reasoning_content"])
    parsed = _extract_json_object(content)
    parsed["model_id"] = live_model
    parsed["usage"] = raw_resp.get("usage", {})
    return parsed


def verify_and_apply_vlm_edits(
    notes: list[dict[str, Any]],
    window_notes: list[dict[str, Any]],
    vlm_result: dict[str, Any],
    audio: np.ndarray,
    sample_rate: int,
    *,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    origin_sec: float = 0.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Verify every VLM edit proposal against deterministic DSP rules before applying."""
    working = [dict(n) for n in notes]
    if not vlm_result or not isinstance(vlm_result.get("edits"), list):
        return working, {"accepted": [], "rejected": []}

    db, flux, hop_sec = compute_stereo_cqt_and_flux(audio, sample_rate)
    local_notes = [
        dict(
            n,
            t=float(n.get("t", n.get("time", 0.0))) - origin_sec,
            d=float(n.get("d", n.get("sus", 0.1))),
            string=int(n.get("string", n.get("s", 0))),
            fret=int(n.get("fret", n.get("f", 0))),
        )
        for n in working
    ]
    ann_all = annotate_note_acoustics(
        local_notes, audio, sample_rate, open_midi=open_midi
    )

    idx_to_src = {int(wn["idx"]): int(wn["source_idx"]) for wn in window_notes}
    to_delete: set[int] = set()
    to_add: list[dict[str, Any]] = []
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for raw_edit in vlm_result.get("edits", []):
        if not isinstance(raw_edit, dict):
            continue
        action = str(raw_edit.get("action", "")).upper().strip()

        if action == "DELETE_PHANTOM":
            idx = raw_edit.get("idx")
            if not isinstance(idx, int) or idx not in idx_to_src:
                rejected.append({"edit": raw_edit, "why": "invalid_idx"})
                continue
            src_i = idx_to_src[idx]
            if src_i in to_delete or src_i >= len(working):
                continue
            n = working[src_i]
            t_loc = float(n.get("t", n.get("time", 0.0))) - origin_sec
            d_val = float(n.get("d", n.get("sus", 0.1)))
            s_val = int(n.get("string", n.get("s", 0)))
            f_val = int(n.get("fret", n.get("f", 0)))
            midi = int(n.get("midi", n.get("expectedMidi", open_midi[s_val] + f_val)))
            ndb, spk, _cr, _fr = _cqt_and_flux_note_metrics(
                db, flux, hop_sec, t_loc, d_val, midi
            )
            h1_db = float(ann_all[src_i].get("h1_db", -90.0))
            is_unison_splinter = d_val <= 0.025 and any(
                k != src_i
                and k not in to_delete
                and abs(
                    float(m.get("t", m.get("time", 0.0)))
                    - float(n.get("t", n.get("time", 0.0)))
                )
                <= 0.045
                and int(
                    m.get(
                        "midi",
                        open_midi[int(m.get("string", m.get("s", 0)))]
                        + int(m.get("fret", m.get("f", 0))),
                    )
                )
                == midi
                for k, m in enumerate(working)
            )
            if (
                is_unison_splinter
                or (ndb < -23.0 and h1_db < -44.0)
                or (ndb < -27.5 and h1_db < -45.5)
                or (ndb < -25.0 and (spk - ndb) > 13.0 and h1_db < -43.5)
            ):
                to_delete.add(src_i)
                accepted.append(
                    {
                        "action": action,
                        "idx": idx,
                        "cqt_db": round(ndb, 1),
                        "h1_db": round(h1_db, 1),
                        "unison_splinter": is_unison_splinter,
                    }
                )
            else:
                rejected.append(
                    {
                        "edit": raw_edit,
                        "why": f"audio_strong_cqt={ndb:.1f}_h1={h1_db:.1f}",
                    }
                )

        elif action == "MERGE_VIBRATO":
            i1 = raw_edit.get("idx")
            i2 = raw_edit.get("merge_idx")
            if (
                not isinstance(i1, int)
                or not isinstance(i2, int)
                or i1 not in idx_to_src
                or i2 not in idx_to_src
            ):
                rejected.append({"edit": raw_edit, "why": "invalid_merge_indices"})
                continue
            s1, s2 = idx_to_src[i1], idx_to_src[i2]
            if s1 == s2 or s1 in to_delete or s2 in to_delete:
                continue
            n1, n2 = working[s1], working[s2]
            t1 = float(n1.get("t", n1.get("time", 0.0)))
            d1 = float(n1.get("d", n1.get("sus", 0.1)))
            t2 = float(n2.get("t", n2.get("time", 0.0)))
            d2 = float(n2.get("d", n2.get("sus", 0.1)))
            p1 = int(
                n1.get(
                    "midi",
                    open_midi[int(n1.get("string", n1.get("s", 0)))]
                    + int(n1.get("fret", n1.get("f", 0))),
                )
            )
            p2 = int(
                n2.get(
                    "midi",
                    open_midi[int(n2.get("string", n2.get("s", 0)))]
                    + int(n2.get("fret", n2.get("f", 0))),
                )
            )
            gap = t2 - (t1 + d1)
            atk2 = float(ann_all[s2].get("attack_rise_db", 0.0))
            _ndb2, _spk2, cr2, fr2 = _cqt_and_flux_note_metrics(
                db, flux, hop_sec, t2 - origin_sec, d2, p2
            )
            c1_sz = sum(
                1
                for k, m in enumerate(working)
                if k not in to_delete
                and abs(float(m.get("t", m.get("time", 0.0))) - t1) <= 0.035
            )
            c2_sz = sum(
                1
                for k, m in enumerate(working)
                if k not in to_delete
                and abs(float(m.get("t", m.get("time", 0.0))) - t2) <= 0.035
            )
            if (
                p1 == p2
                and c1_sz == 1
                and c2_sz == 1
                and -0.05 <= gap <= 0.090
                and atk2 < 2.2
                and cr2 < 3.0
                and fr2 < 3.0
            ):
                new_d = round(max(t1 + d1, t2 + d2) - t1, 4)
                n1["d"] = new_d
                if "sus" in n1:
                    n1["sus"] = new_d
                to_delete.add(s2)
                accepted.append(
                    {"action": action, "idx": i1, "merge_idx": i2, "new_d": new_d}
                )
            else:
                rejected.append(
                    {
                        "edit": raw_edit,
                        "why": f"distinct_attack_gap={gap:.3f}_atk={atk2:.1f}_cr={cr2:.1f}",
                    }
                )

        elif action == "REANCHOR_BOX":
            idx = raw_edit.get("idx")
            new_s = raw_edit.get("new_string")
            new_f = raw_edit.get("new_fret")
            if (
                not isinstance(idx, int)
                or idx not in idx_to_src
                or not isinstance(new_s, int)
                or not isinstance(new_f, int)
                or not (0 <= new_s <= 5 and 0 <= new_f <= 24)
            ):
                rejected.append({"edit": raw_edit, "why": "invalid_reanchor_args"})
                continue
            src_i = idx_to_src[idx]
            if src_i in to_delete:
                continue
            n = working[src_i]
            cur_s = int(n.get("string", n.get("s", 0)))
            cur_f = int(n.get("fret", n.get("f", 0)))
            midi = int(n.get("midi", open_midi[cur_s] + cur_f))
            if open_midi[new_s] + new_f != midi:
                rejected.append(
                    {
                        "edit": raw_edit,
                        "why": f"pitch_mismatch_{open_midi[new_s] + new_f}!={midi}",
                    }
                )
                continue
            t_cur = float(n.get("t", n.get("time", 0.0)))
            collision = any(
                k != src_i
                and k not in to_delete
                and int(m.get("string", m.get("s", 0))) == new_s
                and abs(float(m.get("t", m.get("time", 0.0))) - t_cur) < 0.045
                for k, m in enumerate(working)
            )
            if collision:
                rejected.append({"edit": raw_edit, "why": "same_string_collision"})
                continue
            n["string"] = new_s
            n["fret"] = new_f
            if "s" in n:
                n["s"] = new_s
            if "f" in n:
                n["f"] = new_f
            accepted.append(
                {
                    "action": action,
                    "idx": idx,
                    "from": [cur_s, cur_f],
                    "to": [new_s, new_f],
                }
            )

        elif action == "RESCUE_RIDGE":
            t_val = raw_edit.get("t")
            d_val = raw_edit.get("d", 0.2)
            midi_val = raw_edit.get("midi")
            if (
                not isinstance(t_val, (int, float))
                or not isinstance(midi_val, int)
                or not (36 <= midi_val <= 88)
            ):
                rejected.append({"edit": raw_edit, "why": "invalid_rescue_args"})
                continue
            t_f = float(t_val)
            d_f = max(0.06, min(2.0, float(d_val)))
            if any(
                k not in to_delete
                and abs(float(m.get("t", m.get("time", 0.0))) - t_f) <= 0.070
                and abs(
                    int(
                        m.get(
                            "midi",
                            open_midi[int(m.get("string", m.get("s", 0)))]
                            + int(m.get("fret", m.get("f", 0))),
                        )
                    )
                    - midi_val
                )
                <= 1
                for k, m in enumerate(working)
            ):
                rejected.append({"edit": raw_edit, "why": "already_covered"})
                continue
            ndb, spk, cr, fr = _cqt_and_flux_note_metrics(
                db, flux, hop_sec, t_f - origin_sec, d_f, midi_val
            )
            positions = valid_guitar_positions(midi_val, open_midi)
            if not positions:
                rejected.append({"edit": raw_edit, "why": "unplayable_pitch"})
                continue
            if ndb >= -26.5 and (spk - ndb) <= 6.5 and (cr >= 4.0 or fr >= 2.6):
                nearby_frets = [
                    int(m.get("fret", m.get("f", 0)))
                    for m in working
                    if abs(float(m.get("t", m.get("time", 0.0))) - t_f) <= 2.5
                    and int(m.get("fret", m.get("f", 0))) > 0
                ]
                target_f = float(np.median(nearby_frets)) if nearby_frets else 7.0
                best_s, best_f = min(
                    positions, key=lambda sf: abs(float(sf[1]) - target_f)
                )
                to_add.append(
                    {
                        "t": round(t_f, 4),
                        "d": round(d_f, 4),
                        "string": best_s,
                        "fret": best_f,
                        "midi": midi_val,
                    }
                )
                accepted.append(
                    {
                        "action": action,
                        "t": round(t_f, 4),
                        "midi": midi_val,
                        "sf": [best_s, best_f],
                        "cqt_db": round(ndb, 1),
                    }
                )
            else:
                rejected.append(
                    {
                        "edit": raw_edit,
                        "why": f"weak_audio_ridge_cqt={ndb:.1f}_cr={cr:.1f}_fr={fr:.1f}",
                    }
                )

    result = [n for i, n in enumerate(working) if i not in to_delete] + to_add
    result.sort(
        key=lambda x: (
            float(x.get("t", x.get("time", 0.0))),
            int(
                x.get(
                    "midi",
                    open_midi[int(x.get("string", x.get("s", 0)))]
                    + int(x.get("fret", x.get("f", 0))),
                )
            ),
        )
    )
    return result, {"accepted": accepted, "rejected": rejected}


def find_suspect_events_in_window(
    window_notes: list[dict[str, Any]],
    audio: np.ndarray,
    sample_rate: int,
    start_sec: float,
    end_sec: float,
    *,
    auxiliary_candidates: list[Any] | None = None,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    origin_sec: float = 0.0,
) -> list[dict[str, Any]]:
    """Flag borderline suspect notes and uncovered bright ridges inside a 4s window."""
    suspects: list[dict[str, Any]] = []
    if audio.size == 0:
        return suspects

    db, flux, hop_sec = compute_stereo_cqt_and_flux(audio, sample_rate)

    for i, n in enumerate(window_notes):
        t_i = float(n["t"])
        d_i = float(n["d"])
        midi_i = int(n["midi"])
        cqt_db = float(n.get("cqt_db", -60.0))
        sim_pk = float(n.get("cqt_sim_peak_db", -60.0))

        is_unison_dup = d_i <= 0.045 and any(
            j != i and abs(float(m["t"]) - t_i) <= 0.045 and int(m["midi"]) == midi_i
            for j, m in enumerate(window_notes)
        )
        if is_unison_dup:
            suspects.append(
                {
                    "kind": "UNISON_SPLINTER",
                    "idx": int(n["idx"]),
                    "t": t_i,
                    "d": d_i,
                    "midi": midi_i,
                    "note": n["noteName"],
                    "question": "Near-zero duplicate unison splinter — DELETE_PHANTOM or KEEP?",
                }
            )
            continue

        if cqt_db < -25.0 or (sim_pk - cqt_db) > 8.5:
            suspects.append(
                {
                    "kind": "LOW_CQT_CANDIDATE",
                    "idx": int(n["idx"]),
                    "t": t_i,
                    "d": d_i,
                    "midi": midi_i,
                    "note": n["noteName"],
                    "cqt_db": cqt_db,
                    "sim_gap_db": round(sim_pk - cqt_db, 1),
                    "question": "Weak or buried spectral energy — DELETE_PHANTOM or KEEP?",
                }
            )

        c_i_sz = sum(1 for m in window_notes if abs(float(m["t"]) - t_i) <= 0.035)
        if c_i_sz == 1:
            for j in range(i + 1, len(window_notes)):
                m = window_notes[j]
                gap = float(m["t"]) - (t_i + d_i)
                if gap > 0.085:
                    break
                c_j_sz = sum(
                    1
                    for mm in window_notes
                    if abs(float(mm["t"]) - float(m["t"])) <= 0.035
                )
                if int(m["midi"]) == midi_i and c_j_sz == 1 and gap >= -0.04:
                    if float(m.get("cqt_rise_db", 0.0)) < 3.2:
                        suspects.append(
                            {
                                "kind": "POSSIBLE_VIBRATO_SPLIT",
                                "idx": int(n["idx"]),
                                "merge_idx": int(m["idx"]),
                                "t": t_i,
                                "t2": float(m["t"]),
                                "midi": midi_i,
                                "note": n["noteName"],
                                "question": "Held vibrato split (MERGE_VIBRATO) or intentional re-pick (KEEP_BOTH)?",
                            }
                        )
                    break

    if auxiliary_candidates:
        for cand in auxiliary_candidates:
            if not isinstance(cand, (list, tuple)) or len(cand) < 3:
                continue
            ct = float(cand[0])
            c_end = float(cand[1])
            cmidi = int(cand[2])
            if not (start_sec <= ct < end_sec) or not (40 <= cmidi <= 86):
                continue
            if any(
                abs(float(n["t"]) - ct) <= 0.075 and abs(int(n["midi"]) - cmidi) <= 1
                for n in window_notes
            ):
                continue
            cd = max(0.08, min(1.2, c_end - ct))
            ndb, spk, cr, fr = _cqt_and_flux_note_metrics(
                db, flux, hop_sec, ct - origin_sec, cd, cmidi
            )
            if ndb >= -25.5 and (spk - ndb) <= 6.0 and (cr >= 4.0 or fr >= 2.6):
                suspects.append(
                    {
                        "kind": "UNCOVERED_CQT_RIDGE",
                        "t": round(ct, 4),
                        "d": round(cd, 4),
                        "midi": cmidi,
                        "note": midi_to_note_name(cmidi),
                        "cqt_db": round(ndb, 1),
                        "cqt_rise_db": round(cr, 1),
                        "question": "Uncovered bright audio onset — RESCUE_RIDGE or SKIP?",
                    }
                )

    return suspects[:10]


def _post_multimodal_json(
    base_url: str,
    model_id: str,
    content_parts: list[dict[str, Any]],
    *,
    temperature: float = 0.25,
    top_k: int | None = 64,
    top_p: float | None = 0.95,
    min_p: float | None = 0.0,
    enable_thinking: bool = False,
    reasoning_effort: str | None = None,
    max_tokens: int = 2048,
    timeout_sec: float = 180.0,
) -> dict[str, Any]:
    """Send a multimodal (image + optional input_audio) request expecting JSON."""
    eff_max_tokens = max(max_tokens, 6144) if enable_thinking else max_tokens
    body: dict[str, Any] = {
        "model": model_id,
        "temperature": temperature,
        "max_tokens": eff_max_tokens,
        "response_format": {"type": "json_object"},
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
        "messages": [{"role": "user", "content": content_parts}],
    }
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    if top_k is not None:
        body["top_k"] = top_k
    if top_p is not None:
        body["top_p"] = top_p
    if min_p is not None:
        body["min_p"] = min_p

    def _send(payload: dict[str, Any]) -> dict[str, Any]:
        req = url_request.Request(
            base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with url_request.urlopen(req, timeout=timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        raw_resp = _send(body)
    except url_error.HTTPError as err:
        if err.code in (400, 422):
            has_audio = any(p.get("type") == "input_audio" for p in content_parts)
            if has_audio:
                raise
            mid_body: dict[str, Any] = {
                "model": model_id,
                "temperature": temperature,
                "max_tokens": max(eff_max_tokens, 1024),
                "chat_template_kwargs": {"enable_thinking": enable_thinking},
                "messages": [{"role": "user", "content": content_parts}],
            }
            if reasoning_effort:
                mid_body["reasoning_effort"] = reasoning_effort
            try:
                raw_resp = _send(mid_body)
            except url_error.HTTPError:
                minimal_body: dict[str, Any] = {
                    "model": model_id,
                    "temperature": temperature,
                    "max_tokens": max(eff_max_tokens, 2048),
                    "messages": [{"role": "user", "content": content_parts}],
                }
                raw_resp = _send(minimal_body)
        else:
            raise

    msg = raw_resp["choices"][0]["message"]
    content = str(msg.get("content") or "")
    if not content.strip() and msg.get("reasoning_content"):
        content = str(msg["reasoning_content"])
    try:
        return _extract_json_object(content)
    except ValueError:
        if enable_thinking:
            fallback_body: dict[str, Any] = {
                "model": model_id,
                "temperature": temperature,
                "max_tokens": max(max_tokens, 1024),
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": content_parts}],
            }
            fb_resp = _send(fallback_body)
            fb_msg = fb_resp["choices"][0]["message"]
            return _extract_json_object(str(fb_msg.get("content") or ""))
        raise


def review_window_audio_vision_consensus(
    sheet_path: Path,
    window_notes: list[dict[str, Any]],
    suspects: list[dict[str, Any]],
    *,
    real_wav_b64: str | None = None,
    tab_wav_b64: str | None = None,
    base_url: str = "http://127.0.0.1:8080/v1",
    model_id: str | None = None,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    n_votes: int = 3,
    min_votes: int = 2,
    timeout_sec: float = 180.0,
) -> dict[str, Any]:
    """Run multi-pass Audio + Vision voting over flagged suspects inside a 4s window."""
    live_model = model_id or discover_local_vlm_model(base_url=base_url)
    if not live_model:
        raise RuntimeError(f"No live local VLM model advertised at {base_url}/models")

    img_b64 = base64.b64encode(sheet_path.read_bytes()).decode("ascii")
    compact_notes = [
        {
            "idx": n["idx"],
            "t": n["t"],
            "d": n["d"],
            "s": n["string"],
            "f": n["fret"],
            "midi": n["midi"],
            "note": n["noteName"],
            "alt_sf": [
                [ps, pf] for ps, pf in valid_guitar_positions(int(n["midi"]), open_midi)
            ],
            "cqt_db": n.get("cqt_db", 0.0),
        }
        for n in window_notes
    ]
    audio_note = (
        "Audio 1 is the REAL 4-second guitar clip; Audio 2 is our SYNTHESIZED current tab.\n"
        if (real_wav_b64 and tab_wav_b64)
        else ("Audio 1 is the REAL 4-second guitar clip.\n" if real_wav_b64 else "")
    )
    prompt = (
        "You are a precision guitar tab QA judge evaluating a zoomed 4-second excerpt.\n"
        f"{audio_note}"
        "The image shows TOP: stereo CQT spectrogram with cyan/red chart notes (`#idx:fret·Note`), "
        "BOTTOM: 6-string tab staff.\n\n"
        "Review ONLY the flagged suspect items below and decide for each whether an edit is needed:\n"
        "- `DELETE_PHANTOM` (provide `idx`) if a note is an audible/visual ghost or unison micro-splinter.\n"
        "- `MERGE_VIBRATO` (provide `idx`, `merge_idx`) if two same-pitch notes are actually ONE held note.\n"
        "- `RESCUE_RIDGE` (provide `t`, `d`, `midi`) if an uncovered bright onset is clearly heard & seen.\n"
        "- `REANCHOR_BOX` (provide `idx`, `new_string`, `new_fret` ONLY from `alt_sf`) if a note jumps needlessly.\n"
        "Omit suspects that should be kept as-is.\n"
        'Return ONLY JSON: {"summary": "...", "edits": [...]}\n\n'
        f"Flagged suspects:\n{json.dumps(suspects)}\n\n"
        f"All notes in 4s window:\n{json.dumps(compact_notes)}"
    )

    content_parts: list[dict[str, Any]] = [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
    ]
    if real_wav_b64:
        content_parts.append(
            {
                "type": "input_audio",
                "input_audio": {"data": real_wav_b64, "format": "wav"},
            }
        )
    if tab_wav_b64:
        content_parts.append(
            {
                "type": "input_audio",
                "input_audio": {"data": tab_wav_b64, "format": "wav"},
            }
        )

    vote_counts: Counter[tuple[Any, ...]] = Counter()
    canonical_map: dict[tuple[Any, ...], dict[str, Any]] = {}
    summaries: list[str] = []
    audio_used = bool(real_wav_b64)

    for v_i in range(max(1, int(n_votes))):
        temp = 0.15 if v_i == 0 else 0.35
        try:
            resp = _post_multimodal_json(
                base_url,
                live_model,
                content_parts,
                temperature=temp,
                timeout_sec=timeout_sec,
            )
        except url_error.HTTPError:
            if audio_used:
                audio_used = False
                content_parts = content_parts[:2]
                resp = _post_multimodal_json(
                    base_url,
                    live_model,
                    content_parts,
                    temperature=temp,
                    timeout_sec=timeout_sec,
                )
            else:
                raise
        summaries.append(str(resp.get("summary", "")))
        seen_in_vote: set[tuple[Any, ...]] = set()
        for ed in resp.get("edits", []):
            if not isinstance(ed, dict):
                continue
            act = str(ed.get("action", "")).upper().strip()
            if act == "DELETE_PHANTOM" and isinstance(ed.get("idx"), int):
                key: tuple[Any, ...] = (act, int(ed["idx"]))
            elif (
                act == "MERGE_VIBRATO"
                and isinstance(ed.get("idx"), int)
                and isinstance(ed.get("merge_idx"), int)
            ):
                key = (act, int(ed["idx"]), int(ed["merge_idx"]))
            elif (
                act == "REANCHOR_BOX"
                and isinstance(ed.get("idx"), int)
                and isinstance(ed.get("new_string"), int)
                and isinstance(ed.get("new_fret"), int)
            ):
                key = (act, int(ed["idx"]), int(ed["new_string"]), int(ed["new_fret"]))
            elif (
                act == "RESCUE_RIDGE"
                and isinstance(ed.get("t"), (int, float))
                and isinstance(ed.get("midi"), int)
            ):
                key = (act, round(float(ed["t"]), 2), int(ed["midi"]))
            else:
                continue
            if key not in seen_in_vote:
                seen_in_vote.add(key)
                vote_counts[key] += 1
                canonical_map[key] = ed

    agreed_edits = [
        dict(canonical_map[k], votes=cnt)
        for k, cnt in vote_counts.items()
        if cnt >= min_votes
    ]
    return {
        "model_id": live_model,
        "audio_attached": audio_used,
        "n_votes": n_votes,
        "min_votes": min_votes,
        "summaries": summaries,
        "all_proposed_unique": len(vote_counts),
        "edits": agreed_edits,
    }


def judge_ab_voicing_consensus(
    ab_sheet_path: Path,
    *,
    real_wav_b64: str | None = None,
    base_url: str = "http://127.0.0.1:8080/v1",
    model_id: str | None = None,
    n_votes: int = 3,
    min_votes: int = 2,
    timeout_sec: float = 180.0,
) -> dict[str, Any]:
    """Run pairwise A/B Audio+Vision voting between two pitch-exact fretboard boxes."""
    live_model = model_id or discover_local_vlm_model(base_url=base_url)
    if not live_model:
        raise RuntimeError(f"No live local VLM model advertised at {base_url}/models")

    img_b64 = base64.b64encode(ab_sheet_path.read_bytes()).decode("ascii")
    prompt = (
        "You are an expert guitarist choosing between two pitch-identical tablature "
        "fingerings (CANDIDATE A vs CANDIDATE B) for this 4-second guitar phrase.\n"
        "Both candidates play the EXACT same musical pitches. Look at the fret span, "
        "string continuity, open-string usage, and listen to the guitar tone/timbre "
        "(bright open strings vs warm mid/high-neck thicker strings).\n"
        "Pick the voicing a real guitarist would play. Prefer A if tied.\n"
        'Return ONLY JSON: {"winner": "A"|"B", "reason": "<short reason>"}'
    )
    content_parts: list[dict[str, Any]] = [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
    ]
    if real_wav_b64:
        content_parts.append(
            {
                "type": "input_audio",
                "input_audio": {"data": real_wav_b64, "format": "wav"},
            }
        )

    votes: list[str] = []
    reasons: list[str] = []
    audio_used = bool(real_wav_b64)
    for v_i in range(max(1, int(n_votes))):
        temp = 0.15 if v_i == 0 else 0.35
        try:
            resp = _post_multimodal_json(
                base_url,
                live_model,
                content_parts,
                temperature=temp,
                max_tokens=512,
                timeout_sec=timeout_sec,
            )
        except url_error.HTTPError:
            if audio_used:
                audio_used = False
                content_parts = content_parts[:2]
                resp = _post_multimodal_json(
                    base_url,
                    live_model,
                    content_parts,
                    temperature=temp,
                    max_tokens=512,
                    timeout_sec=timeout_sec,
                )
            else:
                raise
        w = str(resp.get("winner", "A")).strip().upper()
        votes.append("B" if w == "B" else "A")
        reasons.append(str(resp.get("reason", "")))

    b_votes = sum(1 for v in votes if v == "B")
    winner = "B" if b_votes >= min_votes else "A"
    return {
        "winner": winner,
        "votes": votes,
        "b_votes": b_votes,
        "audio_attached": audio_used,
        "reasons": reasons,
    }


def judge_single_suspect_debiased(
    crop_path: Path,
    suspect: dict[str, Any],
    *,
    real_wav_b64: str | None = None,
    probe_wav_b64: str | None = None,
    base_url: str = "http://127.0.0.1:8080/v1",
    model_id: str | None = None,
    n_votes: int = 3,
    min_votes: int = 2,
    min_confidence: float = 0.65,
    enable_thinking: bool = False,
    reasoning_effort: str | None = None,
    timeout_sec: float = 120.0,
) -> dict[str, Any]:
    """Run blind neutral swapped-order semantic Audio+Vision voting on one event."""
    live_model = model_id or discover_local_vlm_model(base_url=base_url)
    if not live_model:
        raise RuntimeError(f"No live local VLM model advertised at {base_url}/models")

    kind = str(suspect["kind"])
    neutral_meta: dict[str, Any] = {
        "t": round(float(suspect["t"]), 3),
        "d": round(float(suspect.get("d", 0.2)), 3),
        "note": str(suspect.get("note", midi_to_note_name(int(suspect["midi"])))),
        "midi": int(suspect["midi"]),
    }
    if "idx" in suspect:
        neutral_meta["idx"] = int(suspect["idx"])
    if "merge_idx" in suspect:
        neutral_meta["merge_idx"] = int(suspect["merge_idx"])
        if "t2" in suspect:
            neutral_meta["t2"] = round(float(suspect["t2"]), 3)

    if kind in ("UNISON_SPLINTER", "LOW_CQT_CANDIDATE"):
        edit_action = "DELETE_PHANTOM"
        keep_tok = "REAL_NOTE"
        edit_tok = "GHOST"
        keep_desc = (
            "`REAL_NOTE`: The highlighted pitch is genuinely played by the guitar "
            "at the yellow dashed box (even if quieter than chords around it)."
        )
        edit_desc = (
            "`GHOST`: There is NO distinct played note at this pitch/time (only "
            "empty dark space, background bleed, or a duplicate splinter)."
        )
        task_instr = (
            "Compare the brightness inside the yellow dashed box against the other "
            "cyan notes in the same spectrogram, and compare Audio 1 against the "
            "reference tone in Audio 2."
        )
    elif kind == "POSSIBLE_VIBRATO_SPLIT":
        edit_action = "MERGE_VIBRATO"
        keep_tok = "TWO_PICKS"
        edit_tok = "ONE_HELD"
        keep_desc = (
            "`TWO_PICKS`: Two distinct pick attacks / re-strums occur across the "
            "two highlighted segments."
        )
        edit_desc = (
            "`ONE_HELD`: Only ONE single pick attack occurs; the second segment "
            "is purely continuous sustain/vibrato with no second attack transient."
        )
        task_instr = (
            "Listen closely to Audio 1 at the yellow vertical line and inspect the "
            "spectrogram between the two highlighted notes for a clear second pick "
            "attack transient versus smooth unbroken decay."
        )
    else:
        edit_action = "RESCUE_RIDGE"
        keep_tok = "IGNORE"
        edit_tok = "ADD_NOTE"
        keep_desc = (
            "`IGNORE`: The energy inside the yellow dashed box is harmonic bleed, "
            "reverb tail, or bass/rhythm leakage — NOT a distinct missed guitar note."
        )
        edit_desc = (
            "`ADD_NOTE`: A clear, distinct guitar onset matching Audio 2's pitch is "
            "both clearly heard in Audio 1 and brightly visible inside the yellow box."
        )
        task_instr = (
            "Compare Audio 1 at the yellow vertical line against the exact reference "
            "pitch in Audio 2, and check whether the yellow dashed box contains a "
            "bright, crisp note onset matching neighboring charted notes."
        )

    img_b64 = base64.b64encode(crop_path.read_bytes()).decode("ascii")
    audio_desc = (
        "Audio 1 is the REAL 1.7s guitar clip centered at the yellow vertical line. "
        "Audio 2 is a pure reference guitar tone playing the EXACT target pitch.\n"
        if (real_wav_b64 and probe_wav_b64)
        else ("Audio 1 is the REAL 1.7s guitar clip.\n" if real_wav_b64 else "")
    )

    apply_votes = 0
    keep_votes = 0
    confidences: list[float] = []
    vote_details: list[dict[str, Any]] = []
    audio_used = bool(real_wav_b64)

    for v_i in range(max(1, int(n_votes))):
        swapped = v_i % 2 == 1
        first_opt = edit_desc if swapped else keep_desc
        second_opt = keep_desc if swapped else edit_desc
        verdict_order = (
            f'"{edit_tok}"|"{keep_tok}"' if swapped else f'"{keep_tok}"|"{edit_tok}"'
        )
        temp = 0.15 if v_i < 2 else 0.35

        prompt = (
            "You are a neutral, high-precision guitar tab audio-visual auditor "
            "evaluating the highlighted event inside the yellow dashed box.\n"
            f"{audio_desc}"
            f"{task_instr}\n"
            f"Event coordinates: {json.dumps(neutral_meta)}\n\n"
            f"Possible verdicts:\n- {first_opt}\n- {second_opt}\n\n"
            "Be objective and default to the conservative musical interpretation "
            "when uncertain. First report what you hear and see, set the two boolean "
            "evidence flags, then choose your verdict.\n"
            'Return ONLY JSON: {"audio_observation": "<1 sentence>", '
            '"visual_observation": "<1 sentence>", '
            '"heard_in_audio": true|false, "visible_in_spectrogram": true|false, '
            f'"verdict": {verdict_order}|"ABSTAIN", "confidence": 0.0}}'
        )
        content_parts: list[dict[str, Any]] = [
            {"type": "text", "text": prompt},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{img_b64}"},
            },
        ]
        if audio_used and real_wav_b64:
            content_parts.append(
                {
                    "type": "input_audio",
                    "input_audio": {"data": real_wav_b64, "format": "wav"},
                }
            )
            if probe_wav_b64:
                content_parts.append(
                    {
                        "type": "input_audio",
                        "input_audio": {"data": probe_wav_b64, "format": "wav"},
                    }
                )
        try:
            resp = _post_multimodal_json(
                base_url,
                live_model,
                content_parts,
                temperature=temp,
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
                max_tokens=512,
                timeout_sec=timeout_sec,
            )
        except url_error.HTTPError:
            if audio_used:
                audio_used = False
                resp = _post_multimodal_json(
                    base_url,
                    live_model,
                    content_parts[:2],
                    temperature=temp,
                    enable_thinking=enable_thinking,
                    reasoning_effort=reasoning_effort,
                    max_tokens=512,
                    timeout_sec=timeout_sec,
                )
            else:
                raise

        verdict_raw = str(resp.get("verdict", "")).strip().upper()
        heard_flag = resp.get("heard_in_audio")
        vis_flag = resp.get("visible_in_spectrogram")

        if verdict_raw in (edit_tok, keep_tok):
            voted_edit = verdict_raw == edit_tok
        else:
            raw_choice = str(resp.get("choice", "A")).strip().upper()
            picked_a = raw_choice != "B"
            voted_edit = picked_a if swapped else (not picked_a)
            verdict_raw = edit_tok if voted_edit else keep_tok

        self_consistent = True
        if voted_edit and edit_action == "DELETE_PHANTOM":
            if heard_flag is True and vis_flag is True:
                voted_edit = False
                self_consistent = False
        elif voted_edit and edit_action == "RESCUE_RIDGE":
            if heard_flag is False or vis_flag is False:
                voted_edit = False
                self_consistent = False

        conf = max(0.0, min(1.0, float(resp.get("confidence", 0.7))))
        if voted_edit:
            apply_votes += 1
            confidences.append(conf)
        else:
            keep_votes += 1
        vote_details.append(
            {
                "vote": v_i,
                "swapped": swapped,
                "verdict": verdict_raw,
                "semantic": "EDIT" if voted_edit else "KEEP",
                "heard": heard_flag,
                "visible": vis_flag,
                "self_consistent": self_consistent,
                "confidence": round(conf, 2),
                "audio_obs": str(resp.get("audio_observation", "")),
                "visual_obs": str(resp.get("visual_observation", "")),
            }
        )

    mean_edit_conf = float(np.mean(confidences)) if confidences else 0.0
    decision_edit = apply_votes >= min_votes and mean_edit_conf >= min_confidence
    proposed_edit: dict[str, Any] | None = None
    if decision_edit:
        if edit_action == "DELETE_PHANTOM":
            proposed_edit = {
                "action": "DELETE_PHANTOM",
                "idx": int(suspect["idx"]),
                "votes": apply_votes,
                "confidence": round(mean_edit_conf, 2),
            }
        elif edit_action == "MERGE_VIBRATO":
            proposed_edit = {
                "action": "MERGE_VIBRATO",
                "idx": int(suspect["idx"]),
                "merge_idx": int(suspect["merge_idx"]),
                "votes": apply_votes,
                "confidence": round(mean_edit_conf, 2),
            }
        else:
            proposed_edit = {
                "action": "RESCUE_RIDGE",
                "t": float(suspect["t"]),
                "d": float(suspect.get("d", 0.2)),
                "midi": int(suspect["midi"]),
                "votes": apply_votes,
                "confidence": round(mean_edit_conf, 2),
            }

    return {
        "kind": kind,
        "edit_action": edit_action,
        "apply_votes": apply_votes,
        "keep_votes": keep_votes,
        "mean_edit_confidence": round(mean_edit_conf, 2),
        "decision": "EDIT" if decision_edit else "KEEP",
        "audio_attached": audio_used,
        "proposed_edit": proposed_edit,
        "votes": vote_details,
    }


def judge_ab_voicing_debiased(
    notes_current: list[dict[str, Any]],
    notes_challenger: list[dict[str, Any]],
    audio: np.ndarray,
    sample_rate: int,
    start_sec: float,
    end_sec: float,
    out_prefix: Path,
    *,
    real_wav_b64: str | None = None,
    attach_ab_audition_audio: bool = False,
    attach_audio: bool = True,
    prev_box_center: float | None = None,
    next_box_center: float | None = None,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    origin_sec: float = 0.0,
    base_url: str = "http://127.0.0.1:8080/v1",
    model_id: str | None = None,
    n_votes: int = 3,
    min_votes: int = 2,
    timeout_sec: float = 180.0,
) -> dict[str, Any]:
    """Debiased A/B voicing judge that physically swaps Candidate A/B images and audio."""
    live_model = model_id or discover_local_vlm_model(base_url=base_url)
    if not live_model:
        raise RuntimeError(f"No live local VLM model advertised at {base_url}/models")

    img_norm = out_prefix.with_name(out_prefix.name + "_norm.png")
    img_swap = out_prefix.with_name(out_prefix.name + "_swap.png")
    render_ab_voicing_comparison_sheet(
        notes_current,
        notes_challenger,
        audio,
        sample_rate,
        start_sec,
        end_sec,
        img_norm,
        open_midi=open_midi,
        origin_sec=origin_sec,
    )
    render_ab_voicing_comparison_sheet(
        notes_challenger,
        notes_current,
        audio,
        sample_rate,
        start_sec,
        end_sec,
        img_swap,
        open_midi=open_midi,
        origin_sec=origin_sec,
    )
    b64_norm = base64.b64encode(img_norm.read_bytes()).decode("ascii")
    b64_swap = base64.b64encode(img_swap.read_bytes()).decode("ascii")

    effective_real_wav_b64 = real_wav_b64 if attach_audio else None
    aud_cur_path = out_prefix.with_name(out_prefix.name + "_cur_timbre.wav")
    aud_chal_path = out_prefix.with_name(out_prefix.name + "_chal_timbre.wav")
    aud_cur_b64: str | None = None
    aud_chal_b64: str | None = None
    if effective_real_wav_b64 and attach_ab_audition_audio:
        aud_cur_b64 = synthesize_voicing_timbre_wav_b64(
            notes_current,
            start_sec,
            end_sec,
            open_midi=open_midi,
            save_path=aud_cur_path,
        )
        aud_chal_b64 = synthesize_voicing_timbre_wav_b64(
            notes_challenger,
            start_sec,
            end_sec,
            open_midi=open_midi,
            save_path=aud_chal_path,
        )

    boundary_parts: list[str] = []
    if prev_box_center is not None:
        boundary_parts.append(
            f"the immediately preceding phrase was played around fret {prev_box_center:.1f}"
        )
    if next_box_center is not None:
        boundary_parts.append(
            f"the immediately following phrase continues around fret {next_box_center:.1f}"
        )
    continuity_hint = (
        f"Context: {' and '.join(boundary_parts)}; "
        "prefer smooth neck continuity unless the riff clearly shifts register.\n"
        if boundary_parts
        else ""
    )
    is_drop_tuning = (
        len(open_midi) >= 2 and (int(open_midi[1]) - int(open_midi[0])) >= 7
    )
    drop_hint = (
        "Drop-tuning note: stacked same-fret power chords on the two lowest strings "
        "(e.g. 9-9, 7-7, 5-5 on D2+A2) are effortless 1-finger barres and strongly "
        "preferred over stretched 2-finger shapes in rock/punk riffs.\n"
        if is_drop_tuning
        else ""
    )
    ab_audition_used = bool(aud_cur_b64 and aud_chal_b64)
    audio_guide = (
        "Audio 1 is the REAL 4s guitar recording. Audio 2 is a physical string-timbre "
        "simulation of VOICING A, and Audio 3 is a physical string-timbre simulation of "
        "VOICING B (modeling open-string metallic ring vs. warm thicker high-fret strings). "
        "Compare which simulation's tone matches Audio 1 alongside fretboard ergonomics.\n"
        if ab_audition_used
        else (
            "Listen to the guitar audio for string timbre (bright open/thin strings vs warm "
            "mid/high-neck thicker strings) and inspect fret span and string continuity.\n"
        )
    )
    prompt = (
        "You are an expert guitarist choosing between two pitch-identical tablature "
        "fingerings (VOICING A vs VOICING B) shown in the two lower lanes.\n"
        f"{continuity_hint}"
        f"{drop_hint}"
        f"{audio_guide}"
        'Return ONLY JSON: {"timbre_observation": "<1 sentence>", '
        '"ergonomics_observation": "<1 sentence>", "winner": "A"|"B"|"ABSTAIN"}'
    )

    challenger_votes = 0
    votes_semantic: list[str] = []
    observations: list[dict[str, str]] = []
    ballot_log: list[dict[str, Any]] = []
    audio_used = bool(effective_real_wav_b64)

    for v_i in range(max(1, int(n_votes))):
        swapped = v_i % 2 == 1
        img_b64 = b64_swap if swapped else b64_norm
        temp = 0.15 if v_i < 2 else 0.35
        content_parts: list[dict[str, Any]] = [
            {"type": "text", "text": prompt},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{img_b64}"},
            },
        ]
        if audio_used and effective_real_wav_b64:
            content_parts.append(
                {
                    "type": "input_audio",
                    "input_audio": {"data": effective_real_wav_b64, "format": "wav"},
                }
            )
            if ab_audition_used and aud_cur_b64 and aud_chal_b64:
                aud_a_b64 = aud_chal_b64 if swapped else aud_cur_b64
                aud_b_b64 = aud_cur_b64 if swapped else aud_chal_b64
                content_parts.append(
                    {
                        "type": "input_audio",
                        "input_audio": {"data": aud_a_b64, "format": "wav"},
                    }
                )
                content_parts.append(
                    {
                        "type": "input_audio",
                        "input_audio": {"data": aud_b_b64, "format": "wav"},
                    }
                )
        ballot_start = perf_counter()
        try:
            resp = _post_multimodal_json(
                base_url,
                live_model,
                content_parts,
                temperature=temp,
                max_tokens=512,
                timeout_sec=timeout_sec,
            )
        except (ValueError, KeyError, IndexError):
            resp = {}
        except (
            url_error.HTTPError,
            url_error.URLError,
            ConnectionResetError,
            OSError,
        ) as exc:
            if not discover_local_vlm_model(base_url=base_url, timeout_sec=3.0):
                raise RuntimeError(
                    f"Local VLM server at {base_url} became unreachable during A/B voicing review: {exc}"
                ) from exc
            if ab_audition_used:
                ab_audition_used = False
                try:
                    resp = _post_multimodal_json(
                        base_url,
                        live_model,
                        content_parts[:3],
                        temperature=temp,
                        max_tokens=512,
                        timeout_sec=timeout_sec,
                    )
                except (
                    url_error.HTTPError,
                    url_error.URLError,
                    ConnectionResetError,
                    OSError,
                ):
                    audio_used = False
                    resp = _post_multimodal_json(
                        base_url,
                        live_model,
                        content_parts[:2],
                        temperature=temp,
                        max_tokens=512,
                        timeout_sec=timeout_sec,
                    )
            elif audio_used:
                audio_used = False
                resp = _post_multimodal_json(
                    base_url,
                    live_model,
                    content_parts[:2],
                    temperature=temp,
                    max_tokens=512,
                    timeout_sec=timeout_sec,
                )
            else:
                raise
        ballot = _voicing_ballot(resp, swapped)
        ballot["latency_sec"] = round(perf_counter() - ballot_start, 3)
        ballot_log.append(ballot)
        votes_semantic.append(ballot["candidate"] or ballot["disposition"].upper())
        challenger_votes += ballot["candidate"] == "CHALLENGER"
        observations.append(
            {
                "timbre": str(resp.get("timbre_observation", "")),
                "ergonomics": str(resp.get("ergonomics_observation", "")),
            }
        )

    current_votes = votes_semantic.count("CURRENT")
    full_response = challenger_votes + current_votes == len(ballot_log)
    winner = "B" if full_response and challenger_votes >= min_votes else "A"
    is_split = full_response and challenger_votes > 0 and current_votes > 0
    return {
        "winner": winner,
        "challenger_votes": challenger_votes,
        "n_votes": challenger_votes + current_votes,
        "is_split": is_split,
        "votes_semantic": votes_semantic,
        "ballots": ballot_log,
        "audio_attached": audio_used,
        "ab_audition_attached": ab_audition_used,
        "img_norm": str(img_norm),
        "img_swap": str(img_swap),
        "aud_cur_wav": str(aud_cur_path) if aud_cur_path.is_file() else None,
        "aud_chal_wav": str(aud_chal_path) if aud_chal_path.is_file() else None,
        "observations": observations,
    }


def deep_local_audio_vision_polish(
    notes: list[dict[str, Any]],
    audio: np.ndarray,
    sample_rate: int,
    start_sec: float,
    end_sec: float,
    work_dir: Path,
    *,
    auxiliary_candidates: list[Any] | None = None,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    origin_sec: float = 0.0,
    base_url: str = "http://127.0.0.1:8080/v1",
    model_id: str | None = None,
    window_sec: float = 4.0,
    n_votes: int = 3,
    min_votes: int = 2,
    enable_task_a: bool = False,
    enable_ab_voicing: bool = True,
    attach_audio: bool = True,
    attach_ab_audition_audio: bool = False,
    use_binary_suspect_judge: bool = True,
    debiased_ab_tournament: bool = True,
    skip_low_cqt_audit: bool = True,
    max_suspects_per_window: int = 4,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run zoomed 4s Audio+Vision multi-pass consensus polish + debiased A/B tournament."""
    work_dir.mkdir(parents=True, exist_ok=True)
    live_model = model_id or discover_local_vlm_model(base_url=base_url)
    if not live_model:
        raise RuntimeError(f"No live local VLM model advertised at {base_url}/models")

    working = [dict(n) for n in notes]
    window_reports: list[dict[str, Any]] = []
    split_jury_queue: list[dict[str, Any]] = []
    total_accepted = 0
    total_rejected = 0
    total_ab_switches = 0
    audio_attached_any = False
    ab_audition_attached_any = False
    prev_box_center: float | None = None

    t_cur = float(start_sec)
    win_idx = 0
    while t_cur < end_sec - 0.1:
        t_next = min(float(end_sec), t_cur + float(window_sec))
        sheet_png = work_dir / f"zoom_{win_idx:02d}_{t_cur:.1f}s_{t_next:.1f}s.png"
        w_notes = render_two_lane_review_sheet(
            working,
            audio,
            sample_rate,
            t_cur,
            t_next,
            sheet_png,
            open_midi=open_midi,
            title=f"Zoomed Audio+Vision QA #{win_idx}",
            origin_sec=origin_sec,
        )
        if not w_notes:
            t_cur = t_next
            win_idx += 1
            continue

        real_b64 = (
            encode_wav_slice_b64(
                audio, sample_rate, t_cur, t_next, origin_sec=origin_sec
            )
            if attach_audio
            else None
        )
        real_win_wav = work_dir / f"win_{win_idx:02d}_real.wav"
        if real_b64:
            real_win_wav.write_bytes(base64.b64decode(real_b64))

        if enable_task_a:
            suspects = find_suspect_events_in_window(
                w_notes,
                audio,
                sample_rate,
                t_cur,
                t_next,
                auxiliary_candidates=auxiliary_candidates,
                open_midi=open_midi,
                origin_sec=origin_sec,
            )
            if skip_low_cqt_audit:
                suspects = [
                    s for s in suspects if str(s.get("kind", "")) != "LOW_CQT_CANDIDATE"
                ]
            priority = {
                "UNISON_SPLINTER": 0,
                "UNCOVERED_CQT_RIDGE": 1,
                "POSSIBLE_VIBRATO_SPLIT": 2,
                "LOW_CQT_CANDIDATE": 3,
            }
            suspects.sort(key=lambda s: priority.get(str(s["kind"]), 9))
            selected_suspects = suspects[:max_suspects_per_window]
        else:
            selected_suspects = []

        task_a_res: dict[str, Any] = {
            "suspects": len(selected_suspects),
            "accepted": [],
            "rejected": [],
            "suspect_votes": [],
        }
        if selected_suspects:
            if use_binary_suspect_judge:
                agreed_edits: list[dict[str, Any]] = []
                suspect_logs: list[dict[str, Any]] = []
                for s_i, susp in enumerate(selected_suspects):
                    crop_png = (
                        work_dir / f"crop_{win_idx:02d}_s{s_i}_{susp['kind']}.png"
                    )
                    c_start, c_end = render_suspect_micro_crop_sheet(
                        w_notes,
                        susp,
                        audio,
                        sample_rate,
                        crop_png,
                        open_midi=open_midi,
                        origin_sec=origin_sec,
                    )
                    crop_real_b64 = (
                        encode_wav_slice_b64(
                            audio, sample_rate, c_start, c_end, origin_sec=origin_sec
                        )
                        if attach_audio
                        else None
                    )
                    crop_real_wav = crop_png.with_suffix(".wav")
                    if crop_real_b64:
                        crop_real_wav.write_bytes(base64.b64decode(crop_real_b64))
                    probe_note = [
                        {
                            "t": float(susp["t"]),
                            "d": max(0.15, float(susp.get("d", 0.25))),
                            "string": 0,
                            "fret": 0,
                            "midi": int(susp["midi"]),
                        }
                    ]
                    crop_probe_b64 = (
                        synthesize_tab_preview_wav_b64(
                            probe_note, c_start, c_end, open_midi=open_midi
                        )
                        if attach_audio
                        else None
                    )
                    sj = judge_single_suspect_debiased(
                        crop_png,
                        susp,
                        real_wav_b64=crop_real_b64,
                        probe_wav_b64=crop_probe_b64,
                        base_url=base_url,
                        model_id=live_model,
                        n_votes=n_votes,
                        min_votes=min_votes,
                    )
                    audio_attached_any = audio_attached_any or bool(
                        sj.get("audio_attached")
                    )
                    is_split = 0 < int(sj["apply_votes"]) < max(1, int(n_votes))
                    sj["crop_png"] = str(crop_png)
                    sj["real_wav"] = (
                        str(crop_real_wav) if crop_real_wav.is_file() else None
                    )
                    sj["suspect"] = susp
                    sj["is_split"] = is_split
                    suspect_logs.append(sj)
                    if is_split:
                        split_jury_queue.append(
                            {
                                "task": "task_a",
                                "window": [round(t_cur, 2), round(t_next, 2)],
                                "crop_png": str(crop_png),
                                "suspect": susp,
                                "edit_action": sj["edit_action"],
                                "primary_apply_votes": int(sj["apply_votes"]),
                                "primary_n_votes": max(1, int(n_votes)),
                                "primary_decision": sj["decision"],
                                "proposed_edit": sj.get("proposed_edit"),
                            }
                        )
                    if sj.get("proposed_edit"):
                        agreed_edits.append(sj["proposed_edit"])

                working, gate = verify_and_apply_vlm_edits(
                    working,
                    w_notes,
                    {"edits": agreed_edits},
                    audio,
                    sample_rate,
                    open_midi=open_midi,
                    origin_sec=origin_sec,
                )
                total_accepted += len(gate["accepted"])
                total_rejected += len(gate["rejected"])
                task_a_res = {
                    "suspects": len(selected_suspects),
                    "proposed_consensus": len(agreed_edits),
                    "accepted": gate["accepted"],
                    "rejected": gate["rejected"],
                    "suspect_votes": suspect_logs,
                }
            else:
                tab_b64 = (
                    synthesize_tab_preview_wav_b64(
                        w_notes, t_cur, t_next, open_midi=open_midi
                    )
                    if attach_audio
                    else None
                )
                cons = review_window_audio_vision_consensus(
                    sheet_png,
                    w_notes,
                    selected_suspects,
                    real_wav_b64=real_b64,
                    tab_wav_b64=tab_b64,
                    base_url=base_url,
                    model_id=live_model,
                    open_midi=open_midi,
                    n_votes=n_votes,
                    min_votes=min_votes,
                )
                audio_attached_any = audio_attached_any or bool(
                    cons.get("audio_attached")
                )
                working, gate = verify_and_apply_vlm_edits(
                    working,
                    w_notes,
                    cons,
                    audio,
                    sample_rate,
                    open_midi=open_midi,
                    origin_sec=origin_sec,
                )
                total_accepted += len(gate["accepted"])
                total_rejected += len(gate["rejected"])
                task_a_res = {
                    "suspects": len(selected_suspects),
                    "audio_attached": cons.get("audio_attached"),
                    "proposed_unique": cons.get("all_proposed_unique", 0),
                    "consensus_edits": len(cons.get("edits", [])),
                    "accepted": gate["accepted"],
                    "rejected": gate["rejected"],
                }

        # Task B: Debiased Multi-Box Voicing Tournament (strictly 100% pitch-exact!)
        task_b_res: dict[str, Any] = {"skipped": True}
        if enable_ab_voicing:
            win_indices = [
                k
                for k, n in enumerate(working)
                if t_cur <= float(n.get("t", n.get("time", 0.0))) < t_next
            ]
            if len(win_indices) >= 4:
                notes_champ = [dict(working[k]) for k in win_indices]
                frets_c = [
                    int(n.get("fret", n.get("f", 0)))
                    for n in notes_champ
                    if int(n.get("fret", n.get("f", 0))) > 0
                ]
                med_c = float(np.median(frets_c)) if frets_c else 3.0
                erg_champ_init = _voicing_ergonomics(notes_champ)
                champ_af_probs = [
                    float(
                        (n.get("audiofret_probs") or {}).get(
                            f"{int(n.get('string', n.get('s', 0)))},{int(n.get('fret', n.get('f', 0)))}",
                            0.0,
                        )
                    )
                    for n in notes_champ
                ]
                is_high_conf_locked = (
                    int(erg_champ_init["span"]) <= 4
                    and (prev_box_center is None or abs(med_c - prev_box_center) <= 2.0)
                    and all(p_af >= 0.88 for p_af in champ_af_probs)
                    and float(np.mean(champ_af_probs)) >= 0.92
                )
                if is_high_conf_locked:
                    candidate_centers = []
                elif debiased_ab_tournament:
                    candidate_centers = [
                        c for c in (2.5, 6.5, 10.5) if abs(c - med_c) >= 2.5
                    ]
                else:
                    candidate_centers = [9.5 if med_c < 6.5 else 3.5]

                tournament_matches: list[dict[str, Any]] = []
                switched_here = False
                for m_i, alt_center in enumerate(candidate_centers):
                    notes_chal = viterbi_decode_fretboard(
                        notes_champ,
                        open_midi=open_midi,
                        preferred_fret_center=alt_center,
                    )
                    diff_cnt = sum(
                        1
                        for a, b in zip(notes_champ, notes_chal)
                        if (
                            int(a.get("string", a.get("s", 0))),
                            int(a.get("fret", a.get("f", 0))),
                        )
                        != (int(b.get("string", 0)), int(b.get("fret", 0)))
                    )
                    erg_a = _voicing_ergonomics(notes_champ)
                    erg_b = _voicing_ergonomics(notes_chal)
                    span_a = int(erg_a["span"])
                    span_b = int(erg_b["span"])
                    pitch_ok = all(
                        open_midi[int(a.get("string", a.get("s", 0)))]
                        + int(a.get("fret", a.get("f", 0)))
                        == open_midi[int(b.get("string", 0))] + int(b.get("fret", 0))
                        for a, b in zip(notes_champ, notes_chal)
                    )
                    zigzag_penalty = (
                        span_a <= 5
                        and int(erg_b["str_changes"]) >= int(erg_a["str_changes"]) + 2
                        and int(erg_b["barre_pairs"]) <= int(erg_a["barre_pairs"])
                    )
                    if diff_cnt < 3 or span_b > 5 or not pitch_ok or zigzag_penalty:
                        continue
                    revision = checked_voicing(
                        working, win_indices, notes_champ, notes_chal, open_midi
                    )
                    if revision is None:
                        continue
                    req_votes = (
                        n_votes
                        if (
                            span_b >= span_a
                            or int(erg_b["str_changes"]) > int(erg_a["str_changes"])
                        )
                        else min_votes
                    )
                    ab_judge = judge_ab_voicing_debiased(
                        notes_champ,
                        notes_chal,
                        audio,
                        sample_rate,
                        t_cur,
                        t_next,
                        work_dir / f"ab_{win_idx:02d}_m{m_i}",
                        real_wav_b64=real_b64,
                        attach_ab_audition_audio=attach_ab_audition_audio,
                        prev_box_center=prev_box_center,
                        open_midi=open_midi,
                        origin_sec=origin_sec,
                        base_url=base_url,
                        model_id=live_model,
                        n_votes=n_votes,
                        min_votes=req_votes,
                    )
                    audio_attached_any = audio_attached_any or bool(
                        ab_judge.get("audio_attached")
                    )
                    ab_audition_attached_any = ab_audition_attached_any or bool(
                        ab_judge.get("ab_audition_attached")
                    )
                    match_rec = {
                        "alt_center": alt_center,
                        "diff_notes": diff_cnt,
                        "erg_a": erg_a,
                        "erg_b": erg_b,
                        "span_b": span_b,
                        "req_votes": req_votes,
                        "real_wav": str(real_win_wav)
                        if real_win_wav.is_file()
                        else None,
                        **ab_judge,
                    }
                    tournament_matches.append(match_rec)
                    if ab_judge.get("is_split"):
                        win_key = list(win_indices)
                        split_jury_queue[:] = [
                            item
                            for item in split_jury_queue
                            if not (
                                item.get("task") == "task_b"
                                and item.get("win_indices") == win_key
                            )
                        ]
                        split_jury_queue.append(
                            {
                                "task": "task_b",
                                "window": [round(t_cur, 2), round(t_next, 2)],
                                "win_indices": win_key,
                                "alt_center": alt_center,
                                "prev_box_center": prev_box_center,
                                "open_midi": list(open_midi),
                                "erg_a": erg_a,
                                "erg_b": erg_b,
                                "req_votes": req_votes,
                                "img_norm": ab_judge.get("img_norm"),
                                "img_swap": ab_judge.get("img_swap"),
                                "primary_challenger_votes": int(
                                    ab_judge["challenger_votes"]
                                ),
                                "primary_n_votes": int(ab_judge["n_votes"]),
                                "primary_winner": ab_judge["winner"],
                                "primary_ballots": ab_judge["ballots"],
                                "notes_current": [
                                    {
                                        "t": round(
                                            float(n.get("t", n.get("time", 0.0))), 4
                                        ),
                                        "d": round(
                                            float(n.get("d", n.get("sus", 0.15))), 4
                                        ),
                                        "string": int(n.get("string", n.get("s", 0))),
                                        "fret": int(n.get("fret", n.get("f", 0))),
                                    }
                                    for n in notes_champ
                                ],
                                "notes_challenger": [
                                    {
                                        "t": round(
                                            float(n.get("t", n.get("time", 0.0))), 4
                                        ),
                                        "d": round(
                                            float(n.get("d", n.get("sus", 0.15))), 4
                                        ),
                                        "string": int(n.get("string", n.get("s", 0))),
                                        "fret": int(n.get("fret", n.get("f", 0))),
                                    }
                                    for n in notes_chal
                                ],
                            }
                        )
                    if ab_judge["winner"] == "B":
                        working = revision
                        notes_champ = [dict(working[k]) for k in win_indices]
                        switched_here = True

                if switched_here:
                    total_ab_switches += 1

                final_frets = [
                    int(n.get("fret", n.get("f", 0)))
                    for n in notes_champ
                    if int(n.get("fret", n.get("f", 0))) > 0
                ]
                prev_box_center = (
                    float(np.median(final_frets)) if final_frets else prev_box_center
                )
                task_b_res = {
                    "skipped": len(tournament_matches) == 0,
                    "switched": switched_here,
                    "final_med_fret": round(prev_box_center, 1)
                    if prev_box_center is not None
                    else 0.0,
                    "matches": tournament_matches,
                }

        window_reports.append(
            {
                "window": [round(t_cur, 2), round(t_next, 2)],
                "notes": len(w_notes),
                "task_a": task_a_res,
                "task_b": task_b_res,
            }
        )
        t_cur = t_next
        win_idx += 1

    if total_ab_switches > 0 and len(working) >= 2:
        for i in range(1, len(working) - 1):
            t_i = float(working[i].get("t", working[i].get("time", 0.0)))
            rel_t = (t_i - float(start_sec)) % float(window_sec)
            if min(rel_t, float(window_sec) - rel_t) > 0.22:
                continue
            f_i = int(working[i].get("fret", working[i].get("f", 0)))
            f_prev = int(working[i - 1].get("fret", working[i - 1].get("f", 0)))
            f_next = int(working[i + 1].get("fret", working[i + 1].get("f", 0)))
            if f_i > 0 and f_prev > 0 and f_next > 0:
                box_nb = 0.5 * (f_prev + f_next)
                if abs(f_i - f_prev) > 4.5 and abs(f_i - f_next) > 4.5:
                    s_i = int(working[i].get("string", working[i].get("s", 0)))
                    midi_i = open_midi[s_i] + f_i
                    cands = [
                        (s, f)
                        for s, f in valid_guitar_positions(midi_i, open_midi)
                        if f > 0
                    ]
                    if cands:
                        best_s, best_f = min(
                            cands, key=lambda sf: abs(float(sf[1]) - box_nb)
                        )
                        if abs(float(best_f) - box_nb) <= 3.0:
                            current = working[i]
                            target = dict(current, string=best_s, fret=best_f)
                            if "s" in target:
                                target["s"] = best_s
                            if "f" in target:
                                target["f"] = best_f
                            revision = checked_voicing(
                                working, [i], [current], [target], open_midi
                            )
                            if revision is not None:
                                working = revision

    queue_path = work_dir / "split_jury_queue.json"
    queue_path.write_text(json.dumps(split_jury_queue, indent=2), encoding="utf-8")

    return working, {
        "model_id": live_model,
        "audio_attached": audio_attached_any,
        "ab_audition_attached": ab_audition_attached_any,
        "windows_reviewed": len(window_reports),
        "total_accepted": total_accepted,
        "total_rejected": total_rejected,
        "total_ab_switches": total_ab_switches,
        "split_jury_count": len(split_jury_queue),
        "split_jury_queue_path": str(queue_path),
        "split_jury_queue": split_jury_queue,
        "windows": window_reports,
    }


def judge_technique_audio_vision(
    crop_path: Path,
    technique_kind: str,
    note_meta: dict[str, Any],
    *,
    real_wav_b64: str | None = None,
    base_url: str = "http://127.0.0.1:8080/v1",
    model_id: str | None = None,
    n_votes: int = 3,
    min_votes: int = 2,
    enable_thinking: bool = False,
    reasoning_effort: str | None = None,
    timeout_sec: float = 120.0,
) -> dict[str, Any]:
    """Run blind swapped-order Audio+Vision voting on a single guitar articulation."""
    live_model = model_id or discover_local_vlm_model(base_url=base_url)
    if not live_model:
        raise RuntimeError(f"No live local VLM model advertised at {base_url}/models")

    tech_norm = technique_kind.lower().strip()
    descriptions = {
        "hammer_on": (
            "HAMMER_ON",
            "`HAMMER_ON`: Smooth ascending legato pitch step on the same string with NO fresh pick transient.",
        ),
        "pull_off": (
            "PULL_OFF",
            "`PULL_OFF`: Smooth descending legato pitch step on the same string with NO fresh pick transient.",
        ),
        "slide": (
            "SLIDE",
            "`SLIDE`: Continuous diagonal pitch glide connecting two frets on the same string (audible/visible slide).",
        ),
        "bend": (
            "BEND",
            "`BEND`: Pitch bends smoothly upward from the starting note (curved upward CQT ridge + audible string bend).",
        ),
        "palm_mute": (
            "PALM_MUTE",
            "`PALM_MUTE`: Short, percussive, damped low-string chug with muted high frequencies.",
        ),
    }
    tech_tok, tech_desc = descriptions.get(
        tech_norm,
        (
            "ARTICULATED",
            "`ARTICULATED`: Clear guitar technique articulation audible and visible at the yellow line.",
        ),
    )
    plain_tok = "PLAIN_PICKED"
    plain_desc = "`PLAIN_PICKED`: An ordinary picked/strummed note without that specific technique."

    img_b64 = base64.b64encode(crop_path.read_bytes()).decode("ascii")
    confirm_votes = 0
    plain_votes = 0
    votes_log: list[dict[str, Any]] = []
    audio_used = bool(real_wav_b64)

    for v_i in range(max(1, int(n_votes))):
        swapped = v_i % 2 == 1
        first_opt = tech_desc if swapped else plain_desc
        second_opt = plain_desc if swapped else tech_desc
        verdict_order = (
            f'"{tech_tok}"|"{plain_tok}"' if swapped else f'"{plain_tok}"|"{tech_tok}"'
        )
        temp = 0.15 if v_i < 2 else 0.35
        media = (
            "the 1.7s real guitar audio and the CQT spectrogram"
            if audio_used
            else "the CQT spectrogram"
        )
        prompt = (
            "You are an expert guitarist auditing the guitar articulation at the "
            f"yellow dashed box using {media}.\n"
            f"Note coordinates: {json.dumps(note_meta)}\n\n"
            f"Possible verdicts:\n- {first_opt}\n- {second_opt}\n\n"
            "Describe the pitch or transient evidence inside the box and what you hear "
            "if audio is supplied. Abstain when the provided evidence is insufficient.\n"
            'Return ONLY JSON: {"audio_observation": "<1 sentence>", '
            '"visual_observation": "<1 sentence>", '
            f'"verdict": {verdict_order}, "confidence": 0.0}}'
        )
        content_parts: list[dict[str, Any]] = [
            {"type": "text", "text": prompt},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{img_b64}"},
            },
        ]
        if audio_used and real_wav_b64:
            content_parts.append(
                {
                    "type": "input_audio",
                    "input_audio": {"data": real_wav_b64, "format": "wav"},
                }
            )
        ballot_start = perf_counter()
        try:
            resp = _post_multimodal_json(
                base_url,
                live_model,
                content_parts,
                temperature=temp,
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
                max_tokens=384,
                timeout_sec=timeout_sec,
            )
        except url_error.HTTPError:
            if audio_used:
                audio_used = False
                resp = _post_multimodal_json(
                    base_url,
                    live_model,
                    content_parts[:2],
                    temperature=temp,
                    enable_thinking=enable_thinking,
                    reasoning_effort=reasoning_effort,
                    max_tokens=384,
                    timeout_sec=timeout_sec,
                )
            else:
                raise
        v_raw = str(resp.get("verdict", "")).strip().upper()
        is_confirmed = v_raw == tech_tok
        if is_confirmed:
            confirm_votes += 1
        elif v_raw == plain_tok:
            plain_votes += 1
        disposition = (
            "verdict"
            if v_raw in (tech_tok, plain_tok)
            else "abstention"
            if v_raw == "ABSTAIN"
            else "pending_response"
        )
        confidence = resp.get("confidence", 0.7)
        votes_log.append(
            {
                "vote": v_i,
                "swapped": swapped,
                "verdict": v_raw,
                "confirmed": is_confirmed,
                "disposition": disposition,
                "latency_sec": round(perf_counter() - ballot_start, 3),
                "confidence": round(max(0.0, min(1.0, confidence)), 2)
                if isinstance(confidence, (int, float))
                else None,
                "audio_obs": str(resp.get("audio_observation", "")),
                "visual_obs": str(resp.get("visual_observation", "")),
            }
        )

    keep_tech = confirm_votes >= min_votes
    return {
        "technique": tech_norm,
        "confirmed": keep_tech,
        "confirm_votes": confirm_votes,
        "plain_votes": plain_votes,
        "audio_attached": audio_used,
        "votes": votes_log,
    }


def adjudicate_techniques_audio_vision(
    notes: list[dict[str, Any]],
    audio: np.ndarray,
    sample_rate: int,
    start_sec: float,
    end_sec: float,
    work_dir: Path,
    *,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    origin_sec: float = 0.0,
    base_url: str = "http://127.0.0.1:8080/v1",
    model_id: str | None = None,
    n_votes: int = 3,
    min_votes: int = 2,
    max_events: int = 16,
    attach_audio: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Verify DSP-proposed guitar technique tags using local Audio+Vision voting."""
    work_dir.mkdir(parents=True, exist_ok=True)
    live_model = model_id or discover_local_vlm_model(base_url=base_url)
    if not live_model:
        raise RuntimeError(f"No live local VLM model advertised at {base_url}/models")

    working = [dict(n) for n in notes]
    from uuid import uuid4

    review_id = uuid4().hex
    target_techs = ("hammer_on", "pull_off", "slide", "bend", "palm_mute")
    candidates: list[tuple[int, str]] = []
    for i, n in enumerate(working):
        nt = float(n.get("t", n.get("time", 0.0)))
        if not (start_sec <= nt < end_sec):
            continue
        techs = list(n.get("techniques") or [])
        for tech in techs:
            if tech in target_techs:
                candidates.append((i, tech))

    if max_events <= 0:
        selected: list[tuple[int, str]] = []
    elif len(candidates) <= max_events:
        selected = list(candidates)
    else:
        seen_sel: set[int] = set()
        selected = []
        for raw_i in np.linspace(0, len(candidates) - 1, max_events, dtype=int):
            sel_i = int(raw_i)
            if sel_i not in seen_sel:
                seen_sel.add(sel_i)
                selected.append(candidates[sel_i])
    confirmed_cnt = 0
    pruned_cnt = 0
    details: list[dict[str, Any]] = []
    split_jury_queue: list[dict[str, Any]] = []
    audio_attached_any = False

    w_all: list[dict[str, Any]] = [
        {
            "idx": i,
            "t": float(n.get("t", n.get("time", 0.0))),
            "d": float(n.get("d", n.get("sus", 0.15))),
            "string": int(n.get("string", n.get("s", 0))),
            "fret": int(n.get("fret", n.get("f", 0))),
            "midi": int(
                n.get(
                    "midi",
                    open_midi[int(n.get("string", n.get("s", 0)))]
                    + int(n.get("fret", n.get("f", 0))),
                )
            ),
            "noteName": midi_to_note_name(
                int(
                    n.get(
                        "midi",
                        open_midi[int(n.get("string", n.get("s", 0)))]
                        + int(n.get("fret", n.get("f", 0))),
                    )
                )
            ),
        }
        for i, n in enumerate(working)
    ]

    for c_i, (note_idx, tech) in enumerate(selected):
        wn = w_all[note_idx]
        t_wn = float(wn["t"])
        d_wn = float(wn["d"])
        susp = {
            "kind": "TECHNIQUE_AUDIT",
            "idx": note_idx,
            "t": t_wn,
            "d": d_wn,
            "midi": wn["midi"],
            "note": wn["noteName"],
        }
        crop_png = work_dir / f"tech_{c_i:02d}_n{note_idx}_{tech}.png"
        c_start, c_end = render_suspect_micro_crop_sheet(
            w_all,
            susp,
            audio,
            sample_rate,
            crop_png,
            open_midi=open_midi,
            origin_sec=origin_sec,
        )
        real_b64 = (
            encode_wav_slice_b64(
                audio, sample_rate, c_start, c_end, origin_sec=origin_sec
            )
            if attach_audio
            else None
        )
        crop_wav = crop_png.with_suffix(".wav")
        if real_b64:
            crop_wav.write_bytes(base64.b64decode(real_b64))
        note_meta = {
            "idx": note_idx,
            "t": round(t_wn, 3),
            "d": round(d_wn, 3),
            "string": wn["string"],
            "fret": wn["fret"],
            "midi": wn["midi"],
            "note": wn["noteName"],
        }
        res = judge_technique_audio_vision(
            crop_png,
            tech,
            note_meta,
            real_wav_b64=real_b64,
            base_url=base_url,
            model_id=live_model,
            n_votes=n_votes,
            min_votes=min_votes,
        )
        audio_attached_any = audio_attached_any or bool(res.get("audio_attached"))
        full_response = int(res["confirm_votes"]) + int(res["plain_votes"]) == max(
            1, int(n_votes)
        )
        is_split = (
            full_response
            and int(res["confirm_votes"]) > 0
            and int(res["plain_votes"]) > 0
        )
        if is_split:
            event_id = f"{review_id}-{note_idx}"
            working[note_idx]["review_event_id"] = event_id
            split_jury_queue.append(
                {
                    "task": "task_c",
                    "note_idx": note_idx,
                    "t": round(t_wn, 3),
                    "technique": tech,
                    "review_event_id": event_id,
                    "technique_payload": {
                        key: notes[note_idx][key]
                        for key in (
                            "bend_points",
                            "bend_value",
                            "bnv",
                            "bn",
                            "slide_to_fret",
                            "sl",
                            "ho",
                            "po",
                            "pm",
                            "vb",
                        )
                        if key in notes[note_idx]
                    },
                    "note_meta": note_meta,
                    "crop_png": str(crop_png),
                    "real_wav": str(crop_wav) if crop_wav.is_file() else None,
                    "primary_confirm_votes": int(res["confirm_votes"]),
                    "primary_n_votes": max(1, int(n_votes)),
                    "primary_confirmed": bool(res["confirmed"]),
                }
            )
        if full_response and res["confirmed"]:
            confirmed_cnt += 1
            working[note_idx]["technique_vlm_verified"] = True
        elif full_response:
            pruned_cnt += 1
            cur_techs = [
                t_name
                for t_name in list(working[note_idx].get("techniques") or [])
                if t_name != tech
            ]
            if cur_techs:
                working[note_idx]["techniques"] = cur_techs
            else:
                working[note_idx].pop("techniques", None)
            if tech == "slide":
                working[note_idx].pop("slide_to_fret", None)
                working[note_idx].pop("sl", None)
            elif tech == "bend":
                working[note_idx].pop("bend_value", None)
                working[note_idx].pop("bend_points", None)
                working[note_idx].pop("bn", None)
                working[note_idx].pop("bnv", None)
            elif tech == "hammer_on":
                working[note_idx].pop("ho", None)
            elif tech == "pull_off":
                working[note_idx].pop("po", None)
            elif tech == "palm_mute":
                working[note_idx].pop("pm", None)
            elif tech == "vibrato":
                working[note_idx].pop("vb", None)
        details.append(
            {
                "note_idx": note_idx,
                "t": round(t_wn, 3),
                "crop_png": str(crop_png),
                "real_wav": str(crop_wav) if crop_wav.is_file() else None,
                "is_split": is_split,
                **res,
            }
        )

    return working, {
        "model_id": live_model,
        "audio_attached": audio_attached_any,
        "audited": len(selected),
        "confirmed": confirmed_cnt,
        "pruned": pruned_cnt,
        "split_jury_count": len(split_jury_queue),
        "split_jury_queue": split_jury_queue,
        "details": details,
    }


def confirm_tuning_audio_vision(
    audio: np.ndarray,
    sample_rate: int,
    candidate_a_name: str,
    candidate_a_open_midi: list[int] | tuple[int, ...],
    candidate_b_name: str,
    candidate_b_open_midi: list[int] | tuple[int, ...],
    work_dir: Path,
    *,
    start_sec: float = 0.0,
    duration_sec: float = 4.0,
    origin_sec: float = 0.0,
    base_url: str = "http://127.0.0.1:8080/v1",
    model_id: str | None = None,
    n_votes: int = 3,
    attach_audio: bool = True,
    timeout_sec: float = 120.0,
) -> dict[str, Any]:
    """Disambiguate two borderline guitar tuning candidates using low-register CQT + audio."""
    work_dir.mkdir(parents=True, exist_ok=True)
    live_model = model_id or discover_local_vlm_model(base_url=base_url)
    if not live_model:
        raise RuntimeError(f"No live local VLM model advertised at {base_url}/models")

    end_sec = start_sec + max(1.5, float(duration_sec))
    db, _flux, hop_sec = compute_stereo_cqt_and_flux(audio, sample_rate)
    times = origin_sec + np.arange(db.shape[1], dtype=np.float32) * hop_sec
    mask = (times >= start_sec) & (times <= end_sec)

    sheet_path = work_dir / "tuning_low_register_audit.png"
    fig, ax = plt.subplots(figsize=(11.0, 4.6), layout="constrained")
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#090d12")
    ax.tick_params(colors="#c9d1d9")
    for spine in ax.spines.values():
        spine.set_color("#30363d")

    if np.any(mask):
        t_sub = times[mask]
        ax.imshow(
            db[:, mask],
            origin="lower",
            aspect="auto",
            cmap="magma",
            vmin=-44,
            vmax=0,
            extent=(float(t_sub[0]), float(t_sub[-1]), 35.5, 95.5),
        )
    low_a = int(candidate_a_open_midi[0])
    low_b = int(candidate_b_open_midi[0])
    if np.any(mask) and low_b < low_a:
        bin_b = low_b - 36
        if 0 <= bin_b < db.shape[0]:
            sub_e2_peak = float(np.max(db[bin_b, mask]))
            if sub_e2_peak < -22.0:
                plt.close(fig)
                return {
                    "winner_name": candidate_a_name,
                    "winner_open_midi": list(candidate_a_open_midi),
                    "votes_a": n_votes,
                    "votes_b": 0,
                    "audio_attached": False,
                    "short_circuit": f"no_sub_e2_energy_peak={sub_e2_peak:.1f}dB",
                    "votes": [],
                }
    ax.axhline(
        low_a,
        color="#58a6ff",
        lw=1.8,
        ls="--",
        label=f"{candidate_a_name} low={midi_to_note_name(low_a)} ({low_a})",
    )
    ax.axhline(
        low_b,
        color="#f2cc60",
        lw=1.8,
        ls=":",
        label=f"{candidate_b_name} low={midi_to_note_name(low_b)} ({low_b})",
    )
    ax.set_ylim(35.5, 56.5)
    ax.set_xlim(start_sec, end_sec)
    ax.set_ylabel("MIDI Pitch (Low Register)", color="#e6edf3", fontweight="bold")
    ax.set_xlabel("Song Time (seconds)", color="#e6edf3", fontweight="bold")
    ax.set_title(
        f"LOW-REGISTER TUNING AUDIT ({start_sec:.1f}s - {end_sec:.1f}s)",
        loc="left",
        color="#f0f6fc",
        fontsize=11,
        fontweight="bold",
    )
    ax.legend(
        loc="upper right",
        facecolor="#161b22",
        edgecolor="#30363d",
        labelcolor="#f0f6fc",
    )
    fig.savefig(sheet_path, dpi=125, facecolor=fig.get_facecolor())
    plt.close(fig)

    img_b64 = base64.b64encode(sheet_path.read_bytes()).decode("ascii")
    real_b64 = (
        encode_wav_slice_b64(
            audio, sample_rate, start_sec, end_sec, origin_sec=origin_sec
        )
        if attach_audio
        else None
    )

    votes_a = 0
    votes_b = 0
    vote_logs: list[dict[str, Any]] = []
    audio_used = bool(real_b64)
    tok_a = candidate_a_name.upper().replace(" ", "_")
    tok_b = candidate_b_name.upper().replace(" ", "_")

    for v_i in range(max(1, int(n_votes))):
        swapped = v_i % 2 == 1
        opt1 = (
            f"`{tok_b}`: {candidate_b_name} (lowest open string MIDI {low_b}, yellow dotted line)"
            if swapped
            else f"`{tok_a}`: {candidate_a_name} (lowest open string MIDI {low_a}, blue dashed line)"
        )
        opt2 = (
            f"`{tok_a}`: {candidate_a_name} (lowest open string MIDI {low_a}, blue dashed line)"
            if swapped
            else f"`{tok_b}`: {candidate_b_name} (lowest open string MIDI {low_b}, yellow dotted line)"
        )
        order_str = f'"{tok_b}"|"{tok_a}"' if swapped else f'"{tok_a}"|"{tok_b}"'
        prompt = (
            "You are a guitar tuning specialist inspecting a low-register CQT spectrogram "
            "and matching 4-second guitar audio clip.\n"
            f"Candidate tunings:\n- {opt1}\n- {opt2}\n\n"
            "Check which lowest open-string reference line aligns with the brightest "
            "lowest guitar fundamental ridges AND matches the audible bass/pedal root.\n"
            'Return ONLY JSON: {"observation": "<1 sentence>", '
            f'"tuning": {order_str}, "confidence": 0.0}}'
        )
        content_parts: list[dict[str, Any]] = [
            {"type": "text", "text": prompt},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{img_b64}"},
            },
        ]
        if audio_used and real_b64:
            content_parts.append(
                {
                    "type": "input_audio",
                    "input_audio": {"data": real_b64, "format": "wav"},
                }
            )
        try:
            resp = _post_multimodal_json(
                base_url,
                live_model,
                content_parts,
                temperature=0.15 if v_i < 2 else 0.35,
                max_tokens=384,
                timeout_sec=timeout_sec,
            )
        except url_error.HTTPError:
            if audio_used:
                audio_used = False
                resp = _post_multimodal_json(
                    base_url,
                    live_model,
                    content_parts[:2],
                    temperature=0.15 if v_i < 2 else 0.35,
                    max_tokens=384,
                    timeout_sec=timeout_sec,
                )
            else:
                raise
        picked = str(resp.get("tuning", tok_a)).strip().upper()
        if picked == tok_b:
            votes_b += 1
        else:
            votes_a += 1
        vote_logs.append(
            {
                "vote": v_i,
                "swapped": swapped,
                "picked": picked,
                "observation": str(resp.get("observation", "")),
            }
        )

    winner_name = candidate_b_name if votes_b > votes_a else candidate_a_name
    winner_open = (
        list(candidate_b_open_midi)
        if votes_b > votes_a
        else list(candidate_a_open_midi)
    )
    return {
        "winner_name": winner_name,
        "winner_open_midi": winner_open,
        "votes_a": votes_a,
        "votes_b": votes_b,
        "audio_attached": audio_used,
        "votes": vote_logs,
    }


def _voicing_ballot(response: dict[str, Any], swapped: bool) -> dict[str, Any]:
    display_map = (
        {"A": "CHALLENGER", "B": "CURRENT"}
        if swapped
        else {"A": "CURRENT", "B": "CHALLENGER"}
    )
    verdict = str(response.get("winner", "")).strip().upper()
    candidate = display_map.get(verdict)
    if candidate is not None:
        disposition = "verdict"
    else:
        disposition = "abstention" if verdict == "ABSTAIN" else "pending_response"
    return {
        "display_map": display_map,
        "display_verdict": verdict,
        "candidate": candidate,
        "disposition": disposition,
        "observation": str(response.get("ergonomics_observation", "")),
    }


def jury_queue_items(
    split_queue: list[dict[str, Any]], allowed_tasks: tuple[str, ...]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return deduplicated eligible items and queue entries with missing review assets."""
    allowed = {task.lower().strip() for task in allowed_tasks}
    eligible, missing = [], []
    seen_keys: set[tuple[Any, ...]] = set()
    for idx, item in enumerate(split_queue):
        task = str(item.get("task", "")).lower().strip()
        if allowed and task not in allowed:
            continue
        if task not in ("task_a", "task_b", "task_c"):
            continue
        win_indices = item.get("win_indices")
        if isinstance(win_indices, (list, tuple)) and win_indices:
            dedup_key: tuple[Any, ...] = (
                task,
                "win",
                tuple(int(i) for i in win_indices),
            )
        elif item.get("t") is not None:
            dedup_key = (
                task,
                "t",
                round(float(item["t"]), 3),
                item.get("note_idx"),
                item.get("technique"),
            )
        else:
            dedup_key = (task, "idx", idx)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        assets = ("img_norm", "img_swap") if task == "task_b" else ("crop_png",)
        absent = [key for key in assets if not Path(str(item.get(key) or "")).is_file()]
        if absent:
            missing.append(
                {
                    "queue_index": idx,
                    "task": task,
                    "disposition": "pending_evidence",
                    "missing_assets": absent,
                    "window": item.get("window"),
                    "t": item.get("t"),
                }
            )
        else:
            eligible.append({**item, "queue_index": idx})
    return eligible, missing


def resolve_split_queue_with_vision_jury(
    split_queue: list[dict[str, Any]],
    *,
    base_url: str = "http://127.0.0.1:8080/v1",
    model_id: str | None = None,
    second_votes: int = 2,
    allowed_tasks: tuple[str, ...] = ("task_b", "task_c"),
    enable_thinking: bool = False,
    reasoning_effort: str | None = None,
    timeout_sec: float = 180.0,
) -> dict[str, Any]:
    """Resolve Phase-1 split (2-1) decisions using a second Vision-only local model.

    Designed for sequential dual-model local judging on a single GPU (e.g., Gemma 4 12B
    Audio+Vision in Phase 1 -> Qwen3.8 27B Vision-only via NInfer in Phase 2). Defaults
    to Task B (voicing) and Task C (technique) splits where Vision-only review excels.
    """
    resolutions: list[dict[str, Any]] = []
    eligible, pending = jury_queue_items(split_queue, allowed_tasks)
    live_model = model_id
    if eligible:
        live_model = live_model or discover_local_vlm_model(base_url=base_url)
        if not live_model:
            pending.extend(
                {
                    "queue_index": item["queue_index"],
                    "task": item["task"],
                    "disposition": "pending_response",
                    "error_type": "ModelUnavailable",
                }
                for item in eligible
            )
            eligible = []
    flipped = 0

    for item in eligible:
        assert live_model is not None
        task = str(item.get("task", "")).lower().strip()
        if task == "task_a":
            crop_png = Path(str(item["crop_png"]))
            if not crop_png.is_file():
                continue
            second = judge_single_suspect_debiased(
                crop_png,
                dict(item["suspect"]),
                real_wav_b64=None,
                probe_wav_b64=None,
                base_url=base_url,
                model_id=live_model,
                n_votes=second_votes,
                min_votes=1,
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
                timeout_sec=timeout_sec,
            )
            p_edit = int(item.get("primary_apply_votes", 0))
            p_total = int(item.get("primary_n_votes", 3))
            s_edit = int(second.get("apply_votes", 0))
            tot_edit = p_edit + s_edit
            tot_n = p_total + max(1, int(second_votes))
            jury_decision = "EDIT" if tot_edit * 2 > tot_n else "KEEP"
            was_flipped = jury_decision != str(item.get("primary_decision", "KEEP"))
            if was_flipped:
                flipped += 1
            resolutions.append(
                {
                    **item,
                    "second_model": live_model,
                    "second_apply_votes": s_edit,
                    "second_votes": second.get("votes", []),
                    "jury_edit_votes": tot_edit,
                    "jury_total_votes": tot_n,
                    "jury_decision": jury_decision,
                    "flipped": was_flipped,
                }
            )

        elif task == "task_b":
            img_norm = Path(str(item.get("img_norm", "")))
            img_swap = Path(str(item.get("img_swap", "")))
            if not img_norm.is_file() or not img_swap.is_file():
                continue
            b64_norm = base64.b64encode(img_norm.read_bytes()).decode("ascii")
            b64_swap = base64.b64encode(img_swap.read_bytes()).decode("ascii")
            prev_c = item.get("prev_box_center")
            open_midi = list(item.get("open_midi") or STANDARD_OPEN_MIDI)
            continuity_hint = (
                f"Context: the preceding 4s phrase was played around fret {float(prev_c):.1f}; "
                "prefer smooth neck continuity unless the riff clearly shifts register.\n"
                if prev_c is not None
                else ""
            )
            is_drop = (
                len(open_midi) >= 2 and (int(open_midi[1]) - int(open_midi[0])) >= 7
            )
            drop_hint = (
                "Drop-tuning note: stacked same-fret power chords on the two lowest strings "
                "(e.g. 9-9, 7-7, 5-5 on D2+A2) are effortless 1-finger barres and strongly "
                "preferred over stretched 2-finger shapes.\n"
                if is_drop
                else ""
            )
            prompt = (
                "You are a senior guitarist tie-breaking a split voicing decision between "
                "two pitch-identical tablature fingerings (VOICING A vs VOICING B) shown "
                "below the spectrogram.\n"
                f"{continuity_hint}"
                f"{drop_hint}"
                "Inspect the spectrogram brightness/register alongside fret span, string "
                "continuity, and hand ergonomics.\n"
                'Return ONLY JSON: {"ergonomics_observation": "<1 sentence>", '
                '"winner": "A"|"B"|"ABSTAIN"}'
            )
            s_chal_votes = 0
            s_votes_sem: list[str] = []
            s_obs: list[str] = []
            ballots: list[dict[str, Any]] = []
            for v_i in range(max(1, int(second_votes))):
                swapped = v_i % 2 == 1
                img_b64 = b64_swap if swapped else b64_norm
                content_parts: list[dict[str, Any]] = [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{img_b64}"},
                    },
                ]
                ballot_start = perf_counter()
                try:
                    resp = _post_multimodal_json(
                        base_url,
                        live_model,
                        content_parts,
                        temperature=0.15 if v_i == 0 else 0.25,
                        enable_thinking=enable_thinking,
                        reasoning_effort=reasoning_effort,
                        max_tokens=1024,
                        timeout_sec=timeout_sec,
                    )
                    ballot = _voicing_ballot(resp, swapped)
                except (OSError, ValueError, KeyError, IndexError) as exc:
                    ballot = {
                        **_voicing_ballot({}, swapped),
                        "error_type": type(exc).__name__,
                    }
                ballot["latency_sec"] = round(perf_counter() - ballot_start, 3)
                ballots.append(ballot)
                s_chal_votes += ballot["candidate"] == "CHALLENGER"
                s_votes_sem.append(ballot["candidate"] or ballot["disposition"].upper())
                s_obs.append(ballot["observation"])

            dispositions = {ballot["disposition"] for ballot in ballots}
            if dispositions != {"verdict"}:
                pending.append(
                    {
                        "queue_index": item["queue_index"],
                        "task": task,
                        "window": item.get("window"),
                        "second_ballots": ballots,
                        "disposition": (
                            "pending_response"
                            if "pending_response" in dispositions
                            else "abstention"
                        ),
                    }
                )
                continue

            p_chal = int(item.get("primary_challenger_votes", 0))
            p_total = int(item.get("primary_n_votes", 3))
            tot_chal = p_chal + s_chal_votes
            tot_n = p_total + max(1, int(second_votes))
            strict_needed = int(item.get("req_votes", 2)) >= p_total
            min_jury_chal = (tot_n - 1) if strict_needed else (tot_n // 2 + 1)
            jury_winner = "B" if tot_chal >= min_jury_chal else "A"
            was_flipped = jury_winner != str(item.get("primary_winner", "A"))
            if was_flipped:
                flipped += 1
            resolutions.append(
                {
                    **item,
                    "second_model": live_model,
                    "second_challenger_votes": s_chal_votes,
                    "second_votes_semantic": s_votes_sem,
                    "second_observations": s_obs,
                    "second_ballots": ballots,
                    "jury_challenger_votes": tot_chal,
                    "jury_total_votes": tot_n,
                    "jury_winner": jury_winner,
                    "flipped": was_flipped,
                }
            )

        elif task == "task_c":
            crop_png = Path(str(item.get("crop_png", "")))
            if not crop_png.is_file():
                continue
            try:
                second = judge_technique_audio_vision(
                    crop_png,
                    str(item.get("technique", "")),
                    dict(item.get("note_meta", {})),
                    real_wav_b64=None,
                    base_url=base_url,
                    model_id=live_model,
                    n_votes=second_votes,
                    min_votes=1,
                    enable_thinking=enable_thinking,
                    reasoning_effort=reasoning_effort,
                    timeout_sec=timeout_sec,
                )
            except (OSError, ValueError, KeyError, IndexError) as exc:
                pending.append(
                    {
                        "queue_index": item["queue_index"],
                        "task": task,
                        "t": item.get("t"),
                        "disposition": "pending_response",
                        "error_type": type(exc).__name__,
                    }
                )
                continue
            s_conf = int(second["confirm_votes"])
            if s_conf + int(second["plain_votes"]) != max(1, int(second_votes)):
                pending.append(
                    {
                        "queue_index": item["queue_index"],
                        "task": task,
                        "t": item.get("t"),
                        "second_ballots": second["votes"],
                        "disposition": (
                            "pending_response"
                            if any(
                                v["disposition"] == "pending_response"
                                for v in second["votes"]
                            )
                            else "abstention"
                        ),
                    }
                )
                continue
            p_conf = int(item.get("primary_confirm_votes", 0))
            p_total = int(item.get("primary_n_votes", 3))
            tot_conf = p_conf + s_conf
            tot_n = p_total + max(1, int(second_votes))
            jury_confirmed = tot_conf * 2 > tot_n
            was_flipped = jury_confirmed != bool(item.get("primary_confirmed", False))
            if was_flipped:
                flipped += 1
            resolutions.append(
                {
                    **item,
                    "second_model": live_model,
                    "second_confirm_votes": s_conf,
                    "second_ballots": second["votes"],
                    "jury_confirm_votes": tot_conf,
                    "jury_total_votes": tot_n,
                    "jury_confirmed": jury_confirmed,
                    "flipped": was_flipped,
                }
            )

    return {
        "second_model_id": live_model,
        "resolved_count": len(resolutions),
        "flipped_count": flipped,
        "resolutions": resolutions,
        "unresolved": pending,
        "disposition": (
            "pending"
            if any(p["disposition"].startswith("pending") for p in pending)
            else "reviewed"
            if resolutions
            else "abstention"
            if pending
            else "no_eligible_case"
        ),
    }


from src.ml.vlm_jury_adjudicator import (  # noqa: E402
    apply_vision_jury_voicing_resolutions,
)

__all__ = [
    "adjudicate_techniques_audio_vision",
    "apply_vision_jury_voicing_resolutions",
    "deep_local_audio_vision_polish",
    "discover_local_vlm_model",
    "render_two_lane_review_sheet",
    "resolve_split_queue_with_vision_jury",
    "review_sheet_with_local_vlm",
    "verify_and_apply_vlm_edits",
]
