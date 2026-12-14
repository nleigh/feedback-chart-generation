"""Tests for two-lane visual chart sheets, DSP-gated VLM edits, and new refiner stages."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.ml.lead_tab_refiner import (
    detect_guitar_techniques,
    detect_tuning_and_capo_from_audio,
    merge_vibrato_splinters_and_wobbles,
    prune_black_space_phantoms,
)
from src.ml.visual_chart_reviewer import (
    _extract_json_object,
    render_two_lane_review_sheet,
    verify_and_apply_vlm_edits,
)


def _synth_tone(
    buf: np.ndarray, sr: int, t0: float, dur: float, midi: int, amp: float = 0.35
) -> None:
    i0 = int(round(t0 * sr))
    i1 = min(len(buf), int(round((t0 + dur) * sr)))
    if i1 <= i0:
        return
    t = np.arange(i1 - i0, dtype=np.float32) / sr
    f0 = 440.0 * (2.0 ** ((midi - 69) / 12.0))
    env = np.minimum(1.0, t / 0.008) * np.exp(-1.5 * t)
    buf[i0:i1] += (
        amp
        * env
        * (np.sin(2.0 * np.pi * f0 * t) + 0.4 * np.sin(2.0 * np.pi * 2.0 * f0 * t))
    )


class TestVisualChartReviewerAndNewStages:
    """Verify two-lane sheet rendering, VLM audio verification gate, and new refiner stages."""

    def test_extract_json_strips_think_block(self) -> None:
        raw = (
            "<think>checking spectrogram...</think>\n"
            '```json\n{"summary": "ok", "edits": [{"action": "DELETE_PHANTOM", "idx": 2}]}\n```'
        )
        parsed = _extract_json_object(raw)
        assert parsed["summary"] == "ok"
        assert parsed["edits"][0]["idx"] == 2

    def test_render_sheet_and_vlm_audio_gate_blocks_hallucinations(
        self, tmp_path: Path
    ) -> None:
        sr = 22050
        audio = np.zeros(sr * 4, dtype=np.float32)
        _synth_tone(audio, sr, 0.5, 0.6, 64, amp=0.40)
        _synth_tone(audio, sr, 1.8, 0.5, 66, amp=0.38)

        notes = [
            {"t": 0.50, "d": 0.60, "string": 3, "fret": 9, "midi": 64},
            {"t": 1.25, "d": 0.25, "string": 4, "fret": 10, "midi": 69},
            {"t": 1.80, "d": 0.50, "string": 4, "fret": 7, "midi": 66},
        ]
        sheet_png = tmp_path / "two_lane.png"
        window_notes = render_two_lane_review_sheet(
            notes, audio, sr, 0.0, 4.0, sheet_png, title="Unit Test Sheet"
        )
        assert sheet_png.is_file()
        assert sheet_png.stat().st_size > 10_000
        assert len(window_notes) == 3

        vlm_proposals = {
            "summary": "test proposals",
            "edits": [
                {"action": "DELETE_PHANTOM", "idx": 0, "reason": "hallucinated delete"},
                {"action": "DELETE_PHANTOM", "idx": 1, "reason": "real black space"},
                {
                    "action": "REANCHOR_BOX",
                    "idx": 2,
                    "new_string": 3,
                    "new_fret": 11,
                    "reason": "valid same-pitch reanchor",
                },
                {
                    "action": "REANCHOR_BOX",
                    "idx": 0,
                    "new_string": 3,
                    "new_fret": 10,
                    "reason": "invalid pitch mismatch",
                },
            ],
        }
        updated, gate = verify_and_apply_vlm_edits(
            notes, window_notes, vlm_proposals, audio, sr
        )
        assert len(updated) == 2
        assert updated[0]["midi"] == 64
        assert updated[1]["string"] == 3 and updated[1]["fret"] == 11
        accepted_actions = [a["action"] for a in gate["accepted"]]
        assert accepted_actions == ["DELETE_PHANTOM", "REANCHOR_BOX"]
        assert len(gate["rejected"]) == 2

    def test_tuning_detection_vibrato_merge_and_technique_tagging(self) -> None:
        sr = 22050
        audio = np.zeros(sr * 4, dtype=np.float32)
        _synth_tone(audio, sr, 0.3, 1.0, 38, amp=0.45)
        _synth_tone(audio, sr, 1.5, 1.0, 38, amp=0.45)
        tuning = detect_tuning_and_capo_from_audio(
            audio, sr, notes=[{"t": 0.3, "d": 1.0, "midi": 38}]
        )
        assert tuning["tuning_name"] == "Drop D"
        assert tuning["open_midi"][0] == 38

        lead_wav = np.zeros(sr * 4, dtype=np.float32)
        _synth_tone(lead_wav, sr, 0.5, 0.9, 64, amp=0.40)
        split_notes = [
            {"t": 0.50, "d": 0.25, "string": 3, "fret": 9, "midi": 64},
            {"t": 0.76, "d": 0.45, "string": 3, "fret": 9, "midi": 64},
            {"t": 2.40, "d": 0.30, "string": 4, "fret": 10, "midi": 69},
        ]
        merged, vib_stats = merge_vibrato_splinters_and_wobbles(
            split_notes, lead_wav, sr
        )
        assert vib_stats["merged_vibrato"] == 1
        assert len(merged) == 2
        cleaned, dropped = prune_black_space_phantoms(merged, lead_wav, sr)
        assert dropped == 1
        assert len(cleaned) == 1

        legato_wav = np.zeros(sr * 3, dtype=np.float32)
        _synth_tone(legato_wav, sr, 0.4, 0.35, 62, amp=0.40)
        _synth_tone(legato_wav, sr, 0.76, 0.35, 64, amp=0.35)
        legato_notes = [
            {"t": 0.40, "d": 0.35, "string": 3, "fret": 7, "midi": 62},
            {"t": 0.76, "d": 0.35, "string": 3, "fret": 9, "midi": 64},
        ]
        tagged, tech_counts = detect_guitar_techniques(legato_notes, legato_wav, sr)
        assert len(tagged) == 2
        assert isinstance(tech_counts["hammer_on"], int)

    def test_audio_vision_encoding_suspect_detection_and_ab_sheet(
        self, tmp_path: Path
    ) -> None:
        import base64
        from unittest.mock import patch

        from src.ml.visual_chart_reviewer import (
            encode_wav_slice_b64,
            find_suspect_events_in_window,
            render_ab_voicing_comparison_sheet,
            review_window_audio_vision_consensus,
            synthesize_tab_preview_wav_b64,
        )

        sr = 22050
        audio = np.zeros(sr * 4, dtype=np.float32)
        _synth_tone(audio, sr, 0.5, 0.6, 64, amp=0.40)
        _synth_tone(audio, sr, 1.5, 0.5, 69, amp=0.40)

        notes = [
            {"t": 0.50, "d": 0.60, "string": 3, "fret": 9, "midi": 64},
            {"t": 0.51, "d": 0.015, "string": 4, "fret": 5, "midi": 64},
            {"t": 2.60, "d": 0.25, "string": 4, "fret": 7, "midi": 66},
        ]
        sheet_png = tmp_path / "zoom.png"
        w_notes = render_two_lane_review_sheet(
            notes, audio, sr, 0.0, 4.0, sheet_png, title="Zoom Test"
        )
        wav_b64 = encode_wav_slice_b64(audio, sr, 0.0, 4.0)
        tab_b64 = synthesize_tab_preview_wav_b64(w_notes, 0.0, 4.0)
        assert base64.b64decode(wav_b64)[:4] == b"RIFF"
        assert base64.b64decode(tab_b64)[:4] == b"RIFF"

        suspects = find_suspect_events_in_window(
            w_notes,
            audio,
            sr,
            0.0,
            4.0,
            auxiliary_candidates=[(1.50, 2.00, 69, 0.9)],
        )
        kinds = {s["kind"] for s in suspects}
        assert "UNISON_SPLINTER" in kinds
        assert "LOW_CQT_CANDIDATE" in kinds
        assert "UNCOVERED_CQT_RIDGE" in kinds

        ab_png = tmp_path / "ab.png"
        alt_notes = [
            {"t": 0.50, "d": 0.60, "string": 4, "fret": 5, "midi": 64},
            {"t": 2.60, "d": 0.25, "string": 3, "fret": 11, "midi": 66},
        ]
        render_ab_voicing_comparison_sheet(
            w_notes[:2], alt_notes, audio, sr, 0.0, 4.0, ab_png
        )
        assert ab_png.is_file() and ab_png.stat().st_size > 10_000

        fake_votes = [
            {
                "summary": "v1",
                "edits": [
                    {"action": "DELETE_PHANTOM", "idx": 1},
                    {"action": "DELETE_PHANTOM", "idx": 2},
                ],
            },
            {"summary": "v2", "edits": [{"action": "DELETE_PHANTOM", "idx": 1}]},
            {"summary": "v3", "edits": [{"action": "DELETE_PHANTOM", "idx": 1}]},
        ]
        with patch(
            "src.ml.visual_chart_reviewer._post_multimodal_json",
            side_effect=fake_votes,
        ):
            cons = review_window_audio_vision_consensus(
                sheet_png,
                w_notes,
                suspects,
                real_wav_b64=wav_b64,
                tab_wav_b64=tab_b64,
                model_id="gemma-4-12b-it",
                n_votes=3,
                min_votes=2,
            )
        assert len(cons["edits"]) == 1
        assert cons["edits"][0]["idx"] == 1
        assert cons["edits"][0]["votes"] == 3

    def test_debiased_binary_suspect_judge_and_swapped_ab_tournament(
        self, tmp_path: Path
    ) -> None:
        from unittest.mock import patch

        from src.ml.visual_chart_reviewer import (
            judge_ab_voicing_debiased,
            judge_single_suspect_debiased,
            render_suspect_micro_crop_sheet,
        )

        sr = 22050
        audio = np.zeros(sr * 4, dtype=np.float32)
        _synth_tone(audio, sr, 1.0, 0.5, 64, amp=0.4)
        notes = [
            {"t": 1.0, "d": 0.5, "string": 3, "fret": 9, "midi": 64},
            {"t": 1.01, "d": 0.015, "string": 4, "fret": 5, "midi": 64},
        ]
        sheet = tmp_path / "w.png"
        w_notes = render_two_lane_review_sheet(notes, audio, sr, 0.0, 4.0, sheet)
        suspect = {
            "kind": "UNISON_SPLINTER",
            "idx": 1,
            "t": 1.01,
            "d": 0.015,
            "midi": 64,
            "note": "E4",
        }
        crop = tmp_path / "crop.png"
        c0, c1 = render_suspect_micro_crop_sheet(w_notes, suspect, audio, sr, crop)
        assert crop.is_file() and (c1 - c0) > 1.0

        # Positional-bias trap: if a model always picks "A", swapped Vote 1 cancels Vote 0 & 2 -> KEEP!
        always_a = [
            {
                "audio_observation": "ok",
                "visual_observation": "ok",
                "choice": "A",
                "confidence": 0.9,
            },
            {
                "audio_observation": "ok",
                "visual_observation": "ok",
                "choice": "A",
                "confidence": 0.9,
            },
            {
                "audio_observation": "ok",
                "visual_observation": "ok",
                "choice": "A",
                "confidence": 0.9,
            },
        ]
        with patch(
            "src.ml.visual_chart_reviewer._post_multimodal_json", side_effect=always_a
        ):
            res_bias = judge_single_suspect_debiased(
                crop, suspect, model_id="gemma-4", n_votes=3, min_votes=2
            )
        assert res_bias["apply_votes"] == 1
        assert res_bias["decision"] == "KEEP"

        # True semantic consensus: Vote 0=B (edit), Vote 1=A (edit, swapped!), Vote 2=B (edit) -> 3/3 EDIT!
        true_edit = [
            {
                "audio_observation": "splinter",
                "visual_observation": "dup",
                "choice": "B",
                "confidence": 0.85,
            },
            {
                "audio_observation": "splinter",
                "visual_observation": "dup",
                "choice": "A",
                "confidence": 0.90,
            },
            {
                "audio_observation": "splinter",
                "visual_observation": "dup",
                "choice": "B",
                "confidence": 0.80,
            },
        ]
        with patch(
            "src.ml.visual_chart_reviewer._post_multimodal_json", side_effect=true_edit
        ):
            res_edit = judge_single_suspect_debiased(
                crop, suspect, model_id="gemma-4", n_votes=3, min_votes=2
            )
        assert res_edit["apply_votes"] == 3
        assert res_edit["decision"] == "EDIT"
        assert res_edit["proposed_edit"]["action"] == "DELETE_PHANTOM"

        # Swapped A/B image voicing test: challenger wins B, A(swapped), B -> 3/3 winner B!
        alt = [
            {"t": 1.0, "d": 0.5, "string": 4, "fret": 5, "midi": 64},
            {"t": 1.5, "d": 0.5, "string": 4, "fret": 7, "midi": 66},
        ]
        cur = [
            {"t": 1.0, "d": 0.5, "string": 3, "fret": 9, "midi": 64},
            {"t": 1.5, "d": 0.5, "string": 3, "fret": 11, "midi": 66},
        ]
        ab_votes = [
            {
                "timbre_observation": "warm",
                "ergonomics_observation": "tight",
                "winner": "B",
            },
            {
                "timbre_observation": "warm",
                "ergonomics_observation": "tight",
                "winner": "A",
            },
            {
                "timbre_observation": "warm",
                "ergonomics_observation": "tight",
                "winner": "B",
            },
        ]
        with patch(
            "src.ml.visual_chart_reviewer._post_multimodal_json", side_effect=ab_votes
        ):
            ab_res = judge_ab_voicing_debiased(
                cur, alt, audio, sr, 0.0, 4.0, tmp_path / "ab", model_id="gemma-4"
            )
        assert ab_res["winner"] == "B"
        assert ab_res["challenger_votes"] == 3

    def test_semantic_self_consistency_technique_and_tuning_auditors(
        self, tmp_path: Path
    ) -> None:
        from unittest.mock import patch

        from src.ml.visual_chart_reviewer import (
            adjudicate_techniques_audio_vision,
            confirm_tuning_audio_vision,
            judge_single_suspect_debiased,
            render_suspect_micro_crop_sheet,
        )

        sr = 22050
        audio = np.zeros(sr * 4, dtype=np.float32)
        _synth_tone(audio, sr, 0.5, 0.5, 38, amp=0.45)
        _synth_tone(audio, sr, 1.2, 0.5, 64, amp=0.4)
        notes = [
            {
                "t": 0.5,
                "d": 0.5,
                "string": 0,
                "fret": 0,
                "midi": 38,
                "techniques": ["palm_mute"],
            },
            {
                "t": 1.2,
                "d": 0.5,
                "string": 3,
                "fret": 9,
                "midi": 64,
                "techniques": ["slide"],
            },
        ]
        sheet = tmp_path / "s.png"
        w_notes = render_two_lane_review_sheet(
            notes, audio, sr, 0.0, 4.0, sheet, open_midi=[38, 45, 50, 55, 59, 64]
        )
        susp = {
            "kind": "LOW_CQT_CANDIDATE",
            "idx": 1,
            "t": 1.2,
            "d": 0.5,
            "midi": 64,
            "note": "E4",
        }
        crop = tmp_path / "c.png"
        render_suspect_micro_crop_sheet(
            w_notes, susp, audio, sr, crop, open_midi=[38, 45, 50, 55, 59, 64]
        )

        contradictory = [
            {
                "audio_observation": "clear E4 heard",
                "visual_observation": "bright band",
                "heard_in_audio": True,
                "visible_in_spectrogram": True,
                "verdict": "GHOST",
                "confidence": 0.9,
            }
        ] * 3
        with patch(
            "src.ml.visual_chart_reviewer._post_multimodal_json",
            side_effect=contradictory,
        ):
            res_sc = judge_single_suspect_debiased(
                crop, susp, model_id="gemma-4", n_votes=3, min_votes=2
            )
        assert res_sc["decision"] == "KEEP"
        assert res_sc["apply_votes"] == 0

        tech_responses = [
            {"verdict": "PLAIN_PICKED", "confidence": 0.85},
            {"verdict": "PLAIN_PICKED", "confidence": 0.80},
            {"verdict": "PLAIN_PICKED", "confidence": 0.90},
            {"verdict": "SLIDE", "confidence": 0.92},
            {"verdict": "SLIDE", "confidence": 0.88},
            {"verdict": "SLIDE", "confidence": 0.90},
        ]
        with patch(
            "src.ml.visual_chart_reviewer._post_multimodal_json",
            side_effect=tech_responses,
        ):
            updated_tech, tech_rep = adjudicate_techniques_audio_vision(
                notes,
                audio,
                sr,
                0.0,
                4.0,
                tmp_path / "tech",
                open_midi=[38, 45, 50, 55, 59, 64],
                model_id="gemma-4",
            )
        assert tech_rep["audited"] == 2
        assert tech_rep["confirmed"] == 1
        assert tech_rep["pruned"] == 1
        assert "techniques" not in updated_tech[0]
        assert updated_tech[1]["techniques"] == ["slide"]
        assert updated_tech[1]["technique_vlm_verified"] is True

        tuning_responses = [
            {"tuning": "DROP_D", "observation": "D2 pedal clearly visible"},
            {"tuning": "DROP_D", "observation": "Matches yellow D2 line"},
            {"tuning": "DROP_D", "observation": "Drop D"},
        ]
        with patch(
            "src.ml.visual_chart_reviewer._post_multimodal_json",
            side_effect=tuning_responses,
        ):
            t_res = confirm_tuning_audio_vision(
                audio,
                sr,
                "E Standard",
                [40, 45, 50, 55, 59, 64],
                "Drop D",
                [38, 45, 50, 55, 59, 64],
                tmp_path / "tun",
                model_id="gemma-4",
            )
        assert t_res["winner_name"] == "Drop D"
        assert t_res["winner_open_midi"][0] == 38

    def test_timbre_ab_audition_and_dual_model_vision_jury(
        self, tmp_path: Path
    ) -> None:
        import base64
        import io
        from unittest.mock import patch
        import wave

        from src.ml.visual_chart_reviewer import (
            apply_vision_jury_voicing_resolutions,
            encode_wav_slice_b64,
            judge_ab_voicing_debiased,
            resolve_split_queue_with_vision_jury,
            synthesize_voicing_timbre_wav_b64,
        )

        open_e4 = [{"t": 0.2, "d": 0.8, "string": 5, "fret": 0, "midi": 64}]
        fret14_e4 = [{"t": 0.2, "d": 0.8, "string": 2, "fret": 14, "midi": 64}]
        b64_open = synthesize_voicing_timbre_wav_b64(open_e4, 0.0, 1.5)
        b64_fret = synthesize_voicing_timbre_wav_b64(fret14_e4, 0.0, 1.5)

        def _centroid(b64_wav: str) -> float:
            raw = base64.b64decode(b64_wav)
            with wave.open(io.BytesIO(raw), "rb") as wf:
                sr_w = wf.getframerate()
                pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
            mag = np.abs(np.fft.rfft(pcm.astype(np.float32)))
            freqs = np.fft.rfftfreq(len(pcm), d=1.0 / sr_w)
            return float(np.sum(freqs * mag) / (np.sum(mag) + 1e-8))

        assert _centroid(b64_open) > _centroid(b64_fret) + 120.0

        sr = 22050
        audio = np.zeros(sr * 4, dtype=np.float32)
        _synth_tone(audio, sr, 0.5, 0.6, 64, amp=0.4)
        real_b64 = encode_wav_slice_b64(audio, sr, 0.0, 4.0)

        captured_audio_counts: list[int] = []
        ab_split_votes = [
            {"timbre_observation": "a", "ergonomics_observation": "a", "winner": "A"},
            {"timbre_observation": "b", "ergonomics_observation": "b", "winner": "A"},
            {"timbre_observation": "a", "ergonomics_observation": "a", "winner": "A"},
        ]

        def _fake_post(_url: str, _mid: str, parts: list[dict], **_kw: object) -> dict:
            captured_audio_counts.append(
                sum(1 for p in parts if p.get("type") == "input_audio")
            )
            return ab_split_votes[len(captured_audio_counts) - 1]

        with patch(
            "src.ml.visual_chart_reviewer._post_multimodal_json", side_effect=_fake_post
        ):
            ab_res = judge_ab_voicing_debiased(
                open_e4,
                fret14_e4,
                audio,
                sr,
                0.0,
                4.0,
                tmp_path / "ab_timbre",
                real_wav_b64=real_b64,
                attach_ab_audition_audio=True,
                model_id="gemma-4",
            )
        assert captured_audio_counts == [3, 3, 3]
        assert ab_res["ab_audition_attached"] is True
        assert ab_res["is_split"] is True
        assert ab_res["challenger_votes"] == 1
        assert ab_res["winner"] == "A"

        split_item = {
            "task": "task_b",
            "win_indices": [0],
            "img_norm": ab_res["img_norm"],
            "img_swap": ab_res["img_swap"],
            "req_votes": 2,
            "primary_challenger_votes": 1,
            "primary_n_votes": 3,
            "primary_winner": "A",
            "notes_current": open_e4,
            "notes_challenger": fret14_e4,
        }
        qwen_votes = [
            {"ergonomics_observation": "B cleaner", "winner": "B"},
            {"ergonomics_observation": "A (swapped B) cleaner", "winner": "A"},
        ]
        with patch(
            "src.ml.visual_chart_reviewer._post_multimodal_json", side_effect=qwen_votes
        ):
            jury_out = resolve_split_queue_with_vision_jury(
                [split_item], model_id="qwen3.8-27b", second_votes=2
            )
        assert jury_out["flipped_count"] == 1
        assert jury_out["resolutions"][0]["jury_challenger_votes"] == 3
        assert jury_out["resolutions"][0]["jury_winner"] == "B"

        patched, n_applied = apply_vision_jury_voicing_resolutions(
            open_e4, jury_out["resolutions"]
        )
        assert n_applied == 1
        assert patched[0]["string"] == 2 and patched[0]["fret"] == 14

    def test_phase_safe_stereo_audiofret_soft_priors_and_task_filtering(
        self, tmp_path: Path
    ) -> None:
        from unittest.mock import patch

        from src.audio.multimodal_stem_fusion import phase_safe_stereo_to_mono
        from src.ml.lead_tab_refiner import (
            attach_audiofret_priors,
            viterbi_decode_fretboard,
        )
        from src.ml.visual_chart_reviewer import resolve_split_queue_with_vision_jury

        sr = 16000
        t = np.arange(sr, dtype=np.float32) / sr
        tone = 0.5 * np.sin(2.0 * np.pi * 220.0 * t)
        antiphase = np.stack([tone, -tone], axis=-1)
        mono_fixed, rep = phase_safe_stereo_to_mono(antiphase, sample_rate=sr)
        assert rep["mode"] == "polarity_inverted_sum"
        assert float(np.sqrt(np.mean(mono_fixed**2))) > 0.30

        raw_notes = [
            {"t": 0.50, "d": 0.4, "string": 5, "fret": 0, "midi": 64},
            {"t": 1.00, "d": 0.4, "string": 4, "fret": 5, "midi": 64},
        ]
        priors = [
            {"t": 0.50, "pitch": 64, "probs": {"3,9": 0.96, "5,0": 0.04}},
            {"t": 1.00, "pitch": 64, "probs": {"3,9": 0.96, "4,5": 0.04}},
        ]
        enriched = attach_audiofret_priors(raw_notes, priors)
        assert "audiofret_probs" in enriched[0]
        decoded = viterbi_decode_fretboard(enriched)
        assert decoded[0]["string"] == 3 and decoded[0]["fret"] == 9
        assert decoded[1]["string"] == 3 and decoded[1]["fret"] == 9

        crop = tmp_path / "dummy.png"
        crop.write_bytes(b"png")
        queue = [
            {
                "task": "task_a",
                "crop_png": str(crop),
                "suspect": {"kind": "UNCOVERED_CQT_RIDGE", "t": 1.0, "midi": 64},
                "primary_apply_votes": 1,
                "primary_n_votes": 3,
                "primary_decision": "KEEP",
            },
            {
                "task": "task_c",
                "crop_png": str(crop),
                "technique": "bend",
                "note_meta": {"idx": 0, "t": 1.0, "midi": 64},
                "primary_confirm_votes": 2,
                "primary_n_votes": 3,
                "primary_confirmed": True,
            },
        ]
        with patch(
            "src.ml.visual_chart_reviewer._post_multimodal_json",
            return_value={"verdict": "PLAIN_PICKED", "confidence": 0.9},
        ):
            res = resolve_split_queue_with_vision_jury(
                queue, model_id="qwen3.8-27b", second_votes=2
            )
        assert res["resolved_count"] == 1
        assert res["resolutions"][0]["task"] == "task_c"
        assert res["flipped_count"] == 1

        from src.ml.visual_chart_reviewer import apply_vision_jury_voicing_resolutions

        notes_with_tech = [
            {
                "t": 1.0,
                "d": 0.3,
                "string": 3,
                "fret": 9,
                "midi": 64,
                "techniques": ["bend"],
            }
        ]
        res["resolutions"][0]["note_idx"] = 0
        updated_tech_notes, n_tech_applied = apply_vision_jury_voicing_resolutions(
            notes_with_tech, res["resolutions"]
        )
        assert n_tech_applied == 1
        assert "techniques" not in updated_tech_notes[0]
