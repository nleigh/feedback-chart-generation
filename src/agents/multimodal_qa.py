from __future__ import annotations

import asyncio
import base64
import json
import math
import os
import re
from collections.abc import Iterator
from typing import Any

import httpx
import soundfile as sf
import torch
from openai import AsyncOpenAI
from pydantic import ValidationError
from src.models.chart import (
    NoteEvent,
    QAChartCorrection,
    QAChartPatch,
    normalize_note_coordinates,
    QA_CONFIDENCE_CONTRACT_VERSION,
)
from src.models.playability import validate_string_intervals
from src.pipeline.gemma_corrector import GemmaCorrector
from src.training.metrics import parse_thinking_response
from src.agents.gbnf_utils import pydantic_to_gbnf
from src.audio.gemma_transport import audio_submission_evidence, prepared_audio_wav
from src.audio.gemma_preprocessing import (
    prepare_gemma_audio,
    PREPROCESSING_CONTRACT_VERSION,
)
from src.agents.gemma_options import thinking_options

_GRAMMAR_DISABLED = False
_PATCH_GRAMMAR: str | None = None
QA_EDIT_CONTRACT_VERSION = "canonical-atomic-qa-edits-v1"
QA_CONTEXT_CONTRACT_VERSION = "qa-read-only-carry-context-v1"


def _patch_grammar() -> str:
    """Return the cached GBNF grammar for QAChartPatch responses."""
    global _PATCH_GRAMMAR
    if _PATCH_GRAMMAR is None:
        _PATCH_GRAMMAR = pydantic_to_gbnf(QAChartPatch)
    return _PATCH_GRAMMAR


def _disable_grammar() -> None:
    """Stop sending GBNF grammars after an endpoint rejects them."""
    global _GRAMMAR_DISABLED
    _GRAMMAR_DISABLED = True


def encode_audio_to_base64(
    audio: torch.Tensor,
    sample_rate: int,
    start_sec: float = 0.0,
    end_sec: float | None = None,
) -> str:
    """Crop in source coordinates and prepare a bounded 16 kHz mono PCM window."""
    if (
        isinstance(sample_rate, bool)
        or not isinstance(sample_rate, int)
        or not 0 < sample_rate <= 192_000
        or audio.ndim != 2
        or not 0 < audio.shape[0] <= 8
        or audio.shape[1] == 0
        or not audio.is_floating_point()
    ):
        raise ValueError("Audio requires channels-by-frames floats and a valid rate")
    duration = audio.shape[1] / sample_rate
    end_sec = duration if end_sec is None else end_sec
    if (
        any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in (start_sec, end_sec)
        )
        or not 0 <= start_sec < end_sec <= duration
    ):
        raise ValueError("Audio window must be finite and within the source duration")
    start_frame = int(start_sec * sample_rate)
    end_frame = audio.shape[1] if end_sec == duration else int(end_sec * sample_rate)
    sliced_audio = audio[:, start_frame:end_frame].detach().cpu().numpy().T
    prepared = prepare_gemma_audio(sliced_audio, sample_rate)
    base64_audio = base64.b64encode(prepared_audio_wav(prepared)).decode("ascii")
    return f"data:audio/wav;base64,{base64_audio}"


def build_openai_payload(
    base64_uri: str,
    system_prompt: str,
    user_prompt: str = "Please analyze the guitar tablature in this audio.",
) -> list[dict[str, Any]]:
    """Formats the base64 audio URI and the hardcoded system prompt into the standard OpenAI messages payload array."""
    raw_b64 = base64_uri.split("base64,")[-1] if "base64," in base64_uri else base64_uri
    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {
                    "type": "input_audio",
                    "input_audio": {"data": raw_b64, "format": "wav"},
                },
                {"type": "text", "text": user_prompt},
            ],
        },
    ]


def extract_local_chart(
    global_notes: list[NoteEvent],
    window_start: float,
    window_end: float,
) -> list[NoteEvent]:
    """
    Translates global notes into a local time window, filtering those outside.
    """
    local_notes = []
    for note in global_notes:
        if window_start <= note.t < window_end:
            local_notes.append(
                NoteEvent.model_validate(
                    {**note.model_dump(), "t": note.t - window_start}
                )
            )
    return local_notes


def extract_carry_in_context(
    global_notes: list[NoteEvent], window_start: float, window_end: float
) -> list[dict[str, Any]]:
    """Expose sustained source notes as read-only context, without new onsets."""
    if (
        not math.isfinite(window_start)
        or not math.isfinite(window_end)
        or window_start < 0
        or window_end <= window_start
    ):
        raise ValueError("QA context window must be finite, positive and ordered")
    context = []
    for index, note in enumerate(global_notes):
        if note.t < window_start < note.t + note.d:
            clipped = NoteEvent.model_validate(
                {
                    **note.model_dump(),
                    "t": 0.0,
                    "d": min(window_end, note.t + note.d) - window_start,
                }
            )
            context.append(
                {
                    "source_note_index": index,
                    "source_time": note.t,
                    "source_duration": note.d,
                    "read_only": True,
                    "clipped_note": clipped.model_dump(),
                }
            )
    return context


def _looks_like_note(value: Any) -> bool:
    """Check whether a mapping carries note fields (t/time, string, fret)."""
    if not isinstance(value, dict):
        return False
    has_time = any(key in value for key in ("t", "time", "time_seconds"))
    return (
        has_time
        and any(key in value for key in ("string", "s"))
        and any(key in value for key in ("fret", "f"))
    )


def coerce_note_dict(value: Any) -> dict[str, Any] | None:
    """Validate canonical coordinate aliases; never guess string indexing or duration."""
    if not isinstance(value, dict):
        return None
    try:
        note = NoteEvent.model_validate(value)
    except (TypeError, ValueError):
        return None
    return note.model_dump(exclude_none=True)


def _coerce_correction_value(value: Any) -> QAChartCorrection | QAChartPatch | None:
    """Wrap one decoded JSON value into a correction, patch, or None."""
    if isinstance(value, str):
        try:
            return _coerce_correction_value(json.loads(value))
        except json.JSONDecodeError:
            return None
    if isinstance(value, dict):
        if any(k in value for k in ("removed_indices", "modifications", "added_notes")):
            try:
                return QAChartPatch.model_validate(value)
            except ValidationError:
                return None
        if "corrections" in value:
            raw = value["corrections"]
            items = raw if isinstance(raw, list) else [raw]
            if not items:
                notes: list[dict[str, Any]] = []
            else:
                coerced = [coerce_note_dict(v) for v in items]
                if any(n is None for n in coerced):
                    return None
                notes = [n for n in coerced if n is not None]
            confidence = value.get("confidence")
            reasoning = value.get("reasoning", "Coerced from model output")
            try:
                return QAChartCorrection(
                    corrections=notes,
                    confidence=confidence,
                    reasoning=str(reasoning),
                )
            except ValidationError:
                return None
        if _looks_like_note(value):
            note = coerce_note_dict(value)
            if note is None:
                return None
            return QAChartCorrection(
                corrections=[note],
                confidence=None,
                reasoning="Coerced single note from model output",
            )
        return None
    if isinstance(value, list):
        if not value:
            return QAChartCorrection(
                corrections=[],
                confidence=None,
                reasoning="Empty correction list from model output",
            )
        coerced = [coerce_note_dict(v) for v in value]
        if any(n is None for n in coerced):
            return None
        return QAChartCorrection(
            corrections=[n for n in coerced if n is not None],
            confidence=None,
            reasoning="Coerced note list from model output",
        )
    return None


def _iter_json_candidates(text: str) -> Iterator[Any]:
    """Yield each balanced JSON object/array embedded anywhere in the text."""
    decoder = json.JSONDecoder()
    index = 0
    while index < len(text):
        if text[index] not in "{[":
            index += 1
            continue
        try:
            value, length = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            index += 1
            continue
        yield value
        index += length


def parse_qa_output(text: str) -> QAChartCorrection | QAChartPatch:
    """Tolerantly parse raw LLM output into a correction or a chart patch.

    Accepts the full wrapper object, a bare single note, a bare list of
    notes, markdown-fenced JSON, a QAChartPatch diff, and JSON embedded in
    surrounding prose. Raises ValueError when no usable chart JSON is found.
    """
    if not text or not str(text).strip():
        raise ValueError("Empty QA model output")
    _, payload = parse_thinking_response(str(text).strip())
    if not payload:
        raise ValueError("Empty QA model output after stripping thought blocks")

    candidates: list[Any] = [payload]
    fenced = re.search(r"```(?:json)?\s*(\{.*\}|\[.*\])\s*```", payload, re.DOTALL)
    if fenced:
        candidates.append(fenced.group(1))
    # Prefer later candidates: reasoning models think out loud and emit the
    # final answer as JSON at the end of the trace. Wrapper objects come
    # before bare fragments so inner notes and empty lists (e.g. a
    # "techniques": [] field) never shadow the full correction object.
    decoded = list(_iter_json_candidates(payload))
    candidates.extend(
        c for c in reversed(decoded) if isinstance(c, dict) and "corrections" in c
    )
    candidates.extend(
        c for c in reversed(decoded) if not (isinstance(c, dict) and "corrections" in c)
    )

    seen: set[str] = set()
    for candidate in candidates:
        key = (
            candidate
            if isinstance(candidate, str)
            else json.dumps(candidate, sort_keys=True, default=str)
        )
        if key in seen:
            continue
        seen.add(key)
        result = _coerce_correction_value(candidate)
        if result is not None:
            return result
    raise ValueError(
        f"No parseable chart JSON found in QA model output: {str(text)[:200]!r}"
    )


def apply_chart_patch(
    local_notes: list[NoteEvent], patch: QAChartPatch
) -> list[NoteEvent]:
    """Apply a QAChartPatch diff to the window-local chart.

    Indices address the original local chart list: modifications apply
    first, then removals, so one bad model edit cannot shift the rest.
    Invalid, duplicate or conflicting indices reject the entire patch. Returns
    independent notes sorted by onset for deterministic downstream merging.
    """
    patch = QAChartPatch.model_validate(patch.model_dump())
    removed = patch.removed_indices
    modified = [mod.index for mod in patch.modifications]
    if any(index >= len(local_notes) for index in [*removed, *modified]):
        raise ValueError("Patch index is outside the original local chart")
    if len(set(removed)) != len(removed) or len(set(modified)) != len(modified):
        raise ValueError("Patch contains duplicate edit indices")
    if set(removed) & set(modified):
        raise ValueError("Patch both removes and modifies the same note")
    notes = [NoteEvent.model_validate(note.model_dump()) for note in local_notes]
    for mod in patch.modifications:
        update: dict[str, Any] = {}
        if mod.string is not None:
            update["string"] = mod.string
        if mod.fret is not None:
            update["fret"] = mod.fret
        if mod.d is not None:
            update["d"] = mod.d
        if not update:
            continue
        if any(
            key in update and update[key] != getattr(notes[mod.index], key)
            for key in ("string", "fret")
        ):
            update["expectedMidi"] = None
        merged = {**notes[mod.index].model_dump(), **update}
        notes[mod.index] = NoteEvent.model_validate(merged)
    for index in sorted(removed, reverse=True):
        notes.pop(index)
    notes.extend(patch.added_notes)
    notes.sort(key=lambda n: (n.t, n.string, n.fret))
    return notes


def process_qa_corrections(
    local_notes: list[NoteEvent],
    window_start: float,
    window_end: float,
    total_duration: float,
    untrusted_margin: float = 1.0,
) -> list[NoteEvent]:
    """
    Filters out untrusted notes near the boundaries and translates local timestamps back to global.
    """
    trusted_notes = []

    # Calculate local trust boundaries
    trust_start = untrusted_margin if window_start > 0.0 else 0.0

    is_last_window = window_end >= total_duration
    trust_end = (
        (window_end - window_start) - untrusted_margin
        if not is_last_window
        else (window_end - window_start)
    )

    for note in local_notes:
        is_trusted = trust_start <= note.t < trust_end
        if is_trusted:
            # Map back to global timeline
            global_t = note.t + window_start

            trusted_notes.append(
                NoteEvent.model_validate({**note.model_dump(), "t": global_t})
            )

    return trusted_notes


def validate_qa_edit_window(
    original_notes: list[NoteEvent],
    corrections: list[NoteEvent],
    window_duration: float,
) -> None:
    """Reject edits outside heard audio while retaining unchanged source sustains."""
    if not math.isfinite(window_duration) or window_duration <= 0:
        raise ValueError("QA window duration must be positive and finite")
    remaining = list(original_notes)
    for note in corrections:
        if note.t >= window_duration:
            raise ValueError("QA onset is outside the supplied audio window")
        if note in remaining:
            remaining.remove(note)
        elif note.t + note.d > window_duration + 1e-9:
            raise ValueError("QA edit extends beyond the supplied audio window")


QA_WINDOW_SEC = 10.0
QA_WINDOW_OVERLAP_SEC = 2.0
MIN_QA_WINDOW_SEC = 1.0
QA_MIN_TOKENS = 1024
QA_TOKEN_CAP = 8192
QA_TOKENS_PER_NOTE = 128
QA_PROSE_ABORT_BASE_CHARS = 2000
QA_PROSE_ABORT_CHARS_PER_NOTE = 100
QA_SILENCE_FLOOR = 0.001
QA_SILENCE_RATIO = 0.05
QA_INFLATION_FACTOR = 3.0


def iter_qa_windows(
    total_duration: float,
    window_size: float = QA_WINDOW_SEC,
    overlap: float = QA_WINDOW_OVERLAP_SEC,
    min_window_sec: float = MIN_QA_WINDOW_SEC,
) -> list[tuple[float, float]]:
    """Split audio into overlapping QA windows, absorbing a trailing sliver.

    A trailing remainder shorter than ``min_window_sec`` is merged into the
    previous window instead of costing a full LLM call for milliseconds of
    audio. A leading window shorter than ``min_window_sec`` (sub-second
    audio) is still returned so no content is silently dropped.
    """
    if total_duration <= 0:
        return []
    step = window_size - overlap
    windows: list[tuple[float, float]] = []
    start = 0.0
    while start < total_duration:
        end = min(start + window_size, total_duration)
        if end - start < min_window_sec and windows:
            prev_start, _ = windows[-1]
            windows[-1] = (prev_start, end)
            break
        windows.append((start, end))
        if end >= total_duration:
            break
        start += step
    return windows or [(0.0, total_duration)]


def window_audio_rms(
    audio: torch.Tensor, sample_rate: int, start_sec: float, end_sec: float
) -> float:
    """Return the RMS level of one audio slice; 0.0 for empty slices."""
    start_frame = max(0, int(start_sec * sample_rate))
    end_frame = max(start_frame, int(end_sec * sample_rate))
    sliced = audio[:, start_frame:end_frame]
    if sliced.numel() == 0:
        return 0.0
    return float(torch.sqrt(torch.mean(sliced.float() ** 2)).item())


def qa_token_budget(local_note_count: int) -> int:
    """Scale the per-window token budget with chart density.

    Sparse windows fail fast on a small budget instead of burning thousands
    of tokens on rambling prose; dense windows get room to conclude.
    """
    return max(
        QA_MIN_TOKENS,
        min(QA_TOKEN_CAP, QA_MIN_TOKENS + QA_TOKENS_PER_NOTE * local_note_count),
    )


def qa_prose_abort_chars(local_note_count: int) -> int:
    """Chars allowed without any JSON brace before the stream is aborted."""
    return QA_PROSE_ABORT_BASE_CHARS + QA_PROSE_ABORT_CHARS_PER_NOTE * local_note_count


async def _consume_qa_stream(
    stream: Any, abort_chars: int | None
) -> tuple[str, str, bool]:
    """Accumulate content/reasoning deltas from a chat completion stream.

    Returns ``(content, reasoning, aborted)``. Aborts early when
    ``abort_chars`` pass without any JSON brace, since reasoning traces that
    never start JSON never conclude it. ``None`` disables the abort: with a
    GBNF grammar active the content is guaranteed valid JSON, so a braceless
    thinking trace must not cancel the call.
    """
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    seen_brace = False
    total_chars = 0
    aborted = False
    iterator = stream.__aiter__()
    try:
        async for chunk in iterator:
            choices = getattr(chunk, "choices", None) or []
            if not choices:
                continue
            delta = getattr(choices[0], "delta", None)
            if delta is None:
                continue
            for attr, parts in (
                ("content", content_parts),
                ("reasoning_content", reasoning_parts),
            ):
                piece = getattr(delta, attr, None) or ""
                if piece:
                    parts.append(piece)
                    total_chars += len(piece)
                    if "{" in piece or "[" in piece:
                        seen_brace = True
            if not seen_brace and abort_chars is not None and total_chars > abort_chars:
                aborted = True
                break
    finally:
        for target, method in ((iterator, "aclose"), (stream, "close")):
            try:
                close = getattr(target, method, None)
                if close is not None:
                    result = close()
                    if asyncio.iscoroutine(result):
                        await result
            except Exception:
                pass
    return "".join(content_parts), "".join(reasoning_parts), aborted


async def is_vllm_service_available(base_url: str, timeout: float = 0.5) -> bool:
    """Check a bounded, nonempty OpenAI model catalog without running inference.

    A catalog establishes discovery compatibility, not modality or QA quality.
    The deadline covers the entire request and response, including slow streams.
    """
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ValueError("Endpoint probe timeout must be positive and finite")
    try:
        models_url = base_url.rstrip("/") + "/models"
        async with asyncio.timeout(timeout):
            async with httpx.AsyncClient(timeout=timeout) as test_client:
                async with test_client.stream(
                    "GET", models_url, headers={"Accept-Encoding": "identity"}
                ) as resp:
                    if resp.status_code != 200:
                        return False
                    if (
                        resp.headers.get("content-encoding", "identity").lower()
                        != "identity"
                    ):
                        return False
                    content = bytearray()
                    async for chunk in resp.aiter_raw():
                        if len(content) + len(chunk) > 64 * 1024:
                            return False
                        content.extend(chunk)
        catalog = json.loads(content)
        if not isinstance(catalog, dict):
            return False
        models = catalog.get("data")
        if not isinstance(models, list) or not models:
            return False
        identifiers = []
        for model in models:
            if not isinstance(model, dict):
                return False
            identifier = model.get("id")
            if not isinstance(identifier, str) or not identifier.strip():
                return False
            identifiers.append(identifier)
        return len(identifiers) == len(set(identifiers))
    except Exception:
        return False


async def resolve_gemma_endpoint(
    candidate_urls: list[str] | None = None,
    timeout: float = 0.5,
    auto_start_daemon: bool = False,
) -> str | None:
    """Return the first candidate with a valid nonempty OpenAI model catalog.

    Discovery is read-only by default. If explicitly requested with
    auto_start_daemon=True and candidate endpoints are unreachable,
    attempts to start the local llama-server daemon if native model files exist.
    """
    if candidate_urls is None:
        urls: list[str] = []
        if env_gemma := os.getenv("GEMMA_API_BASE"):
            urls.append(env_gemma)
        if env_vllm := os.getenv("VLLM_API_BASE"):
            urls.append(env_vllm)
        urls.extend(
            [
                "http://localhost:8080/v1",
                "http://127.0.0.1:8080/v1",
                "http://localhost:8000/v1",
                "http://127.0.0.1:8000/v1",
            ]
        )
    else:
        urls = candidate_urls

    for url in urls:
        if await is_vllm_service_available(url, timeout=timeout):
            return url

    if auto_start_daemon:
        from src.config import resolve_llama_server_executable

        if os.path.isfile(str(resolve_llama_server_executable())):
            try:
                from src.agents.launch_llama_server import launch_llama_server_daemon

                launch_llama_server_daemon()
                for _ in range(5):
                    await asyncio.sleep(0.1)
                    if await is_vllm_service_available(
                        "http://localhost:8080/v1", timeout=0.2
                    ):
                        return "http://localhost:8080/v1"
            except Exception:
                pass

    return None


async def perform_qa_pass(
    audio_path: str,
    chart_json: list[dict[str, Any]],
    probe_service: bool = True,
    base_url: str | None = None,
    model: str = "google/gemma-4-12b-it",
    progress_callback: Any = None,
    qa_timeout_sec: float = 120.0,
    output_dir: str | None = None,
    qa_concurrency: int | None = None,
    confidence_threshold: float = 0.85,
    enable_thinking: bool | None = None,
) -> list[dict[str, Any]]:
    """Refine chart tablature using multimodal Gemma QA pass.

    Loops the overlap algorithm, dispatches HTTP requests via AsyncOpenAI, and
    processes windows with bounded concurrency (default serial) to protect
    servers without parallel slots.
    """
    corrector = GemmaCorrector(enabled=True, confidence_threshold=confidence_threshold)
    template_options = thinking_options(enable_thinking)

    import logging

    qa_logger = logging.getLogger("feedback.qa")

    if base_url is None:
        if probe_service:
            resolved = await resolve_gemma_endpoint()
            if resolved is None:
                qa_logger.warning(
                    "Gemma multimodal service is unreachable (probed candidate endpoints); bypassing QA pass."
                )
                return chart_json
            base_url = resolved
        else:
            base_url = (
                os.getenv("GEMMA_API_BASE")
                or os.getenv("VLLM_API_BASE")
                or "http://localhost:8080/v1"
            )
    elif probe_service and not await is_vllm_service_available(base_url):
        # Try auto-discovery
        resolved = await resolve_gemma_endpoint()
        if resolved is not None:
            base_url = resolved
        else:
            qa_logger.warning(
                "Gemma service is unreachable at %s; bypassing multimodal QA pass.",
                base_url,
            )
            return chart_json

    qa_logger.info(
        "Running Gemma multimodal QA refinement pass using endpoint %s (requested model: %s)...",
        base_url,
        model,
    )
    client = AsyncOpenAI(base_url=base_url, api_key="dummy", timeout=120.0)

    try:
        available_models = await client.models.list()
        if available_models and available_models.data:
            model_ids = [m.id for m in available_models.data]
            if model not in model_ids and model_ids:
                model = model_ids[0]
                qa_logger.info("Using active endpoint model: %s", model)
            owners = {
                str(getattr(m, "owned_by", "") or "") for m in available_models.data
            }
        else:
            owners = set()
    except Exception:
        owners = set()

    # GBNF grammars are a llama.cpp extension: only advertise them to
    # llama.cpp endpoints, and drop back to guided_json on rejection.
    use_grammar = not _GRAMMAR_DISABLED and "llamacpp" in owners

    data, sample_rate = await asyncio.to_thread(sf.read, audio_path, dtype="float32")
    if data.ndim == 1:
        audio_tensor = torch.from_numpy(data).unsqueeze(0)
    else:
        audio_tensor = torch.from_numpy(data).t()
    if (
        audio_tensor.ndim != 2
        or not 0 < audio_tensor.shape[0] <= 8
        or audio_tensor.shape[1] == 0
        or not torch.isfinite(audio_tensor).all()
        or isinstance(sample_rate, bool)
        or not isinstance(sample_rate, int)
        or not 0 < sample_rate <= 192_000
    ):
        raise ValueError(
            "QA audio must contain finite samples with a valid source rate"
        )
    total_duration = audio_tensor.shape[1] / sample_rate

    global_notes: list[NoteEvent] = []
    for n in chart_json:
        if isinstance(n, NoteEvent):
            global_notes.append(n)
        elif isinstance(n, dict):
            global_notes.append(NoteEvent.model_validate(n))

    window_size = QA_WINDOW_SEC
    overlap = QA_WINDOW_OVERLAP_SEC
    qa_windows = iter_qa_windows(total_duration, window_size, overlap)
    total_windows = len(qa_windows)

    all_corrected_notes: list[dict[str, Any]] = []

    with torch.no_grad():
        track_rms = float(torch.sqrt(torch.mean(audio_tensor.float() ** 2)).item())
    silence_threshold = max(QA_SILENCE_FLOOR, QA_SILENCE_RATIO * track_rms)

    async def _emit(event_type: str, data: dict[str, Any]) -> None:
        if progress_callback is None:
            return
        try:
            await progress_callback(event_type, data)
        except Exception:
            pass

    await _emit("qa_backend", {"model": model, "endpoint": base_url})

    def _save_preview(start: float, end: float, index: int) -> str | None:
        if output_dir is None:
            return None
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import numpy as np

            start_frame = int(start * sample_rate)
            end_frame = int(min(end, total_duration) * sample_rate)
            mono = audio_tensor.numpy()
            if mono.ndim == 2:
                mono = mono.mean(axis=0)
            segment = mono[start_frame:end_frame]
            if segment.size < sample_rate:
                return None
            import librosa

            spec = librosa.feature.melspectrogram(y=segment, sr=sample_rate, n_mels=64)
            db = librosa.power_to_db(spec, ref=np.max)
            qa_dir = os.path.join(output_dir, "qa")
            os.makedirs(qa_dir, exist_ok=True)
            path = os.path.join(qa_dir, f"window_{index:03d}.png")
            fig, ax = plt.subplots(figsize=(4, 2))
            ax.imshow(db, origin="lower", aspect="auto")
            ax.set_title(
                f"QA window {index + 1}/{total_windows} ({start:.0f}-{end:.0f}s)"
            )
            ax.set_axis_off()
            fig.tight_layout()
            fig.savefig(path, dpi=80)
            plt.close(fig)
            return path
        except Exception:
            return None

    system_prompt = (
        "Analyze the supplied audio and editable guitar notes. Return one JSON PATCH "
        "with removed_indices, modifications, added_notes, confidence and reasoning. "
        "Use only editable-note indices. Carry-in context is read-only: its clipped "
        "time zero is not a new attack. Do not copy it into added_notes. "
        "Omit unchanged notes; an empty patch makes no edits. If the audio does not "
        "support an edit, leave it unchanged. Return only JSON, without markdown or prose."
    )

    if qa_concurrency is None:
        try:
            concurrency = max(1, int(os.getenv("GEMMA_QA_CONCURRENCY", "1")))
        except ValueError:
            concurrency = 1
    else:
        concurrency = max(1, qa_concurrency)
    slots = asyncio.Semaphore(concurrency)
    preview_lock = asyncio.Lock()

    async def _run_window(
        window_index: int, current_start: float, current_end: float
    ) -> list[dict[str, Any]]:
        """Process one QA window; concurrent windows share nothing mutable."""
        nonlocal use_grammar
        async with slots:
            window_started_at = asyncio.get_running_loop().time()

            await _emit(
                "qa_window",
                {
                    "window_index": window_index,
                    "total_windows": total_windows,
                    "window_start": round(current_start, 2),
                    "window_end": round(current_end, 2),
                    "phase": "started",
                    "progress": 0.75 + 0.17 * (window_index / total_windows),
                },
            )
            async with preview_lock:
                preview_path = await asyncio.to_thread(
                    _save_preview, current_start, current_end, window_index
                )

            base64_uri = encode_audio_to_base64(
                audio_tensor, sample_rate, current_start, current_end
            )

            local_chart = extract_local_chart(global_notes, current_start, current_end)
            carry_context = extract_carry_in_context(
                global_notes, current_start, current_end
            )
            local_chart_json = [
                {
                    **(n.model_dump() if hasattr(n, "model_dump") else n.dict()),
                    "index": i,
                }
                for i, n in enumerate(local_chart)
            ]

            user_prompt = (
                f"Window duration: {current_end - current_start:g} seconds. "
                "Here are the editable notes. Each note has an "
                f"'index' addressing its position in this list:\n{json.dumps(local_chart_json)}\n"
                "Read-only carry-in context from the source chart (source_note_index "
                "is not an editable index):\n"
                f"{json.dumps(carry_context)}\n"
                "Identify missing notes, timing errors, or incorrect frets. "
                "For timing changes use removal plus addition; do not invent a new "
                "onset for a clipped carry-in sustain. "
                "Respond with a PATCH, not the full chart: "
                '{"removed_indices": [note indices to delete], '
                '"modifications": [{"index": i, "fret": f, "string": s, "d": seconds}], '
                '"added_notes": [{"t": seconds from window start, "d": 0.25, '
                '"string": 1, "fret": 5}], '
                '"confidence": 0.9, "reasoning": "brief explanation"}. '
                "Omit unchanged notes entirely; an empty patch means the chart is correct. "
                "Output ONLY the JSON object, with no text before or after it."
            )

            messages = build_openai_payload(base64_uri, system_prompt, user_prompt)
            submitted_audio = audio_submission_evidence(
                base64.b64decode(
                    messages[1]["content"][0]["input_audio"]["data"], validate=True
                )
            )
            submitted_audio["requested_thinking"] = enable_thinking
            submitted_audio["preprocessing_contract_version"] = (
                PREPROCESSING_CONTRACT_VERSION
            )
            submitted_audio["source_sample_rate"] = sample_rate
            submitted_audio["source_start_frame"] = int(current_start * sample_rate)
            submitted_audio["source_end_frame"] = (
                audio_tensor.shape[1]
                if current_end == total_duration
                else int(current_end * sample_rate)
            )

            max_retries = 3
            qa_result = None
            last_exception = None
            output_texts: list[str] = []
            response_kind = "fallback"
            response_chars = 0

            # Near-silent windows carry no notes to correct and no insertions to
            # trust, so skip the LLM call and keep the local chart.
            window_rms = window_audio_rms(
                audio_tensor, sample_rate, current_start, current_end
            )
            skipped_silent = window_rms < silence_threshold

            for attempt in range(0 if skipped_silent else max_retries):
                try:
                    schema_dict = (
                        QAChartPatch.model_json_schema()
                        if hasattr(QAChartPatch, "model_json_schema")
                        else QAChartPatch.schema()
                    )
                    window_tokens = qa_token_budget(len(local_chart))
                    extra_body: dict[str, Any] = {
                        "guided_json": schema_dict,
                        **template_options,
                    }
                    if use_grammar:
                        extra_body["grammar"] = _patch_grammar()
                    submitted_audio["submission_status"] = "attempted"
                    stream = await asyncio.wait_for(
                        client.chat.completions.create(
                            model=model,
                            messages=messages,  # type: ignore[arg-type]
                            response_format={
                                "type": "json_schema",
                                "json_schema": {
                                    "name": "qa_chart_patch",
                                    "schema": schema_dict,
                                },
                            },
                            extra_body=extra_body,
                            temperature=0.0,
                            max_tokens=window_tokens,
                            stream=True,
                        ),
                        timeout=qa_timeout_sec,
                    )
                    (
                        response_content,
                        reasoning_content,
                        stream_aborted,
                    ) = await asyncio.wait_for(
                        _consume_qa_stream(
                            stream,
                            None
                            if use_grammar
                            else qa_prose_abort_chars(len(local_chart)),
                        ),
                        timeout=qa_timeout_sec,
                    )
                    if stream_aborted:
                        raise ValueError(
                            "QA response rambled without JSON; aborted stream early"
                        )

                    output_texts = [
                        t.strip() for t in (response_content, reasoning_content)
                    ]
                    output_texts = [t for t in output_texts if t]
                    if not output_texts:
                        raise ValueError(
                            "LLM response content and reasoning_content are both empty"
                        )

                    qa_result = None
                    for output_text in output_texts:
                        try:
                            parsed = parse_qa_output(output_text)
                            response_chars = sum(len(t) for t in output_texts)
                            if isinstance(parsed, QAChartPatch):
                                response_kind = "patch"
                                applied = apply_chart_patch(local_chart, parsed)
                                qa_result = QAChartCorrection(
                                    corrections=applied,
                                    confidence=parsed.confidence,
                                    reasoning=parsed.reasoning or "Applied chart patch",
                                )
                            else:
                                response_kind = "full"
                                qa_result = parsed
                            break
                        except ValueError:
                            continue
                    if qa_result is None:
                        if output_texts and attempt == 0:
                            messages = [
                                *messages,
                                {
                                    "role": "user",
                                    "content": (
                                        "Your analysis was cut off before the JSON. "
                                        "Output ONLY the JSON patch now, no analysis, "
                                        "no text before or after it."
                                    ),
                                },
                            ]
                            continue
                        raise ValueError(
                            "No parseable chart JSON found in QA model output"
                        )
                    break
                except Exception as e:
                    print(
                        f"QA failed for window {current_start}-{current_end} (attempt {attempt + 1}/{max_retries}): {e}"
                    )
                    if output_texts:
                        print(f"QA raw output snippet: {output_texts[0][:200]!r}")
                    last_exception = e
                    # Fall back to guided_json when an endpoint rejects grammars.
                    import openai

                    if (
                        use_grammar
                        and isinstance(e, openai.BadRequestError)
                        and "grammar" in f"{e}".lower()
                    ):
                        use_grammar = False
                        _disable_grammar()
                        continue
                    # Fast-fail: connection issues, bad requests, and unparseable
                    # outputs all fall back to the local chart immediately instead
                    # of stalling the pipeline with retries across every window.
                    if isinstance(
                        e,
                        (
                            httpx.ConnectError,
                            httpx.TimeoutException,
                            asyncio.TimeoutError,
                            openai.APIConnectionError,
                            openai.APITimeoutError,
                            openai.BadRequestError,
                            ValueError,
                            ValidationError,
                        ),
                    ):
                        break
                    await asyncio.sleep(2**attempt)

            edit_validation_error = None
            if qa_result is not None:
                try:
                    validate_qa_edit_window(
                        local_chart, qa_result.corrections, current_end - current_start
                    )
                    validate_string_intervals(
                        [entry["clipped_note"] for entry in carry_context]
                        + [n.model_dump() for n in qa_result.corrections]
                    )
                except ValueError as exc:
                    edit_validation_error = str(exc)
                    print(
                        f"QA rejected in window {current_start}-{current_end}: {exc}; keeping local chart."
                    )
                    qa_result = QAChartCorrection(
                        corrections=local_chart,
                        confidence=None,
                        reasoning=f"Rejected QA edit: {exc}",
                    )

            if qa_result is None:
                if skipped_silent:
                    print(
                        f"QA skipped near-silent window {current_start}-{current_end} "
                        f"(rms={window_rms:.4f})"
                    )
                else:
                    print(
                        f"QA failed completely after {max_retries} attempts for window {current_start}-{current_end}. Last error: {last_exception}"
                    )
                qa_result = QAChartCorrection(
                    corrections=local_chart,
                    confidence=None,
                    reasoning="Skipped near-silent window"
                    if skipped_silent
                    else "Fallback",
                )
            elif len(local_chart) >= 5 and len(qa_result.corrections) * 2 < len(
                local_chart
            ):
                print(
                    f"QA decimated window {current_start}-{current_end} "
                    f"({len(qa_result.corrections)} vs {len(local_chart)} local notes); "
                    "keeping local chart."
                )
                qa_result = QAChartCorrection(
                    corrections=local_chart,
                    confidence=None,
                    reasoning="Rejected QA decimation",
                )
            elif len(local_chart) >= 5 and len(qa_result.corrections) > (
                QA_INFLATION_FACTOR * len(local_chart)
            ):
                print(
                    f"QA inflated window {current_start}-{current_end} "
                    f"({len(qa_result.corrections)} vs {len(local_chart)} local notes); "
                    "keeping local chart."
                )
                qa_result = QAChartCorrection(
                    corrections=local_chart,
                    confidence=None,
                    reasoning="Rejected QA inflation",
                )

            gated = corrector.apply_corrections(local_chart, qa_result, window_index)
            qa_result.corrections = gated.notes
            decision = gated.decisions[0]
            trusted_notes = process_qa_corrections(
                qa_result.corrections,
                current_start,
                current_end,
                total_duration,
                untrusted_margin=1.0,
            )

            await _emit(
                "qa_window",
                {
                    "window_index": window_index,
                    "total_windows": total_windows,
                    "window_start": round(current_start, 2),
                    "window_end": round(current_end, 2),
                    "phase": "completed",
                    "local_notes": len(local_chart),
                    "corrected_notes": len(trusted_notes),
                    "confidence": qa_result.confidence,
                    "confidence_contract_version": QA_CONFIDENCE_CONTRACT_VERSION,
                    "confidence_threshold": confidence_threshold,
                    "audio_evidence": submitted_audio,
                    "correction_status": decision.status,
                    "edit_contract_version": QA_EDIT_CONTRACT_VERSION,
                    "context_contract_version": QA_CONTEXT_CONTRACT_VERSION,
                    "carry_in_notes": len(carry_context),
                    "edit_validation_error": edit_validation_error,
                    "gate_reason": decision.reason,
                    "skipped_silent": skipped_silent,
                    "response_kind": response_kind,
                    "response_chars": response_chars,
                    "elapsed_sec": round(
                        asyncio.get_running_loop().time() - window_started_at, 1
                    ),
                    "preview": os.path.basename(preview_path) if preview_path else None,
                    "progress": 0.75 + 0.17 * ((window_index + 1) / total_windows),
                },
            )
            return [
                n.model_dump() if hasattr(n, "model_dump") else n.dict()
                for n in trusted_notes
            ]

    window_results = await asyncio.gather(
        *(
            _run_window(index, start, end)
            for index, (start, end) in enumerate(qa_windows)
        )
    )
    for notes in window_results:
        all_corrected_notes.extend(notes)
    # Sort notes by time globally
    all_corrected_notes.sort(key=lambda x: float(x.get("t", x.get("time", 0.0))))
    await client.close()

    result_notes: list[dict[str, Any]] = []
    for note in all_corrected_notes:
        canonical = NoteEvent.model_validate(note)
        note_dict = normalize_note_coordinates(note)
        note_dict["t"] = canonical.t
        note_dict["d"] = canonical.d
        result_notes.append(note_dict)

    try:
        validate_string_intervals(result_notes)
    except ValueError:
        qa_logger.warning(
            "Merged QA windows contain string conflicts; keeping the original chart."
        )
        validate_string_intervals(chart_json)
        return chart_json
    return result_notes
