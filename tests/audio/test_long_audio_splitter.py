from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.audio.long_audio_splitter import (
    ChapterMarker,
    SilenceSpan,
    detect_silences,
    export_audio_segments,
    find_ffmpeg,
    parse_part_selection,
    parse_silencedetect_output,
    parse_timestamps_file,
    parse_timestamps_text,
    plan_long_audio_segments,
    probe_audio_media,
    sanitize_filename_component,
)


class TestTimestampAndCueParsing:
    def test_parses_timestamp_tracklist_formats(self) -> None:
        text = """
        # Live concert setlist
        0:00 Intro Jam
        05:42 - Second Song
        [12:15] Third Track
        Fourth Track 1:02:30
        2:30:00 Past End Ignored
        """
        chapters = parse_timestamps_text(text, total_duration_sec=7200.0)
        assert [c.title for c in chapters] == [
            "Intro Jam",
            "Second Song",
            "Third Track",
            "Fourth Track",
        ]
        assert [c.start_sec for c in chapters] == [0.0, 342.0, 735.0, 3750.0]
        assert chapters[0].end_sec == 342.0
        assert chapters[-1].end_sec == 7200.0

    def test_parses_cue_sheet(self, tmp_path: Path) -> None:
        cue = """
        TITLE "Live Album"
        FILE "live.wav" WAVE
          TRACK 01 AUDIO
            TITLE "Opener"
            INDEX 01 00:00:00
          TRACK 02 AUDIO
            TITLE "Middle Epic"
            INDEX 01 06:30:37
          TRACK 03 AUDIO
            TITLE "Encore"
            INDEX 01 18:00:00
        """
        cue_path = tmp_path / "set.cue"
        cue_path.write_text(cue, encoding="utf-8")
        chapters = parse_timestamps_file(cue_path, total_duration_sec=1500.0)
        assert len(chapters) == 3
        assert chapters[0].title == "Opener"
        assert chapters[1].title == "Middle Epic"
        assert chapters[1].start_sec == pytest.approx(390.493, abs=0.01)
        assert chapters[2].start_sec == 1080.0
        assert chapters[2].end_sec == 1500.0


class TestSilenceParsing:
    def test_parses_ffmpeg_silencedetect_stderr_including_trailing_silence(
        self,
    ) -> None:
        stderr = "\n".join(
            [
                "[silencedetect @ 000001] silence_start: 120.5",
                "[silencedetect @ 000001] silence_end: 122.9 | silence_duration: 2.4",
                "[silencedetect @ 000001] silence_start: 485.0",
                "[silencedetect @ 000001] silence_end: 486.5 | silence_duration: 1.5",
                "[silencedetect @ 000001] silence_start: 718.0",
            ]
        )
        spans = parse_silencedetect_output(stderr, total_duration_sec=720.0)
        assert len(spans) == 3
        assert spans[0].start_sec == 120.5
        assert spans[0].end_sec == 122.9
        assert spans[0].midpoint_sec == pytest.approx(121.7)
        assert spans[2].start_sec == 718.0
        assert spans[2].end_sec == 720.0


class TestPlanLongAudioSegments:
    def test_below_ten_minute_threshold_stays_single_part(self) -> None:
        plans = plan_long_audio_segments(599.0, base_title="Normal Song")
        assert len(plans) == 1
        assert plans[0].start_sec == 0.0
        assert plans[0].end_sec == 599.0
        assert plans[0].title == "Normal Song"
        assert plans[0].split_reason == "below_threshold"

    def test_two_hour_silence_guided_plan_uses_quiet_gaps_and_respects_bounds(
        self,
    ) -> None:
        silences = [
            SilenceSpan(start_sec=t - 1.0, end_sec=t + 1.0, duration_sec=2.0)
            for t in range(350, 7100, 350)
        ]
        plans = plan_long_audio_segments(
            7200.0,
            base_title="Two Hour Live Set",
            split_mode="auto",
            silences=silences,
        )
        assert 18 <= len(plans) <= 22
        assert plans[0].start_sec == 0.0
        assert plans[-1].end_sec == 7200.0
        for prev, curr in zip(plans, plans[1:]):
            assert prev.end_sec == pytest.approx(curr.start_sec, abs=1e-3)
        for plan in plans:
            assert 200.0 <= plan.duration_sec <= 485.0
            assert plan.split_reason == "silence"

    def test_two_hour_fixed_plan_with_overlap_covers_entire_duration(self) -> None:
        plans = plan_long_audio_segments(
            7200.0,
            base_title="Continuous Jam",
            split_mode="fixed",
            target_segment_sec=360.0,
            min_segment_sec=240.0,
            max_segment_sec=480.0,
            overlap_sec=4.0,
        )
        assert len(plans) == 20
        assert plans[0].start_sec == 0.0
        assert plans[-1].end_sec == 7200.0
        assert plans[0].end_sec == pytest.approx(362.0)
        assert plans[1].start_sec == pytest.approx(358.0)
        assert plans[0].title == "Continuous Jam (Part 01 of 20)"
        assert plans[-1].title == "Continuous Jam (Part 20 of 20)"

    def test_chapters_mode_preserves_short_tracks_and_subdivides_long_epic(
        self,
    ) -> None:
        chapters = [
            ChapterMarker(start_sec=0.0, end_sec=300.0, title="Short Opener"),
            ChapterMarker(start_sec=300.0, end_sec=1620.0, title="22-Min Jam"),
            ChapterMarker(start_sec=1620.0, end_sec=1980.0, title="Encore"),
        ]
        silences = [
            SilenceSpan(start_sec=659.0, end_sec=661.0, duration_sec=2.0),
            SilenceSpan(start_sec=1019.0, end_sec=1021.0, duration_sec=2.0),
            SilenceSpan(start_sec=1349.0, end_sec=1351.0, duration_sec=2.0),
        ]
        plans = plan_long_audio_segments(
            1980.0,
            base_title="Concert",
            split_mode="auto",
            chapters=chapters,
            silences=silences,
        )
        assert plans[0].title.endswith("Short Opener")
        assert plans[0].split_reason == "chapter"
        assert plans[-1].title.endswith("Encore")
        assert plans[-1].split_reason == "chapter"
        middle = plans[1:-1]
        assert len(middle) == 4
        assert all("22-Min Jam (Part " in p.title for p in middle)
        assert all(p.duration_sec <= 480.0 for p in middle)

    def test_invalid_arguments_raise_value_error(self) -> None:
        with pytest.raises(ValueError, match="duration"):
            plan_long_audio_segments(0.0, base_title="Empty")
        with pytest.raises(ValueError, match="min_segment_sec"):
            plan_long_audio_segments(
                1200.0,
                base_title="Bad Bounds",
                min_segment_sec=500.0,
                target_segment_sec=360.0,
                max_segment_sec=480.0,
            )
        with pytest.raises(ValueError, match="chapters"):
            plan_long_audio_segments(
                1200.0, base_title="No Chapters", split_mode="chapters"
            )


class TestHelpersAndFfmpegIntegration:
    def test_part_selection_and_filename_sanitization(self) -> None:
        assert parse_part_selection("1-3, 5, 8-9", 10) == {1, 2, 3, 5, 8, 9}
        assert parse_part_selection(None, 4) == {1, 2, 3, 4}
        with pytest.raises(ValueError, match="out of bounds"):
            parse_part_selection("1-5", 4)
        assert sanitize_filename_component("Set 1: Intro / Jam? *live* ") == (
            "Set 1_ Intro _ Jam_ _live_"
        )

    def test_ffmpeg_probe_silence_detect_and_export_round_trip(
        self, tmp_path: Path
    ) -> None:
        try:
            find_ffmpeg()
        except FileNotFoundError:
            pytest.skip("ffmpeg not installed")

        sr = 22050
        t_tone = np.linspace(0.0, 6.0, int(6.0 * sr), endpoint=False, dtype=np.float32)
        tone = 0.25 * np.sin(2.0 * np.pi * 220.0 * t_tone)
        gap = np.zeros(int(2.0 * sr), dtype=np.float32)
        mono = np.concatenate([tone, gap, tone])
        stereo = np.stack([mono, mono], axis=-1)
        src_wav = tmp_path / "long_synthetic.wav"
        sf.write(str(src_wav), stereo, sr, subtype="PCM_16")

        media = probe_audio_media(src_wav)
        assert media.duration_sec == pytest.approx(14.0, abs=0.05)
        assert media.sample_rate == sr
        assert media.channels == 2

        silences = detect_silences(
            src_wav, noise_db=-35.0, min_silence_sec=1.0, total_duration_sec=14.0
        )
        assert len(silences) == 1
        assert silences[0].midpoint_sec == pytest.approx(7.0, abs=0.15)

        plans = plan_long_audio_segments(
            media.duration_sec,
            base_title="Synthetic Epic",
            split_threshold_sec=10.0,
            min_segment_sec=5.0,
            target_segment_sec=7.0,
            max_segment_sec=9.0,
            silences=silences,
        )
        assert len(plans) == 2
        assert plans[0].split_reason == "silence"

        exported = export_audio_segments(src_wav, plans, tmp_path / "segments")
        assert len(exported) == 2
        for seg in exported:
            assert seg.audio_path.is_file()
            info = sf.info(str(seg.audio_path))
            assert info.samplerate == 44100
            assert info.channels == 2
            assert info.duration == pytest.approx(seg.plan.duration_sec, abs=0.1)


def test_unfaded_pcm_segments_rejoin_sample_exactly(tmp_path: Path) -> None:
    try:
        find_ffmpeg()
    except FileNotFoundError:
        pytest.skip("ffmpeg not installed")
    rate = 44100
    samples = np.random.default_rng(5).integers(
        -30000, 30000, (rate * 21, 2), dtype=np.int16
    )
    source = tmp_path / "continuous.wav"
    sf.write(source, samples, rate)
    plans = plan_long_audio_segments(
        21.0,
        base_title="Continuous",
        split_threshold_sec=10,
        min_segment_sec=5,
        target_segment_sec=7,
        max_segment_sec=9,
    )
    parts = export_audio_segments(source, plans, tmp_path / "parts", fade_sec=0)
    assert len(parts) == 3
    for part in parts:
        audio, sr = sf.read(part.audio_path, dtype="int16")
        assert sr == rate
        start = round(part.plan.start_sec * rate)
        end = round(part.plan.end_sec * rate)
        np.testing.assert_array_equal(audio, samples[start:end])
    assert all(a.plan.end_sec == b.plan.start_sec for a, b in zip(parts, parts[1:]))


@pytest.mark.parametrize("ending", ["stall", "cancel"])
@pytest.mark.asyncio
async def test_owned_decoder_stops_inherited_log_writer(
    tmp_path: Path, ending: str
) -> None:
    """An inherited pipe cannot hold cleanup open or affect an unrelated process."""
    import asyncio
    import subprocess
    import sys
    import time

    from src.audio.long_audio_splitter import _media_command
    from src.orchestration.windows_command import run_cancellable_native

    marker = tmp_path / "updates"
    writer = (
        "import sys,time,pathlib\n"
        "log=pathlib.Path(sys.argv[1])\n"
        "for i in range(600):\n"
        "    with log.open('ab') as f: f.write(b'x')\n"
        "    print('out_time_us=1000',flush=True)\n"
        "    time.sleep(0.03)\n"
    )
    parent = (
        "import subprocess,sys; "
        "subprocess.Popen([sys.executable,'-c',sys.argv[1],sys.argv[2]])"
    )
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    task = asyncio.create_task(
        run_cancellable_native(
            _media_command,
            [sys.executable, "-c", parent, writer, str(marker)],
            timeout=12,
            stall_seconds=2,
        )
    )
    try:
        deadline = time.monotonic() + 5
        while not marker.exists():
            assert time.monotonic() < deadline and not task.done()
            await asyncio.sleep(0.02)
        if ending == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            with pytest.raises(subprocess.TimeoutExpired) as caught:
                await task
            assert caught.value.timeout == 2
        snapshot = marker.read_bytes()
        await asyncio.sleep(0.2)
        assert marker.read_bytes() == snapshot
        assert other.poll() is None
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        other.terminate()
        other.wait(timeout=5)


def test_progress_preserves_early_silence_logs(tmp_path: Path) -> None:
    """Silence records preceding the standard diagnostic tail must survive capture."""
    import sys
    from src.audio.long_audio_splitter import _media_command

    script = (
        "import sys,time\n"
        "print('silence_start: 1',file=sys.stderr,flush=True)\n"
        "print('x'*80000,file=sys.stderr,flush=True)\n"
        "for i in range(8):\n"
        "    print('out_time_us='+str(i*500000),flush=True)\n"
        "    time.sleep(0.35)\n"
        "print('silence_end: 3 | silence_duration: 2',file=sys.stderr)\n"
    )
    log = _media_command(
        [sys.executable, "-c", script], timeout=12, stall_seconds=2, cancelled=None
    )
    assert parse_silencedetect_output(log) == [SilenceSpan(1, 3, 2)]


@pytest.mark.parametrize("failure", ["timeout", "short", "cancel"])
def test_failed_replacement_preserves_previous_segment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """Keep the previous WAV until a complete replacement is validated."""
    import asyncio
    import subprocess
    from src.audio import long_audio_splitter as splitter

    src = tmp_path / "source.wav"
    sf.write(src, np.zeros(8000), 8000)
    plans = plan_long_audio_segments(1.0, base_title="fixture")
    destination = tmp_path / "segments"
    monkeypatch.setattr(splitter, "find_ffmpeg", lambda: "ffmpeg")

    def write(cmd: list[str], **kwargs: object) -> str:
        sf.write(cmd[-1], np.zeros((44100, 2)), 44100)
        return ""

    monkeypatch.setattr(splitter, "_media_command", write)
    (first,) = export_audio_segments(src, plans, destination)
    original = first.audio_path.read_bytes()

    def interrupt(cmd: list[str], **kwargs: object) -> str:
        sf.write(cmd[-1], np.ones((4410, 2)), 44100)
        if failure == "timeout":
            raise subprocess.TimeoutExpired(cmd, 1)
        if failure == "cancel":
            raise asyncio.CancelledError
        return ""

    monkeypatch.setattr(splitter, "_media_command", interrupt)
    error = {
        "short": ValueError,
        "timeout": subprocess.TimeoutExpired,
        "cancel": asyncio.CancelledError,
    }
    with pytest.raises(error[failure]):
        export_audio_segments(src, plans, destination, overwrite=True)
    assert list(destination.iterdir()) == [first.audio_path]
    assert first.audio_path.read_bytes() == original


def test_unknown_duration_uses_stream_then_fails_with_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.audio import long_audio_splitter as splitter

    src = tmp_path / "unknown.raw"
    src.write_bytes(b"not audio")
    monkeypatch.setattr(splitter, "find_ffprobe", lambda: "probe")
    monkeypatch.setattr(
        splitter,
        "_media_command",
        lambda *a,
        **kw: '{"format":{"duration":"N/A"},"streams":[{"codec_type":"audio","duration":"600.01"}]}',
    )
    assert probe_audio_media(src).duration_sec == 600.01
    monkeypatch.setattr(
        splitter, "_media_command", lambda *a, **kw: '{"format":{"duration":"N/A"}}'
    )
    with pytest.raises(ValueError, match="seekable WAV"):
        probe_audio_media(src)
