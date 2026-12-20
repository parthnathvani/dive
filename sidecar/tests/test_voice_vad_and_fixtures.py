"""Prerecorded WAV fixture tests and VAD latency/CPU checks for sidecar/voice."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from voice.audio import (  # noqa: E402
    AudioStreamConfig,
    MicrophoneStream,
    compute_telemetry,
    iter_audio_frames,
    load_wav_fixture,
)
from voice.vad import SileroVAD, VadState  # noqa: E402


FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "voice"


class TestVoiceAudioFixturesAndVad(unittest.IsolatedAsyncioTestCase):
    """Verify 16 kHz mic streaming, WAV fixture processing, and Silero VAD (< 1% CPU)."""

    async def test_prerecorded_silence_fixture_never_triggers_speech(self) -> None:
        """Goal: 16 kHz VAD must not trigger false speech_start on prerecorded ambient silence."""
        samples, rate = load_wav_fixture(FIXTURES_DIR / "silence_16k.wav", target_sample_rate=16000)
        self.assertEqual(rate, 16000)
        self.assertEqual(len(samples), 16000)

        vad = SileroVAD(threshold=0.5, min_speech_duration_ms=250, min_silence_duration_ms=500)
        await vad.initialize()

        detected_any = False
        ended_any = False
        for frame in iter_audio_frames(samples, sample_rate=16000, frame_samples=vad.frame_size):
            res = await vad.process_frame(frame.samples)
            detected_any = detected_any or res.speech_detected
            ended_any = ended_any or res.speech_ended
            self.assertFalse(res.in_speech)
            self.assertLess(res.confidence, 0.5)

        self.assertFalse(detected_any)
        self.assertFalse(ended_any)
        await vad.shutdown()

    async def test_prerecorded_speech_turn_fixture_detects_start_end_and_preroll(self) -> None:
        """Goal: Detect speech start and speech end from prerecorded speech_turn_16k.wav."""
        samples, rate = load_wav_fixture(FIXTURES_DIR / "speech_turn_16k.wav", target_sample_rate=16000)
        self.assertEqual(rate, 16000)
        self.assertEqual(len(samples), 28800)  # 1.8 s at 16 kHz

        vad = SileroVAD(
            threshold=0.5,
            min_speech_duration_ms=180,
            min_silence_duration_ms=400,
            pre_roll_ms=120,
        )
        await vad.initialize()

        starts = []
        ends = []
        segments = []
        for idx, frame in enumerate(iter_audio_frames(samples, sample_rate=16000, frame_samples=vad.frame_size)):
            res = await vad.process_frame(frame.samples)
            if res.speech_detected:
                starts.append((idx, res.state, res.confidence))
            if res.speech_ended:
                ends.append((idx, res.state))
                if res.segment_samples is not None:
                    segments.append(res.segment_samples)

        self.assertEqual(len(starts), 1)
        self.assertEqual(starts[0][1], VadState.SPEECH_START)
        self.assertGreaterEqual(starts[0][2], 0.5)
        self.assertEqual(len(ends), 1)
        self.assertEqual(ends[0][1], VadState.SPEECH_END)
        self.assertEqual(len(segments), 1)
        # Captured utterance includes speech (~0.8s) + pre-roll + trailing silence (~0.4s)
        self.assertGreater(len(segments[0]), 16000)
        await vad.shutdown()

    async def test_48khz_stereo_wav_normalizes_to_16khz_mono_mic_stream(self) -> None:
        """Goal: Microphone/fixture pipeline normalizes multi-rate stereo audio to 16 kHz mono."""
        samples, rate = load_wav_fixture(
            FIXTURES_DIR / "speech_48k_stereo.wav",
            target_sample_rate=16000,
        )
        self.assertEqual(rate, 16000)
        self.assertEqual(len(samples), 6400)  # 400 ms at 16 kHz

        mic = MicrophoneStream(AudioStreamConfig(sample_rate=16000, channels=1, frame_duration_ms=30, backend="mock"))
        await mic.start()
        mic.push_samples(samples)

        frames = []
        while mic.stats["queuedFrames"] > 0:
            frame = await mic.read_frame(timeout=0.05)
            if frame is not None:
                frames.append(frame)

        self.assertEqual(len(frames), 14)  # ceil(6400 / 480)
        self.assertEqual(frames[0].sample_rate, 16000)
        self.assertEqual(len(frames[0].samples), 480)
        self.assertEqual(len(frames[0].pcm16), 960)
        self.assertIsNotNone(frames[0].telemetry)
        self.assertEqual(len(frames[0].telemetry.bands), 4)
        self.assertGreater(frames[1].telemetry.rms, 0.05)
        await mic.stop()

    async def test_telemetry_distinguishes_speech_from_silence(self) -> None:
        """Goal: Stream real-time RMS, peak, dBFS, and 4-band amplitude telemetry for the HUD."""
        silence, _ = load_wav_fixture(FIXTURES_DIR / "silence_16k.wav")
        speech, _ = load_wav_fixture(FIXTURES_DIR / "speech_turn_16k.wav")

        silent_t = compute_telemetry(silence[:480], 16000)
        # Middle of speech window (0.5 s mark)
        speech_t = compute_telemetry(speech[8000:8480], 16000)

        self.assertLess(silent_t.rms, 0.01)
        self.assertGreater(speech_t.rms, 0.05)
        self.assertGreater(speech_t.rms, silent_t.rms * 10.0)
        self.assertGreater(speech_t.peak, silent_t.peak)
        self.assertGreater(speech_t.dbfs, silent_t.dbfs)
        self.assertEqual(len(speech_t.bands), 4)
        self.assertTrue(all(0.0 <= b <= 1.0 for b in speech_t.bands))
        self.assertGreater(max(speech_t.bands), max(silent_t.bands))

    async def test_vad_latency_and_sub_one_percent_cpu_budget(self) -> None:
        """Goal: Local Silero VAD runs at < 1% CPU and low per-frame latency over 10 s of 16 kHz audio."""
        speech_turn, _ = load_wav_fixture(FIXTURES_DIR / "speech_turn_16k.wav")
        # Tile ~10.8 s (6 x 1.8 s) of realistic mixed silence/speech audio
        long_stream = speech_turn * 6

        vad = SileroVAD(threshold=0.5, backend="auto")
        await vad.initialize()

        for frame in iter_audio_frames(long_stream, sample_rate=16000, frame_samples=vad.frame_size):
            await vad.process_frame(frame.samples)

        metrics = vad.metrics
        self.assertGreaterEqual(metrics["totalFrames"], 300)
        # Must satisfy < 1% CPU (< 0.3 ms avg per 30 ms frame) and finish well within one 30 ms frame budget
        self.assertLess(metrics["cpuPercent"], 1.0, f"VAD CPU exceeded 1%: {metrics}")
        self.assertLess(metrics["avgProcessMs"], 1.0, f"VAD avg latency too high: {metrics}")
        self.assertLess(metrics["maxProcessMs"], 30.0, f"VAD max frame exceeded 30ms real-time budget: {metrics}")
        await vad.shutdown()

    async def test_vad_barge_in_onset_triggers_within_90ms(self) -> None:
        """Goal: Speech onset for immediate barge-in triggers within <= 90 ms of speech start."""
        barge_samples, _ = load_wav_fixture(FIXTURES_DIR / "barge_in_16k.wav")
        vad = SileroVAD(threshold=0.5, min_speech_duration_ms=250, barge_in_onset_frames=2)
        await vad.initialize()

        onset_ms = None
        for idx, frame in enumerate(iter_audio_frames(barge_samples, 16000, vad.frame_size)):
            res = await vad.process_frame(frame.samples)
            if res.speech_onset:
                onset_ms = (idx + 1) * (vad.frame_size / 16000.0 * 1000.0)
                break

        self.assertIsNotNone(onset_ms)
        # Speech starts at 120 ms in barge_in_16k.wav -> onset must fire before 210 ms (<= 90 ms after speech start)
        self.assertLessEqual(onset_ms - 120.0, 90.0)
        await vad.shutdown()


if __name__ == "__main__":
    unittest.main()
