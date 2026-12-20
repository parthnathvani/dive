"""Barge-in cancellation tests and streaming voice adapter tests for sidecar/voice."""

import asyncio
import base64
from pathlib import Path
import sys
import unittest
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ipc.schema import AiEngine, Settings  # noqa: E402
from voice.adapters import (  # noqa: E402
    GeminiLiveAdapter,
    LocalVoiceAdapter,
    OpenAIRealtimeAdapter,
    select_voice_adapter,
)
from voice.audio import AudioStreamConfig, MicrophoneStream, generate_speech_like_signal, load_wav_fixture  # noqa: E402
from voice.barge_in import BargeInController  # noqa: E402
from voice.engine import VoiceIOEngine  # noqa: E402
from voice.stt import WhisperSTT  # noqa: E402
from voice.tts import KokoroTTS  # noqa: E402


FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "voice"


class RecordingTransport:
    """In-memory bidirectional JSON transport for protocol verification without live keys."""

    def __init__(self, server_messages: Optional[List[Dict[str, Any]]] = None) -> None:
        self.connected_url: Optional[str] = None
        self.connected_headers: Optional[Dict[str, str]] = None
        self.sent: List[Dict[str, Any]] = []
        self._incoming: asyncio.Queue[Optional[Dict[str, Any]]] = asyncio.Queue()
        for msg in server_messages or []:
            self._incoming.put_nowait(msg)
        self.closed = False

    async def connect(self, url: str, headers: Optional[Dict[str, str]] = None) -> None:
        self.connected_url = url
        self.connected_headers = headers

    async def send_json(self, payload: Dict[str, Any]) -> None:
        self.sent.append(payload)

    async def receive_json(self) -> Optional[Dict[str, Any]]:
        return await self._incoming.get()

    async def push_server_message(self, msg: Optional[Dict[str, Any]]) -> None:
        await self._incoming.put(msg)

    async def close(self) -> None:
        self.closed = True
        await self._incoming.put(None)


class TestBargeInAndVoiceAdapters(unittest.IsolatedAsyncioTestCase):
    """Verify immediate barge-in cancellation, adapter selection, protocol framing, and HUD telemetry."""

    async def test_barge_in_immediately_cancels_speaking_turn_on_fixture_audio(self) -> None:
        """Goal: Immediate barge-in interruption events when user speaks while assistant is speaking."""
        barge_samples, _ = load_wav_fixture(FIXTURES_DIR / "barge_in_16k.wav")
        mic = MicrophoneStream(AudioStreamConfig(sample_rate=16000, frame_duration_ms=30, backend="mock"))
        events = []

        async def collect(evt) -> None:
            events.append(evt)

        engine = VoiceIOEngine(
            Settings(ai_engine=AiEngine.LOCAL_FIRST),
            mic_stream=mic,
            emit_event=collect,
            telemetry_min_interval_ms=0.0,
        )
        await engine.initialize()

        token = engine.begin_assistant_turn("turn-speak-1", speaking=True, acting=False)
        self.assertFalse(token.is_cancelled)
        self.assertTrue(engine.barge_in.assistant_speaking)

        frames = mic.push_samples(barge_samples)
        for frame in frames:
            await engine.process_audio_frame(frame)

        self.assertTrue(token.is_cancelled)
        self.assertEqual(token.reason, "user_speech_barge_in")
        self.assertFalse(engine.barge_in.assistant_speaking)

        barge_events = [e for e in events if e.event == "voice_barge_in"]
        self.assertEqual(len(barge_events), 1)
        self.assertEqual(barge_events[0].data["turnId"], "turn-speak-1")
        self.assertTrue(barge_events[0].data["interruptedSpeaking"])
        self.assertFalse(barge_events[0].data["interruptedActing"])
        self.assertLess(barge_events[0].data["latencyMs"], 5.0)

        telemetry_events = [e for e in events if e.event == "voice_telemetry"]
        self.assertEqual(len(telemetry_events), len(frames))
        self.assertEqual(len(telemetry_events[-1].data["bands"]), 4)
        await engine.stop()

    async def test_barge_in_immediately_cancels_acting_turn(self) -> None:
        """Goal: Immediate barge-in interruption events when user speaks while assistant is acting."""
        barge_samples, _ = load_wav_fixture(FIXTURES_DIR / "barge_in_16k.wav")
        engine = VoiceIOEngine(Settings(ai_engine=AiEngine.LOCAL_FIRST), telemetry_min_interval_ms=0.0)
        await engine.initialize()

        token = engine.begin_assistant_turn("turn-act-1", speaking=False, acting=True)
        self.assertTrue(engine.barge_in.assistant_acting)

        speech_slice = barge_samples[2400:]  # active speech portion
        for offset in range(0, len(speech_slice), 480):
            await engine.process_audio_frame(speech_slice[offset : offset + 480])

        self.assertTrue(token.is_cancelled)
        self.assertFalse(engine.barge_in.assistant_acting)
        barge_events = [e for e in engine.emitted_events if e.event == "voice_barge_in"]
        self.assertEqual(len(barge_events), 1)
        self.assertTrue(barge_events[0].data["interruptedActing"])
        await engine.stop()

    async def test_barge_in_disabled_preserves_assistant_turn(self) -> None:
        """Goal: Respect VoiceSettings.barge_in_enabled=False without cancelling turn."""
        settings = Settings(ai_engine=AiEngine.LOCAL_FIRST)
        settings.voice.barge_in_enabled = False
        engine = VoiceIOEngine(settings)
        await engine.initialize()

        token = engine.begin_assistant_turn("turn-keep-1", speaking=True)
        speech_samples = generate_speech_like_signal(360, amplitude=0.55)
        for offset in range(0, len(speech_samples), 480):
            await engine.process_audio_frame(speech_samples[offset : offset + 480])

        self.assertFalse(token.is_cancelled)
        self.assertTrue(engine.barge_in.assistant_speaking)
        self.assertEqual([e for e in engine.emitted_events if e.event == "voice_barge_in"], [])
        await engine.stop()

    async def test_kokoro_tts_streaming_stops_mid_utterance_on_barge_in(self) -> None:
        """Goal: Cancel Kokoro-82M TTS chunk streaming immediately when barge-in token fires."""
        tts = KokoroTTS()
        await tts.initialize()
        controller = BargeInController(enabled=True)
        token = controller.begin_turn("tts-turn-1", speaking=True)

        chunks_emitted = 0
        async for _chunk in tts.synthesize_chunks(
            "This is a long spoken response that should stop immediately on barge-in.",
            chunk_ms=40,
            cancel_token=token,
        ):
            chunks_emitted += 1
            if chunks_emitted == 2:
                evt = controller.trigger_manual(transcript="Stop")
                self.assertIsNotNone(evt)

        self.assertEqual(chunks_emitted, 2)
        self.assertTrue(token.is_cancelled)
        await tts.shutdown()

    def test_adapter_selection_matches_ai_engine_and_offline_fallback(self) -> None:
        """Goal: Select Gemini Live / OpenAI Realtime for hybrid/cloud or Local fallback offline."""
        # hybrid-cloud with Gemini key -> GeminiLiveAdapter
        s_gemini = Settings(ai_engine=AiEngine.HYBRID_CLOUD)
        s_gemini.providers.gemini_api_key = "test-gemini-key"
        self.assertIsInstance(select_voice_adapter(s_gemini), GeminiLiveAdapter)

        # hybrid-cloud with OpenAI key -> OpenAIRealtimeAdapter (WS & WebRTC)
        s_openai = Settings(ai_engine=AiEngine.HYBRID_CLOUD)
        s_openai.providers.openai_api_key = "test-openai-key"
        oa_ws = select_voice_adapter(s_openai, openai_transport_mode="websocket")
        oa_rtc = select_voice_adapter(s_openai, openai_transport_mode="webrtc")
        self.assertIsInstance(oa_ws, OpenAIRealtimeAdapter)
        self.assertEqual(oa_ws.transport_mode, "websocket")
        self.assertIsInstance(oa_rtc, OpenAIRealtimeAdapter)
        self.assertEqual(oa_rtc.transport_mode, "webrtc")

        # hybrid-cloud without keys or offline -> LocalVoiceAdapter fallback
        s_no_keys = Settings(ai_engine=AiEngine.HYBRID_CLOUD)
        self.assertIsInstance(select_voice_adapter(s_no_keys), LocalVoiceAdapter)
        self.assertIsInstance(select_voice_adapter(s_gemini, offline=True), LocalVoiceAdapter)

        # local-first -> always LocalVoiceAdapter even when keys exist
        s_local = Settings(ai_engine=AiEngine.LOCAL_FIRST)
        s_local.providers.gemini_api_key = "test-gemini-key"
        s_local.providers.openai_api_key = "test-openai-key"
        self.assertIsInstance(select_voice_adapter(s_local), LocalVoiceAdapter)

    async def test_gemini_live_websocket_adapter_streaming_and_interrupt(self) -> None:
        """Goal: Gemini Multimodal Live WebSocket setup, 16 kHz audio stream, transcripts, and interrupt."""
        audio_reply = base64.b64encode(b"\x01\x00\x02\x00").decode("ascii")
        transport = RecordingTransport(
            server_messages=[
                {"setupComplete": {}},
                {"serverContent": {"inputTranscription": {"text": "Export Q4", "finished": False}}},
                {"serverContent": {"inputTranscription": {"text": "Export Q4 summary", "finished": True}}},
                {
                    "serverContent": {
                        "outputTranscription": {"text": "Exporting now.", "finished": True},
                        "modelTurn": {"parts": [{"inlineData": {"mimeType": "audio/pcm", "data": audio_reply}}]},
                        "turnComplete": True,
                    }
                },
            ]
        )
        adapter = GeminiLiveAdapter(api_key="gm-test", model="gemini-live", transport=transport)
        await adapter.connect()

        self.assertIn("key=gm-test", transport.connected_url)
        self.assertEqual(transport.sent[0]["setup"]["model"], "models/gemini-live")
        self.assertEqual(transport.sent[0]["setup"]["generationConfig"]["responseModalities"], ["AUDIO"])

        await adapter.send_audio([0.1, -0.1, 0.2, -0.2], sample_rate=16000)
        media_chunk = transport.sent[1]["realtimeInput"]["mediaChunks"][0]
        self.assertEqual(media_chunk["mimeType"], "audio/pcm;rate=16000")
        self.assertTrue(len(base64.b64decode(media_chunk["data"])) == 8)

        # Drain parsed server events
        received = []
        for _ in range(5):
            evt = await adapter.next_event(timeout=0.5)
            if evt is not None:
                received.append(evt)
        kinds = [e.kind for e in received]
        self.assertEqual(
            kinds,
            ["connected", "partial_transcript", "final_transcript", "assistant_transcript_done", "audio_delta"],
        )
        turn_evt = await adapter.next_event(timeout=0.5)
        self.assertEqual(turn_evt.kind, "turn_complete")

        await adapter.interrupt("barge_in")
        self.assertIn("realtimeInput", transport.sent[-1])
        interrupted_evt = await adapter.next_event(timeout=0.5)
        self.assertEqual(interrupted_evt.kind, "interrupted")
        await adapter.close()

    async def test_openai_realtime_adapter_websocket_and_webrtc_targets_and_cancel(self) -> None:
        """Goal: OpenAI Realtime WebRTC/WebSocket session setup, PCM16 append, transcripts, and response.cancel."""
        audio_reply = base64.b64encode(b"\x05\x00\x06\x00").decode("ascii")
        transport = RecordingTransport(
            server_messages=[
                {"type": "session.created"},
                {"type": "response.created", "response": {"id": "resp-99"}},
                {"type": "conversation.item.input_audio_transcription.delta", "delta": "Open"},
                {"type": "conversation.item.input_audio_transcription.completed", "transcript": "Open settings"},
                {"type": "response.audio_transcript.delta", "delta": "Opening"},
                {"type": "response.audio.delta", "delta": audio_reply, "item_id": "item-1"},
            ]
        )
        adapter = OpenAIRealtimeAdapter(
            api_key="oa-test",
            model="gpt-realtime",
            transport_mode="websocket",
            transport=transport,
        )
        await adapter.connect()

        self.assertEqual(transport.connected_url, "wss://api.openai.com/v1/realtime?model=gpt-realtime")
        self.assertEqual(transport.connected_headers["Authorization"], "Bearer oa-test")
        self.assertEqual(transport.sent[0]["type"], "session.update")
        self.assertEqual(transport.sent[0]["session"]["input_audio_format"], "pcm16")

        await adapter.send_audio([0.25, -0.25])
        self.assertEqual(transport.sent[1]["type"], "input_audio_buffer.append")

        await adapter.commit_audio()
        self.assertEqual(transport.sent[2]["type"], "input_audio_buffer.commit")
        self.assertEqual(transport.sent[3]["type"], "response.create")

        seen = []
        for _ in range(5):
            evt = await adapter.next_event(timeout=0.5)
            if evt is not None:
                seen.append(evt)
        self.assertEqual(
            [e.kind for e in seen],
            ["connected", "partial_transcript", "final_transcript", "assistant_transcript_delta", "audio_delta"],
        )

        # Interrupt should send response.cancel referencing active response id
        await adapter.interrupt("barge_in")
        self.assertEqual(transport.sent[-1], {"type": "response.cancel", "response_id": "resp-99"})
        await adapter.close()

        # Verify WebRTC target URL construction as well
        rtc_adapter = OpenAIRealtimeAdapter(api_key="oa-test", model="gpt-realtime", transport_mode="webrtc", transport=RecordingTransport())
        rtc_url, rtc_headers = rtc_adapter.build_connect_target()
        self.assertEqual(rtc_url, "https://api.openai.com/v1/realtime?model=gpt-realtime")
        self.assertEqual(rtc_headers["OpenAI-Beta"], "realtime=v1")

    async def test_local_pipeline_streams_partial_and_final_transcripts_to_hud(self) -> None:
        """Goal: Stream real-time partial transcripts and telemetry through LocalVoiceAdapter to HUD events."""
        calls = []

        def fake_whisper(samples: list[float], _lang: Optional[str]) -> str:
            calls.append(len(samples))
            return "export" if len(calls) == 1 else "export csv"

        stt = WhisperSTT(model="faster-whisper-base", compute_type="int8", transcribe_fn=fake_whisper)
        self.assertEqual(stt.resolved_model_name, "base")
        local_adapter = LocalVoiceAdapter(stt=stt, partial_interval_samples=4800)

        speech_turn, _ = load_wav_fixture(FIXTURES_DIR / "speech_turn_16k.wav")
        engine = VoiceIOEngine(
            Settings(ai_engine=AiEngine.LOCAL_FIRST),
            adapter=local_adapter,
            telemetry_min_interval_ms=0.0,
        )
        await engine.initialize()

        for offset in range(0, len(speech_turn), 480):
            await engine.process_audio_frame(speech_turn[offset : offset + 480])
            await engine._drain_adapter_events()

        tx_events = [e for e in engine.emitted_events if e.event == "voice_transcript"]
        partials = [e for e in tx_events if not e.data["isFinal"]]
        finals = [e for e in tx_events if e.data["isFinal"]]
        self.assertGreaterEqual(len(partials), 1)
        self.assertEqual(partials[0].data["text"], "export")
        self.assertEqual(len(finals), 1)
        self.assertEqual(finals[0].data["text"], "export csv")
        await engine.stop()


if __name__ == "__main__":
    unittest.main()
