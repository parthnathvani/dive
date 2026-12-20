"""Unified low-latency Voice I/O Engine wiring mic capture, Silero VAD, barge-in, adapters, and HUD telemetry."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Callable, List, Optional

from ipc.schema import IpcEvent, Settings

from .adapters import (
    LocalVoiceAdapter,
    VoiceAdapter,
    VoiceAdapterEvent,
    select_voice_adapter,
)
from .audio import AudioFrame, AudioStreamConfig, AudioTelemetry, MicrophoneStream, compute_telemetry
from .barge_in import BargeInController, BargeInEvent, CancellationToken
from .vad import SileroVAD, VadResult


class VoiceIOEngine:
    """
    Coordinates 16 kHz mic streaming -> Silero VAD -> Barge-in cancellation ->
    Streaming Voice Adapter -> real-time HUD amplitude telemetry & partial transcripts.
    """

    def __init__(
        self,
        settings: Optional[Settings] = None,
        *,
        mic_stream: Optional[MicrophoneStream] = None,
        vad: Optional[SileroVAD] = None,
        barge_in: Optional[BargeInController] = None,
        adapter: Optional[VoiceAdapter] = None,
        emit_event: Optional[Callable[[IpcEvent], Any]] = None,
        telemetry_min_interval_ms: float = 30.0,
        prefer_cloud: str = "auto",
        openai_transport_mode: str = "websocket",
        offline: bool = False,
    ) -> None:
        self.settings = settings or Settings()
        self.mic = mic_stream or MicrophoneStream(
            AudioStreamConfig(
                sample_rate=self.settings.voice.sample_rate,
                channels=self.settings.voice.channels,
            )
        )
        self.vad = vad or SileroVAD(
            threshold=self.settings.voice.vad_threshold,
            min_speech_duration_ms=self.settings.voice.vad_min_speech_duration_ms,
            min_silence_duration_ms=self.settings.voice.vad_min_silence_duration_ms,
            sample_rate=self.settings.voice.sample_rate,
        )
        self.barge_in = barge_in or BargeInController(
            enabled=self.settings.voice.barge_in_enabled,
        )
        self.adapter = adapter or select_voice_adapter(
            self.settings,
            prefer_cloud=prefer_cloud,
            openai_transport_mode=openai_transport_mode,
            offline=offline,
        )
        self._emit_event_cb = emit_event
        self.telemetry_min_interval_ms = telemetry_min_interval_ms

        self._emitted_events: List[IpcEvent] = []
        self._last_telemetry_ms = 0.0
        self._last_vad_active: Optional[bool] = None
        self._last_partial_transcript = ""
        self._running = False
        self._mic_task: Optional[asyncio.Task[None]] = None
        self._adapter_task: Optional[asyncio.Task[None]] = None

    @property
    def emitted_events(self) -> List[IpcEvent]:
        return list(self._emitted_events)

    async def _emit(self, event: IpcEvent) -> None:
        self._emitted_events.append(event)
        if self._emit_event_cb is not None:
            res = self._emit_event_cb(event)
            if asyncio.iscoroutine(res):
                await res

    async def initialize(self) -> None:
        """Initialize VAD and connect the selected streaming voice adapter."""
        await self.vad.initialize()
        await self.adapter.connect()

    async def start(self) -> None:
        """Initialize subsystems and launch mic + adapter streaming loops."""
        if self._running:
            return
        await self.initialize()
        await self.mic.start()
        self._running = True
        self._mic_task = asyncio.create_task(self._mic_loop())
        self._adapter_task = asyncio.create_task(self._adapter_event_loop())

    async def _mic_loop(self) -> None:
        try:
            async for frame in self.mic.frames():
                if not self._running:
                    break
                await self.process_audio_frame(frame)
        except asyncio.CancelledError:
            pass

    async def _adapter_event_loop(self) -> None:
        try:
            async for evt in self.adapter.events():
                if not self._running and not evt:
                    break
                await self.handle_adapter_event(evt)
        except asyncio.CancelledError:
            pass

    async def handle_adapter_event(self, evt: VoiceAdapterEvent) -> None:
        """Translate streaming adapter events into HUD/IPC events and assistant playback state."""
        if evt.kind in ("partial_transcript", "final_transcript"):
            if evt.source == "user":
                self._last_partial_transcript = evt.text
            await self._emit(
                IpcEvent.voice_transcript(
                    text=evt.text,
                    is_final=evt.is_final,
                    source=evt.source,
                    adapter=evt.adapter or self.adapter.name,
                )
            )
        elif evt.kind in ("assistant_transcript_delta", "assistant_transcript_done"):
            await self._emit(
                IpcEvent.voice_transcript(
                    text=evt.text,
                    is_final=evt.is_final,
                    source="assistant",
                    adapter=evt.adapter or self.adapter.name,
                )
            )
        elif evt.kind == "audio_delta":
            if not self.barge_in.assistant_speaking:
                self.barge_in.set_assistant_state(speaking=True)
        elif evt.kind == "turn_complete":
            self.barge_in.set_assistant_state(speaking=False)
        elif evt.kind == "error":
            await self._emit(IpcEvent.error(evt.text or "Voice adapter error", "ERR_VOICE_ADAPTER"))

    def begin_assistant_turn(
        self,
        turn_id: Optional[str] = None,
        *,
        speaking: bool = False,
        acting: bool = False,
    ) -> CancellationToken:
        """Register an active assistant speaking or acting turn that voice barge-in can abort."""
        return self.barge_in.begin_turn(turn_id=turn_id, speaking=speaking, acting=acting)

    def end_assistant_turn(self, turn_id: Optional[str] = None) -> None:
        self.barge_in.end_turn(turn_id=turn_id)

    async def process_audio_frame(
        self,
        frame_or_samples: Any,
        *,
        force_telemetry: bool = False,
    ) -> VadResult:
        """
        Process one 16 kHz audio frame through Silero VAD, check barge-in interruption,
        forward speech audio to the active streaming adapter, and emit HUD telemetry.
        """
        if isinstance(frame_or_samples, AudioFrame):
            frame = frame_or_samples
            telemetry = frame.telemetry or compute_telemetry(frame.samples, frame.sample_rate, frame.timestamp_ms)
            samples = frame.samples
        else:
            samples = frame_or_samples
            telemetry = compute_telemetry(samples, self.settings.voice.sample_rate)

        vad_result = await self.vad.process_frame(samples)

        # Immediate barge-in check when user speaks while assistant is acting or speaking
        barge_event: Optional[BargeInEvent] = self.barge_in.on_vad_result(
            vad_result,
            partial_transcript=self._last_partial_transcript,
        )
        if barge_event is not None:
            await self.adapter.interrupt("barge_in")
            await self._emit(
                IpcEvent.voice_barge_in(
                    barge_event.transcript,
                    turn_id=barge_event.turn_id,
                    latency_ms=barge_event.latency_ms,
                    interrupted_speaking=barge_event.interrupted_speaking,
                    interrupted_acting=barge_event.interrupted_acting,
                )
            )

        # Emit voice_activity on state transitions
        if self._last_vad_active is None or self._last_vad_active != vad_result.in_speech:
            self._last_vad_active = vad_result.in_speech
            await self._emit(IpcEvent.voice_activity(vad_result.in_speech, vad_result.confidence))

        # Forward active speech audio to the streaming voice adapter
        if self.adapter.is_connected:
            if vad_result.in_speech or vad_result.speech_onset or vad_result.speech_detected:
                await self.adapter.send_audio(samples, sample_rate=self.settings.voice.sample_rate)
                await self._drain_adapter_events()
            if vad_result.speech_ended:
                await self.adapter.commit_audio()
                await self._drain_adapter_events()

        # Emit HUD amplitude telemetry at <= ~33 Hz (or every frame when forced)
        now_ms = time.monotonic() * 1000.0
        if force_telemetry or (now_ms - self._last_telemetry_ms) >= self.telemetry_min_interval_ms:
            self._last_telemetry_ms = now_ms
            await self._emit(
                IpcEvent.voice_telemetry(
                    rms=telemetry.rms,
                    peak=telemetry.peak,
                    dbfs=telemetry.dbfs,
                    bands=telemetry.bands,
                    vad_confidence=vad_result.confidence,
                    speech_active=vad_result.in_speech,
                    assistant_speaking=self.barge_in.assistant_speaking,
                    adapter=self.adapter.name,
                    latency_ms=vad_result.processing_ms,
                )
            )

        return vad_result

    async def _drain_adapter_events(self) -> None:
        while True:
            evt = await self.adapter.next_event(timeout=0.0)
            if evt is None:
                break
            await self.handle_adapter_event(evt)

    async def stop(self) -> None:
        """Stop loops and close mic, adapter, and VAD cleanly."""
        self._running = False
        for task in (self._mic_task, self._adapter_task):
            if task is not None:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        self._mic_task = None
        self._adapter_task = None
        await self.mic.stop()
        await self.adapter.close()
        await self.vad.shutdown()
        self.barge_in.reset()
