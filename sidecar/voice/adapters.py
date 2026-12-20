"""Streaming voice adapters: Gemini Live WebSocket, OpenAI Realtime WebRTC/WebSocket, and Local STT/TTS fallback."""

from __future__ import annotations

import asyncio
import base64
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Protocol, Tuple

from ipc.schema import AiEngine, Settings

from .audio import DEFAULT_SAMPLE_RATE, float_to_pcm16, to_float_samples
from .barge_in import CancellationToken
from .stt import WhisperSTT
from .tts import KokoroTTS


@dataclass
class VoiceAdapterEvent:
    """Normalized streaming event emitted by any voice adapter."""

    kind: str
    text: str = ""
    audio_pcm16: bytes = b""
    sample_rate: int = 24000
    is_final: bool = False
    source: str = "system"  # "user" | "assistant" | "system"
    adapter: str = ""
    item_id: Optional[str] = None
    raw: Dict[str, Any] = field(default_factory=dict)


class RealtimeTransport(Protocol):
    """Abstract bidirectional JSON/message transport (WebSocket, WebRTC DataChannel, or in-memory)."""

    async def connect(self, url: str, headers: Optional[Dict[str, str]] = None) -> None: ...
    async def send_json(self, payload: Dict[str, Any]) -> None: ...
    async def receive_json(self) -> Optional[Dict[str, Any]]: ...
    async def close(self) -> None: ...


class WebSocketClientTransport:
    """Bidirectional WebSocket transport using `websockets` or `aiohttp`."""

    def __init__(self) -> None:
        self._ws: Any = None
        self._session: Any = None
        self._backend: str = "none"

    async def connect(self, url: str, headers: Optional[Dict[str, str]] = None) -> None:
        hdrs = headers or {}
        try:
            import websockets  # type: ignore

            self._ws = await websockets.connect(url, additional_headers=hdrs)
            self._backend = "websockets"
            return
        except ImportError:
            pass

        try:
            import aiohttp  # type: ignore

            self._session = aiohttp.ClientSession(headers=hdrs)
            self._ws = await self._session.ws_connect(url)
            self._backend = "aiohttp"
            return
        except ImportError as exc:
            raise RuntimeError(
                "WebSocket transport requires either 'websockets' or 'aiohttp' package"
            ) from exc

    async def send_json(self, payload: Dict[str, Any]) -> None:
        if self._ws is None:
            raise RuntimeError("WebSocket transport is not connected")
        raw = json.dumps(payload)
        if self._backend == "websockets":
            await self._ws.send(raw)
        else:
            await self._ws.send_str(raw)

    async def receive_json(self) -> Optional[Dict[str, Any]]:
        if self._ws is None:
            return None
        if self._backend == "websockets":
            try:
                raw = await self._ws.recv()
            except Exception:
                return None
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            return json.loads(raw)
        msg = await self._ws.receive()
        if msg.type in (1, 2):  # TEXT or BINARY
            data = msg.data.decode("utf-8") if isinstance(msg.data, bytes) else msg.data
            return json.loads(data)
        return None

    async def close(self) -> None:
        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None
        if self._session is not None:
            try:
                await self._session.close()
            except Exception:
                pass
            self._session = None


class WebRtcPeerTransport:
    """
    OpenAI Realtime WebRTC transport (SDP offer/answer + `oai-events` DataChannel).
    Uses `aiortc` when installed, or delegates SDP exchange to an injected handler.
    """

    def __init__(
        self,
        sdp_exchange_fn: Optional[Callable[[str, str, Dict[str, str]], Any]] = None,
    ) -> None:
        self._sdp_exchange_fn = sdp_exchange_fn
        self._pc: Any = None
        self._channel: Any = None
        self._incoming: asyncio.Queue[Optional[Dict[str, Any]]] = asyncio.Queue()
        self.remote_sdp: Optional[str] = None

    async def connect(self, url: str, headers: Optional[Dict[str, str]] = None) -> None:
        try:
            from aiortc import RTCPeerConnection, RTCSessionDescription  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "WebRTC transport requires 'aiortc' (or use transport_mode='websocket')"
            ) from exc

        pc = RTCPeerConnection()
        channel = pc.createDataChannel("oai-events")

        @channel.on("message")
        def on_message(message: Any) -> None:
            text = message.decode("utf-8") if isinstance(message, bytes) else str(message)
            try:
                self._incoming.put_nowait(json.loads(text))
            except json.JSONDecodeError:
                pass

        @channel.on("close")
        def on_close() -> None:
            self._incoming.put_nowait(None)

        offer = await pc.createOffer()
        await pc.setLocalDescription(offer)

        if self._sdp_exchange_fn is not None:
            answer_sdp = self._sdp_exchange_fn(url, pc.localDescription.sdp, headers or {})
            if asyncio.iscoroutine(answer_sdp):
                answer_sdp = await answer_sdp
        else:
            import aiohttp  # type: ignore

            async with aiohttp.ClientSession(headers=headers or {}) as session:
                async with session.post(
                    url,
                    data=pc.localDescription.sdp,
                    headers={"Content-Type": "application/sdp"},
                ) as resp:
                    if resp.status >= 400:
                        raise RuntimeError(f"WebRTC SDP negotiation failed with HTTP {resp.status}")
                    answer_sdp = await resp.text()

        self.remote_sdp = str(answer_sdp)
        await pc.setRemoteDescription(RTCSessionDescription(sdp=self.remote_sdp, type="answer"))
        self._pc = pc
        self._channel = channel

    async def send_json(self, payload: Dict[str, Any]) -> None:
        if self._channel is None:
            raise RuntimeError("WebRTC data channel is not open")
        self._channel.send(json.dumps(payload))

    async def receive_json(self) -> Optional[Dict[str, Any]]:
        return await self._incoming.get()

    async def close(self) -> None:
        await self._incoming.put(None)
        if self._channel is not None:
            try:
                self._channel.close()
            except Exception:
                pass
            self._channel = None
        if self._pc is not None:
            try:
                await self._pc.close()
            except Exception:
                pass
            self._pc = None


class VoiceAdapter(ABC):
    """Base interface for streaming voice adapters (Gemini Live, OpenAI Realtime, Local)."""

    name: str = "base"

    def __init__(self) -> None:
        self._connected = False
        self._event_queue: asyncio.Queue[VoiceAdapterEvent] = asyncio.Queue()
        self._turn_token = CancellationToken()

    @property
    def is_connected(self) -> bool:
        return self._connected

    @abstractmethod
    async def connect(self) -> None: ...

    @abstractmethod
    async def send_audio(self, audio: Any, sample_rate: int = DEFAULT_SAMPLE_RATE) -> None: ...

    @abstractmethod
    async def commit_audio(self) -> None: ...

    @abstractmethod
    async def send_text(self, text: str) -> None: ...

    @abstractmethod
    async def interrupt(self, reason: str = "barge_in") -> None: ...

    @abstractmethod
    async def close(self) -> None: ...

    async def emit_event(self, event: VoiceAdapterEvent) -> None:
        await self._event_queue.put(event)

    async def next_event(self, timeout: Optional[float] = None) -> Optional[VoiceAdapterEvent]:
        if timeout is None:
            return await self._event_queue.get()
        if timeout <= 0:
            try:
                return self._event_queue.get_nowait()
            except asyncio.QueueEmpty:
                return None
        try:
            return await asyncio.wait_for(self._event_queue.get(), timeout=timeout)
        except asyncio.TimeoutError:
            return None

    async def events(self) -> AsyncIterator[VoiceAdapterEvent]:
        while self._connected or not self._event_queue.empty():
            evt = await self.next_event(timeout=0.05)
            if evt is not None:
                yield evt


class GeminiLiveAdapter(VoiceAdapter):
    """Gemini Multimodal Live bidirectional WebSocket streaming adapter."""

    name = "gemini-live"
    DEFAULT_WS_URL = (
        "wss://generativelanguage.googleapis.com/ws/"
        "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
    )

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gemini-live",
        ws_url: Optional[str] = None,
        system_instruction: Optional[str] = None,
        voice_name: str = "Aoede",
        transport: Optional[RealtimeTransport] = None,
    ) -> None:
        super().__init__()
        self.api_key = api_key or ""
        self.model = model
        self.ws_url = ws_url or self.DEFAULT_WS_URL
        self.system_instruction = system_instruction or (
            "You are Skydive Assistant, a concise, low-latency desktop voice and UI copilot."
        )
        self.voice_name = voice_name
        self._transport: RealtimeTransport = transport or WebSocketClientTransport()
        self._recv_task: Optional[asyncio.Task[None]] = None

    @property
    def resolved_model(self) -> str:
        return self.model if self.model.startswith("models/") else f"models/{self.model}"

    def build_connect_url(self) -> str:
        if not self.api_key:
            return self.ws_url
        sep = "&" if "?" in self.ws_url else "?"
        return f"{self.ws_url}{sep}key={self.api_key}"

    def build_setup_payload(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "setup": {
                "model": self.resolved_model,
                "generationConfig": {
                    "responseModalities": ["AUDIO"],
                    "speechConfig": {
                        "voiceConfig": {
                            "prebuiltVoiceConfig": {"voiceName": self.voice_name}
                        }
                    },
                },
                "inputAudioTranscription": {},
                "outputAudioTranscription": {},
            }
        }
        if self.system_instruction:
            payload["setup"]["systemInstruction"] = {
                "parts": [{"text": self.system_instruction}]
            }
        return payload

    def build_audio_payload(self, audio: Any, sample_rate: int = DEFAULT_SAMPLE_RATE) -> Dict[str, Any]:
        pcm = audio if isinstance(audio, (bytes, bytearray)) else float_to_pcm16(to_float_samples(audio))
        b64 = base64.b64encode(bytes(pcm)).decode("ascii")
        return {
            "realtimeInput": {
                "mediaChunks": [
                    {
                        "mimeType": f"audio/pcm;rate={sample_rate}",
                        "data": b64,
                    }
                ]
            }
        }

    def build_text_payload(self, text: str) -> Dict[str, Any]:
        return {
            "clientContent": {
                "turns": [{"role": "user", "parts": [{"text": text}]}],
                "turnComplete": True,
            }
        }

    def build_interrupt_payload(self) -> Dict[str, Any]:
        return {"realtimeInput": {"activityStart": {}}}

    def parse_server_message(self, msg: Dict[str, Any]) -> List[VoiceAdapterEvent]:
        events: List[VoiceAdapterEvent] = []

        if "setupComplete" in msg:
            events.append(VoiceAdapterEvent(kind="connected", adapter=self.name, raw=msg))
            return events

        if "error" in msg:
            err = msg["error"]
            text = err.get("message", str(err)) if isinstance(err, dict) else str(err)
            events.append(VoiceAdapterEvent(kind="error", text=text, adapter=self.name, raw=msg))
            return events

        server_content = msg.get("serverContent")
        if not isinstance(server_content, dict):
            return events

        if server_content.get("interrupted"):
            events.append(VoiceAdapterEvent(kind="interrupted", adapter=self.name, raw=msg))

        in_tx = server_content.get("inputTranscription")
        if isinstance(in_tx, dict) and in_tx.get("text"):
            is_final = bool(in_tx.get("finished", False))
            events.append(
                VoiceAdapterEvent(
                    kind="final_transcript" if is_final else "partial_transcript",
                    text=str(in_tx["text"]),
                    is_final=is_final,
                    source="user",
                    adapter=self.name,
                    raw=msg,
                )
            )

        out_tx = server_content.get("outputTranscription")
        if isinstance(out_tx, dict) and out_tx.get("text"):
            is_final = bool(out_tx.get("finished", False))
            events.append(
                VoiceAdapterEvent(
                    kind="assistant_transcript_done" if is_final else "assistant_transcript_delta",
                    text=str(out_tx["text"]),
                    is_final=is_final,
                    source="assistant",
                    adapter=self.name,
                    raw=msg,
                )
            )

        model_turn = server_content.get("modelTurn")
        if isinstance(model_turn, dict):
            for part in model_turn.get("parts", []):
                if not isinstance(part, dict):
                    continue
                if part.get("text"):
                    events.append(
                        VoiceAdapterEvent(
                            kind="assistant_transcript_delta",
                            text=str(part["text"]),
                            source="assistant",
                            adapter=self.name,
                            raw=msg,
                        )
                    )
                inline = part.get("inlineData")
                if isinstance(inline, dict) and inline.get("data"):
                    pcm = base64.b64decode(inline["data"])
                    events.append(
                        VoiceAdapterEvent(
                            kind="audio_delta",
                            audio_pcm16=pcm,
                            sample_rate=24000,
                            source="assistant",
                            adapter=self.name,
                            raw=msg,
                        )
                    )

        if server_content.get("turnComplete"):
            events.append(VoiceAdapterEvent(kind="turn_complete", source="assistant", adapter=self.name, raw=msg))

        return events

    async def connect(self) -> None:
        if self._connected:
            return
        await self._transport.connect(self.build_connect_url())
        self._connected = True
        self._turn_token = CancellationToken()
        await self._transport.send_json(self.build_setup_payload())
        self._recv_task = asyncio.create_task(self._receive_loop())

    async def _receive_loop(self) -> None:
        try:
            while self._connected:
                msg = await self._transport.receive_json()
                if msg is None:
                    break
                for event in self.parse_server_message(msg):
                    await self.emit_event(event)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            await self.emit_event(VoiceAdapterEvent(kind="error", text=str(exc), adapter=self.name))

    async def send_audio(self, audio: Any, sample_rate: int = DEFAULT_SAMPLE_RATE) -> None:
        if not self._connected:
            raise RuntimeError("GeminiLiveAdapter is not connected")
        await self._transport.send_json(self.build_audio_payload(audio, sample_rate=sample_rate))

    async def commit_audio(self) -> None:
        if not self._connected:
            return
        await self._transport.send_json({"realtimeInput": {"audioStreamEnd": True}})

    async def send_text(self, text: str) -> None:
        if not self._connected:
            raise RuntimeError("GeminiLiveAdapter is not connected")
        self._turn_token = CancellationToken()
        await self._transport.send_json(self.build_text_payload(text))

    async def interrupt(self, reason: str = "barge_in") -> None:
        self._turn_token.cancel(reason)
        if self._connected:
            await self._transport.send_json(self.build_interrupt_payload())
        await self.emit_event(VoiceAdapterEvent(kind="interrupted", text=reason, adapter=self.name))

    async def close(self) -> None:
        self._connected = False
        self._turn_token.cancel("closed")
        if self._recv_task is not None:
            self._recv_task.cancel()
            try:
                await self._recv_task
            except asyncio.CancelledError:
                pass
            self._recv_task = None
        await self._transport.close()


class OpenAIRealtimeAdapter(VoiceAdapter):
    """OpenAI Realtime WebSocket and WebRTC streaming voice adapter."""

    name = "openai-realtime"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-realtime",
        base_url: str = "https://api.openai.com/v1",
        transport_mode: str = "websocket",  # "websocket" | "webrtc"
        voice: str = "alloy",
        instructions: Optional[str] = None,
        transport: Optional[RealtimeTransport] = None,
    ) -> None:
        super().__init__()
        self.api_key = api_key or ""
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.transport_mode = transport_mode
        self.voice = voice
        self.instructions = instructions or (
            "You are Skydive Assistant, a concise, low-latency desktop voice and UI copilot."
        )
        self._active_response_id: Optional[str] = None
        self._active_item_id: Optional[str] = None
        if transport is not None:
            self._transport: RealtimeTransport = transport
        elif transport_mode == "webrtc":
            self._transport = WebRtcPeerTransport()
        else:
            self._transport = WebSocketClientTransport()
        self._recv_task: Optional[asyncio.Task[None]] = None

    def build_connect_target(self) -> Tuple[str, Dict[str, str]]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "OpenAI-Beta": "realtime=v1",
        }
        if self.transport_mode == "webrtc":
            return f"{self.base_url}/realtime?model={self.model}", headers
        ws_base = self.base_url.replace("https://", "wss://").replace("http://", "ws://")
        return f"{ws_base}/realtime?model={self.model}", headers

    def build_session_update(self) -> Dict[str, Any]:
        return {
            "type": "session.update",
            "session": {
                "modalities": ["text", "audio"],
                "instructions": self.instructions,
                "voice": self.voice,
                "input_audio_format": "pcm16",
                "output_audio_format": "pcm16",
                "input_audio_transcription": {"model": "whisper-1"},
                "turn_detection": {
                    "type": "server_vad",
                    "threshold": 0.5,
                    "prefix_padding_ms": 200,
                    "silence_duration_ms": 450,
                },
            },
        }

    def build_audio_append(self, audio: Any) -> Dict[str, Any]:
        pcm = audio if isinstance(audio, (bytes, bytearray)) else float_to_pcm16(to_float_samples(audio))
        return {
            "type": "input_audio_buffer.append",
            "audio": base64.b64encode(bytes(pcm)).decode("ascii"),
        }

    def build_audio_commit(self) -> Dict[str, Any]:
        return {"type": "input_audio_buffer.commit"}

    def build_response_create(self) -> Dict[str, Any]:
        return {"type": "response.create"}

    def build_response_cancel(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"type": "response.cancel"}
        if self._active_response_id:
            payload["response_id"] = self._active_response_id
        return payload

    def build_text_item(self, text: str) -> Dict[str, Any]:
        return {
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": text}],
            },
        }

    def parse_server_message(self, msg: Dict[str, Any]) -> List[VoiceAdapterEvent]:
        evt_type = str(msg.get("type", ""))
        events: List[VoiceAdapterEvent] = []

        if evt_type in ("session.created", "session.updated"):
            events.append(VoiceAdapterEvent(kind="connected", adapter=self.name, raw=msg))
        elif evt_type == "response.created":
            resp = msg.get("response") or {}
            self._active_response_id = resp.get("id")
        elif evt_type == "input_audio_buffer.speech_started":
            events.append(VoiceAdapterEvent(kind="speech_started", source="user", adapter=self.name, raw=msg))
        elif evt_type == "input_audio_buffer.speech_stopped":
            events.append(VoiceAdapterEvent(kind="speech_stopped", source="user", adapter=self.name, raw=msg))
        elif evt_type == "conversation.item.input_audio_transcription.delta":
            events.append(
                VoiceAdapterEvent(
                    kind="partial_transcript",
                    text=str(msg.get("delta", "")),
                    is_final=False,
                    source="user",
                    adapter=self.name,
                    item_id=msg.get("item_id"),
                    raw=msg,
                )
            )
        elif evt_type == "conversation.item.input_audio_transcription.completed":
            events.append(
                VoiceAdapterEvent(
                    kind="final_transcript",
                    text=str(msg.get("transcript", "")),
                    is_final=True,
                    source="user",
                    adapter=self.name,
                    item_id=msg.get("item_id"),
                    raw=msg,
                )
            )
        elif evt_type in ("response.audio_transcript.delta", "response.output_audio_transcript.delta"):
            events.append(
                VoiceAdapterEvent(
                    kind="assistant_transcript_delta",
                    text=str(msg.get("delta", "")),
                    is_final=False,
                    source="assistant",
                    adapter=self.name,
                    item_id=msg.get("item_id"),
                    raw=msg,
                )
            )
        elif evt_type in ("response.audio_transcript.done", "response.output_audio_transcript.done"):
            events.append(
                VoiceAdapterEvent(
                    kind="assistant_transcript_done",
                    text=str(msg.get("transcript", "")),
                    is_final=True,
                    source="assistant",
                    adapter=self.name,
                    item_id=msg.get("item_id"),
                    raw=msg,
                )
            )
        elif evt_type in ("response.audio.delta", "response.output_audio.delta"):
            b64 = msg.get("delta", "")
            self._active_item_id = msg.get("item_id") or self._active_item_id
            if b64:
                events.append(
                    VoiceAdapterEvent(
                        kind="audio_delta",
                        audio_pcm16=base64.b64decode(b64),
                        sample_rate=24000,
                        source="assistant",
                        adapter=self.name,
                        item_id=msg.get("item_id"),
                        raw=msg,
                    )
                )
        elif evt_type == "response.cancelled":
            self._active_response_id = None
            events.append(VoiceAdapterEvent(kind="interrupted", adapter=self.name, raw=msg))
        elif evt_type == "response.done":
            self._active_response_id = None
            events.append(VoiceAdapterEvent(kind="turn_complete", source="assistant", adapter=self.name, raw=msg))
        elif evt_type == "error":
            err = msg.get("error") or {}
            message = err.get("message", str(err)) if isinstance(err, dict) else str(err)
            events.append(VoiceAdapterEvent(kind="error", text=message, adapter=self.name, raw=msg))

        return events

    async def connect(self) -> None:
        if self._connected:
            return
        url, headers = self.build_connect_target()
        await self._transport.connect(url, headers=headers)
        self._connected = True
        self._turn_token = CancellationToken()
        await self._transport.send_json(self.build_session_update())
        self._recv_task = asyncio.create_task(self._receive_loop())

    async def _receive_loop(self) -> None:
        try:
            while self._connected:
                msg = await self._transport.receive_json()
                if msg is None:
                    break
                for event in self.parse_server_message(msg):
                    await self.emit_event(event)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            await self.emit_event(VoiceAdapterEvent(kind="error", text=str(exc), adapter=self.name))

    async def send_audio(self, audio: Any, sample_rate: int = DEFAULT_SAMPLE_RATE) -> None:
        if not self._connected:
            raise RuntimeError("OpenAIRealtimeAdapter is not connected")
        await self._transport.send_json(self.build_audio_append(audio))

    async def commit_audio(self) -> None:
        if not self._connected:
            return
        await self._transport.send_json(self.build_audio_commit())
        await self._transport.send_json(self.build_response_create())

    async def send_text(self, text: str) -> None:
        if not self._connected:
            raise RuntimeError("OpenAIRealtimeAdapter is not connected")
        self._turn_token = CancellationToken()
        await self._transport.send_json(self.build_text_item(text))
        await self._transport.send_json(self.build_response_create())

    async def interrupt(self, reason: str = "barge_in") -> None:
        self._turn_token.cancel(reason)
        if self._connected:
            await self._transport.send_json(self.build_response_cancel())
        self._active_response_id = None
        await self.emit_event(VoiceAdapterEvent(kind="interrupted", text=reason, adapter=self.name))

    async def close(self) -> None:
        self._connected = False
        self._turn_token.cancel("closed")
        if self._recv_task is not None:
            self._recv_task.cancel()
            try:
                await self._recv_task
            except asyncio.CancelledError:
                pass
            self._recv_task = None
        await self._transport.close()


class LocalVoiceAdapter(VoiceAdapter):
    """
    Local-first / offline fallback adapter pairing faster-whisper INT8 STT and Kokoro-82M TTS.
    Emits streaming partial transcripts as speech frames accumulate and supports immediate
    mid-utterance TTS cancellation on barge-in.
    """

    name = "local-fallback"

    def __init__(
        self,
        stt: Optional[WhisperSTT] = None,
        tts: Optional[KokoroTTS] = None,
        partial_interval_samples: int = 8000,  # ~500 ms at 16 kHz
        responder_fn: Optional[Callable[[str], Any]] = None,
    ) -> None:
        super().__init__()
        self.stt = stt or WhisperSTT(compute_type="int8")
        self.tts = tts or KokoroTTS()
        self.partial_interval_samples = max(1600, partial_interval_samples)
        self._responder_fn = responder_fn
        self._utterance_buffer: List[float] = []
        self._samples_since_partial = 0
        self._tts_task: Optional[asyncio.Task[None]] = None

    async def connect(self) -> None:
        if self._connected:
            return
        await self.stt.initialize()
        await self.tts.initialize()
        self._connected = True
        self._turn_token = CancellationToken()
        await self.emit_event(VoiceAdapterEvent(kind="connected", adapter=self.name))

    async def send_audio(self, audio: Any, sample_rate: int = DEFAULT_SAMPLE_RATE) -> None:
        if not self._connected:
            raise RuntimeError("LocalVoiceAdapter is not connected")
        samples = to_float_samples(audio)
        if not samples:
            return
        self._utterance_buffer.extend(samples)
        self._samples_since_partial += len(samples)

        if self._samples_since_partial >= self.partial_interval_samples:
            self._samples_since_partial = 0
            chunk = await self.stt.transcribe_chunk(
                self._utterance_buffer,
                is_final=False,
                sample_rate=sample_rate,
            )
            if chunk.text:
                await self.emit_event(
                    VoiceAdapterEvent(
                        kind="partial_transcript",
                        text=chunk.text,
                        is_final=False,
                        source="user",
                        adapter=self.name,
                    )
                )

    async def commit_audio(self) -> None:
        if not self._connected:
            return
        if not self._utterance_buffer:
            return
        audio = list(self._utterance_buffer)
        self._utterance_buffer.clear()
        self._samples_since_partial = 0

        chunk = await self.stt.transcribe_chunk(audio, is_final=True)
        if chunk.text:
            await self.emit_event(
                VoiceAdapterEvent(
                    kind="final_transcript",
                    text=chunk.text,
                    is_final=True,
                    source="user",
                    adapter=self.name,
                )
            )
            if self._responder_fn is not None:
                reply = self._responder_fn(chunk.text)
                if asyncio.iscoroutine(reply):
                    reply = await reply
                if reply:
                    await self.speak_response(str(reply))

    async def send_text(self, text: str) -> None:
        if not self._connected:
            raise RuntimeError("LocalVoiceAdapter is not connected")
        if self._responder_fn is not None:
            reply = self._responder_fn(text)
            if asyncio.iscoroutine(reply):
                reply = await reply
            if reply:
                await self.speak_response(str(reply))
        else:
            await self.speak_response(text)

    async def speak_response(self, text: str, speed: float = 1.0) -> None:
        """Stream Kokoro-82M TTS audio chunks until finished or cancelled by barge-in."""
        if self._tts_task is not None and not self._tts_task.done():
            self._turn_token.cancel("superseded")
            self._tts_task.cancel()
            try:
                await self._tts_task
            except asyncio.CancelledError:
                pass

        token = CancellationToken()
        self._turn_token = token

        await self.emit_event(
            VoiceAdapterEvent(
                kind="assistant_transcript_done",
                text=text,
                is_final=True,
                source="assistant",
                adapter=self.name,
            )
        )

        async def _stream() -> None:
            async for pcm_chunk in self.tts.synthesize_chunks(text, speed=speed, cancel_token=token):
                if token.is_cancelled:
                    break
                await self.emit_event(
                    VoiceAdapterEvent(
                        kind="audio_delta",
                        audio_pcm16=pcm_chunk,
                        sample_rate=self.tts.sample_rate,
                        source="assistant",
                        adapter=self.name,
                    )
                )
            if not token.is_cancelled:
                await self.emit_event(
                    VoiceAdapterEvent(
                        kind="turn_complete",
                        source="assistant",
                        adapter=self.name,
                    )
                )

        self._tts_task = asyncio.create_task(_stream())

    async def interrupt(self, reason: str = "barge_in") -> None:
        self._turn_token.cancel(reason)
        self.tts.cancel(reason)
        if self._tts_task is not None and not self._tts_task.done():
            self._tts_task.cancel()
            try:
                await self._tts_task
            except asyncio.CancelledError:
                pass
        self._tts_task = None
        self._utterance_buffer.clear()
        self._samples_since_partial = 0
        await self.emit_event(VoiceAdapterEvent(kind="interrupted", text=reason, adapter=self.name))

    async def close(self) -> None:
        await self.interrupt("closed")
        self._connected = False
        await self.stt.shutdown()
        await self.tts.shutdown()


def select_voice_adapter(
    settings: Settings,
    *,
    prefer_cloud: str = "auto",  # "auto" | "gemini" | "openai"
    openai_transport_mode: str = "websocket",  # "websocket" | "webrtc"
    offline: bool = False,
    transport: Optional[RealtimeTransport] = None,
    stt: Optional[WhisperSTT] = None,
    tts: Optional[KokoroTTS] = None,
) -> VoiceAdapter:
    """
    Instantiate the streaming voice adapter matching `settings.ai_engine`:
      - `local-first` or offline: `LocalVoiceAdapter` (faster-whisper INT8 + Kokoro-82M)
      - `hybrid-cloud`: Gemini Live or OpenAI Realtime when an API key is configured,
        falling back to `LocalVoiceAdapter` when offline or unconfigured
      - `cloud-realtime`: Gemini Live WebSocket or OpenAI Realtime WebRTC/WebSocket
    """
    engine = settings.ai_engine
    providers = settings.providers

    if engine == AiEngine.LOCAL_FIRST or offline:
        return LocalVoiceAdapter(
            stt=stt or WhisperSTT(model=providers.local_whisper_model, compute_type="int8"),
            tts=tts or KokoroTTS(model=providers.local_tts_model),
        )

    has_gemini = bool(providers.gemini_api_key)
    has_openai = bool(providers.openai_api_key)

    def _make_gemini() -> GeminiLiveAdapter:
        return GeminiLiveAdapter(
            api_key=providers.gemini_api_key,
            model=providers.gemini_live_model,
            transport=transport,
        )

    def _make_openai() -> OpenAIRealtimeAdapter:
        return OpenAIRealtimeAdapter(
            api_key=providers.openai_api_key,
            model=providers.openai_realtime_model,
            base_url=providers.openai_base_url or "https://api.openai.com/v1",
            transport_mode=openai_transport_mode,
            transport=transport,
        )

    if prefer_cloud == "gemini":
        if has_gemini or engine == AiEngine.CLOUD_REALTIME:
            return _make_gemini()
    elif prefer_cloud == "openai":
        if has_openai or engine == AiEngine.CLOUD_REALTIME:
            return _make_openai()
    else:
        if has_gemini:
            return _make_gemini()
        if has_openai:
            return _make_openai()
        if engine == AiEngine.CLOUD_REALTIME:
            return _make_gemini()

    # Hybrid-cloud offline / missing-key fallback
    return LocalVoiceAdapter(
        stt=stt or WhisperSTT(model=providers.local_whisper_model, compute_type="int8"),
        tts=tts or KokoroTTS(model=providers.local_tts_model),
    )
