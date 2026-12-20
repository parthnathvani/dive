"""Voice I/O module for 16 kHz mic streaming, Silero VAD, barge-in, streaming adapters, STT/TTS, and HUD telemetry."""

from .adapters import (
    GeminiLiveAdapter,
    LocalVoiceAdapter,
    OpenAIRealtimeAdapter,
    RealtimeTransport,
    VoiceAdapter,
    VoiceAdapterEvent,
    WebRtcPeerTransport,
    WebSocketClientTransport,
    select_voice_adapter,
)
from .audio import (
    AudioFrame,
    AudioStreamConfig,
    AudioTelemetry,
    MicrophoneStream,
    compute_telemetry,
    float_to_pcm16,
    generate_silence,
    generate_speech_like_signal,
    iter_audio_frames,
    load_wav_fixture,
    pcm16_to_float,
    resample_linear,
    save_wav_fixture,
    to_float_samples,
)
from .barge_in import BargeInController, BargeInEvent, CancellationToken
from .engine import VoiceIOEngine
from .stt import TranscriptChunk, WhisperSTT
from .tts import KokoroTTS
from .vad import SileroVAD, VadResult, VadState

__all__ = [
    "AudioFrame",
    "AudioStreamConfig",
    "AudioTelemetry",
    "BargeInController",
    "BargeInEvent",
    "CancellationToken",
    "GeminiLiveAdapter",
    "KokoroTTS",
    "LocalVoiceAdapter",
    "MicrophoneStream",
    "OpenAIRealtimeAdapter",
    "RealtimeTransport",
    "SileroVAD",
    "TranscriptChunk",
    "VadResult",
    "VadState",
    "VoiceAdapter",
    "VoiceAdapterEvent",
    "VoiceIOEngine",
    "WebRtcPeerTransport",
    "WebSocketClientTransport",
    "WhisperSTT",
    "compute_telemetry",
    "float_to_pcm16",
    "generate_silence",
    "generate_speech_like_signal",
    "iter_audio_frames",
    "load_wav_fixture",
    "pcm16_to_float",
    "resample_linear",
    "save_wav_fixture",
    "select_voice_adapter",
    "to_float_samples",
]
