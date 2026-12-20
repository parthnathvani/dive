"""Local Speech-to-Text using faster-whisper INT8 with streaming partials & offline fallback."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable, List, Optional

from .audio import DEFAULT_SAMPLE_RATE, to_float_samples

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None  # type: ignore


def _normalize_whisper_model_name(name: str) -> str:
    """Map settings identifier like 'faster-whisper-base' to faster-whisper's model id."""
    cleaned = name.strip()
    if cleaned.startswith("faster-whisper-"):
        return cleaned[len("faster-whisper-") :]
    return cleaned


@dataclass(frozen=True)
class TranscriptChunk:
    """Partial or final transcription chunk emitted by local STT."""

    text: str
    is_final: bool
    confidence: float = 1.0
    duration_ms: float = 0.0
    latency_ms: float = 0.0


class WhisperSTT:
    """faster-whisper INT8 local speech recognition with streaming partial support."""

    def __init__(
        self,
        model: str = "faster-whisper-base",
        device: str = "auto",
        compute_type: str = "int8",
        transcribe_fn: Optional[Callable[[list[float], Optional[str]], str]] = None,
    ):
        self.model_name = model
        self.resolved_model_name = _normalize_whisper_model_name(model)
        self.device = device
        self.compute_type = compute_type
        self.model: Any = None
        self._transcribe_fn = transcribe_fn
        self._active_backend = "uninitialized"

    @property
    def active_backend(self) -> str:
        return self._active_backend

    async def initialize(self) -> None:
        """Load faster-whisper INT8 model if installed, otherwise keep clean offline fallback."""
        if self._transcribe_fn is not None:
            self._active_backend = "custom"
            return

        try:
            from faster_whisper import WhisperModel  # type: ignore

            device = self.device
            if device == "auto":
                try:
                    import torch  # type: ignore

                    device = "cuda" if torch.cuda.is_available() else "cpu"
                except ImportError:
                    device = "cpu"

            self.device = device
            self.model = WhisperModel(
                self.resolved_model_name,
                device=self.device,
                compute_type=self.compute_type,
            )
            self._active_backend = "faster-whisper-int8"
        except Exception:
            self.model = None
            self._active_backend = "fallback"

    async def transcribe(self, audio: Any, language: Optional[str] = None) -> str:
        """
        Transcribe 16 kHz mono audio to text.
        Accepts PCM16 bytes, float list, or numpy array.
        """
        samples = to_float_samples(audio)
        if not samples:
            return ""

        if self._transcribe_fn is not None:
            res = self._transcribe_fn(samples, language)
            if asyncio.iscoroutine(res):
                return (await res).strip()
            return str(res).strip()

        if self.model is None:
            return ""

        if np is not None:
            audio_input: Any = np.asarray(samples, dtype=np.float32)
        else:
            audio_input = samples

        loop = asyncio.get_running_loop()

        def _run() -> str:
            segments, _info = self.model.transcribe(
                audio_input,
                language=language,
                beam_size=1,
                vad_filter=False,
            )
            return " ".join(seg.text for seg in segments).strip()

        return await loop.run_in_executor(None, _run)

    async def transcribe_chunk(
        self,
        audio: Any,
        *,
        is_final: bool = True,
        language: Optional[str] = None,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
    ) -> TranscriptChunk:
        """Transcribe an audio slice and wrap it with latency and duration metadata."""
        t0 = time.perf_counter_ns()
        samples = to_float_samples(audio)
        text = await self.transcribe(samples, language=language)
        latency_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        duration_ms = (len(samples) / max(1, sample_rate)) * 1000.0
        return TranscriptChunk(
            text=text,
            is_final=is_final,
            confidence=0.95 if text else 0.0,
            duration_ms=duration_ms,
            latency_ms=latency_ms,
        )

    async def transcribe_stream(
        self,
        audio_stream: AsyncIterator[Any],
        language: Optional[str] = None,
    ) -> List[str]:
        """Transcribe streaming audio chunks."""
        results: List[str] = []
        async for chunk in audio_stream:
            text = await self.transcribe(chunk, language=language)
            if text:
                results.append(text)
        return results

    async def shutdown(self) -> None:
        """Release Whisper resources."""
        self.model = None
        self._active_backend = "uninitialized"
