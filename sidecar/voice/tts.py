"""Local Text-to-Speech using Kokoro-82M with streaming chunks and immediate barge-in cancel."""

from __future__ import annotations

import asyncio
import math
import time
from typing import Any, AsyncIterator, Callable, List, Optional

from .audio import float_to_pcm16, to_float_samples
from .barge_in import CancellationToken

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None  # type: ignore


class KokoroTTS:
    """Kokoro-82M local text-to-speech with interruptible 24 kHz audio streaming."""

    def __init__(
        self,
        model: str = "kokoro-82m",
        voice: str = "af_heart",
        voices_path: Optional[str] = None,
        sample_rate: int = 24000,
        synthesize_fn: Optional[Callable[[str, float], Any]] = None,
    ):
        self.model_name = model
        self.voice = voice
        self.voices_path = voices_path
        self.sample_rate = sample_rate
        self.model: Any = None
        self._synthesize_fn = synthesize_fn
        self._active_backend = "uninitialized"
        self._current_token: Optional[CancellationToken] = None

    @property
    def active_backend(self) -> str:
        return self._active_backend

    async def initialize(self) -> None:
        """Load Kokoro-82M ONNX model when available, otherwise use clean fallback."""
        if self._synthesize_fn is not None:
            self._active_backend = "custom"
            return

        try:
            from kokoro_onnx import Kokoro  # type: ignore

            if self.voices_path:
                self.model = Kokoro(self.model_name, self.voices_path)
            else:
                self.model = Kokoro(self.model_name, "voices.bin")
            self._active_backend = "kokoro-onnx"
        except Exception:
            self.model = None
            self._active_backend = "fallback"

    def _fallback_synthesize(self, text: str, speed: float = 1.0) -> list[float]:
        """Generate deterministic low-amplitude audio samples proportional to text length."""
        if not text.strip():
            return []
        duration_s = max(0.08, min(4.0, (len(text) * 0.045) / max(0.25, speed)))
        count = int(duration_s * self.sample_rate)
        # Gentle 220 Hz tone envelope so downstream RMS/barge-in checks see real signal
        return [
            0.05 * math.sin(2.0 * math.pi * 220.0 * (i / self.sample_rate))
            for i in range(count)
        ]

    async def synthesize(self, text: str, speed: float = 1.0) -> Any:
        """
        Synthesize text to 24 kHz mono float32 audio.
        Returns numpy array when numpy is installed, else list[float].
        """
        if self._synthesize_fn is not None:
            raw = self._synthesize_fn(text, speed)
            if asyncio.iscoroutine(raw):
                raw = await raw
            samples = to_float_samples(raw)
        elif self.model is not None:
            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(
                None,
                lambda: self.model.create(text, voice=self.voice, speed=speed),
            )
            audio = result[0] if isinstance(result, tuple) else result
            samples = to_float_samples(audio)
        else:
            samples = self._fallback_synthesize(text, speed=speed)

        if np is not None:
            return np.asarray(samples, dtype=np.float32)
        return samples

    async def synthesize_chunks(
        self,
        text: str,
        *,
        speed: float = 1.0,
        chunk_ms: int = 80,
        cancel_token: Optional[CancellationToken] = None,
    ) -> AsyncIterator[bytes]:
        """
        Stream 24 kHz PCM16 audio chunks for `text`, stopping immediately when `cancel_token` cancels.
        """
        token = cancel_token or CancellationToken()
        self._current_token = token
        if token.is_cancelled:
            return

        audio = await self.synthesize(text, speed=speed)
        if token.is_cancelled:
            return

        samples = to_float_samples(audio)
        chunk_samples = max(1, int(round(self.sample_rate * chunk_ms / 1000.0)))
        for idx in range(0, len(samples), chunk_samples):
            if token.is_cancelled:
                break
            yield float_to_pcm16(samples[idx : idx + chunk_samples])
            await asyncio.sleep(0)

    async def synthesize_stream(
        self,
        text_stream: AsyncIterator[str],
        speed: float = 1.0,
        cancel_token: Optional[CancellationToken] = None,
    ) -> Any:
        """Synthesize streaming text segments until exhausted or cancelled."""
        token = cancel_token or CancellationToken()
        self._current_token = token
        chunks: List[float] = []
        async for text in text_stream:
            if token.is_cancelled:
                break
            audio = await self.synthesize(text, speed=speed)
            if token.is_cancelled:
                break
            chunks.extend(to_float_samples(audio))
        if np is not None:
            return np.asarray(chunks, dtype=np.float32)
        return chunks

    def cancel(self, reason: str = "barge_in") -> bool:
        """Immediately cancel any active streaming synthesis."""
        if self._current_token is not None:
            return self._current_token.cancel(reason)
        return False

    async def shutdown(self) -> None:
        """Cleanup Kokoro resources."""
        self.cancel("shutdown")
        self.model = None
        self._active_backend = "uninitialized"
