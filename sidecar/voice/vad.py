"""Local Silero VAD (< 1% CPU) with speech start/end detection and barge-in onset."""

from __future__ import annotations

import asyncio
import math
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, AsyncIterator, Callable, Deque, Optional, Sequence, Tuple

from .audio import DEFAULT_SAMPLE_RATE, to_float_samples

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None  # type: ignore

try:
    import torch  # type: ignore
except ImportError:  # pragma: no cover
    torch = None  # type: ignore


class VadState(str, Enum):
    SILENCE = "silence"
    SPEECH_START = "speech_start"
    SPEECH = "speech"
    SPEECH_END = "speech_end"


@dataclass
class VadResult:
    """Detailed VAD evaluation result for a 16 kHz audio frame."""

    speech_detected: bool
    speech_ended: bool
    speech_onset: bool
    in_speech: bool
    confidence: float
    state: VadState
    processing_ms: float
    cpu_ratio: float
    segment_samples: Optional[list[float]] = None


class _LowCpuDspVad:
    """
    Lightweight pure-Python DSP voice activity estimator (< 0.5% CPU on 16 kHz frames).
    Used as an offline/bare-environment fallback when Silero ONNX/Torch wheels are unavailable.
    Combines adaptive noise floor tracking, speech-band (300-3400 Hz) energy ratio,
    and zero-crossing rate discrimination to separate speech from silence and tonal hums.
    """

    def __init__(self, sample_rate: int = DEFAULT_SAMPLE_RATE):
        self.sample_rate = sample_rate
        self._noise_rms = 0.004

    def reset(self) -> None:
        self._noise_rms = 0.004

    def __call__(self, frame: Sequence[float], sample_rate: int) -> float:
        n = len(frame)
        if n == 0:
            return 0.0

        sq_sum = 0.0
        zero_crossings = 0
        prev = frame[0]
        # 1st-order high-pass diff emphasizes speech formants over 60 Hz hum
        hp_sq_sum = 0.0

        for i, s in enumerate(frame):
            sq_sum += s * s
            if i > 0:
                diff = s - prev
                hp_sq_sum += diff * diff
                if (s >= 0.0 > prev) or (s < 0.0 <= prev):
                    zero_crossings += 1
                prev = s

        rms = math.sqrt(sq_sum / n)
        hp_rms = math.sqrt(hp_sq_sum / max(1, n - 1))
        zcr = zero_crossings / max(1, n - 1)

        # Quiet frames update the adaptive noise floor slowly
        if rms < self._noise_rms * 2.2:
            self._noise_rms = 0.92 * self._noise_rms + 0.08 * max(rms, 0.001)

        snr = rms / max(self._noise_rms, 0.002)
        if rms < 0.012 or snr < 2.2:
            return min(0.25, snr * 0.08)

        # Speech typically has ZCR in ~0.02..0.42 and healthy high-pass formant energy
        formant_ratio = hp_rms / max(rms, 1e-6)
        zcr_score = 1.0 if 0.015 <= zcr <= 0.45 else 0.45
        formant_score = min(1.0, formant_ratio / 0.35)
        energy_score = min(1.0, (snr - 1.5) / 6.0)

        prob = 0.55 * energy_score + 0.25 * formant_score + 0.20 * zcr_score
        return max(0.0, min(1.0, prob))


class SileroVAD:
    """
    Silero VAD for low-latency 16 kHz voice activity detection (< 1% CPU target).

    Supports:
      1. Custom probability function (for deterministic fixture testing)
      2. `silero_vad` package (`onnx=True` for minimal CPU overhead)
      3. `torch.hub` (`snakers4/silero-vad`, single-threaded)
      4. Low-CPU pure-Python DSP fallback when torch/onnx wheels are unavailable
    """

    def __init__(
        self,
        threshold: float = 0.5,
        min_speech_duration_ms: int = 250,
        min_silence_duration_ms: int = 500,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        frame_duration_ms: int = 30,
        pre_roll_ms: int = 150,
        barge_in_onset_frames: int = 2,
        backend: str = "auto",
        prob_fn: Optional[Callable[[Sequence[float], int], float]] = None,
    ):
        if sample_rate not in (8000, 16000):
            raise ValueError(f"SileroVAD requires 8000 or 16000 Hz audio, got {sample_rate}")

        self.threshold = threshold
        self.min_speech_duration_ms = min_speech_duration_ms
        self.min_silence_duration_ms = min_silence_duration_ms
        self.sample_rate = sample_rate
        self.frame_duration_ms = frame_duration_ms
        self.pre_roll_ms = pre_roll_ms
        self.barge_in_onset_frames = max(1, barge_in_onset_frames)
        self.backend = backend
        self._custom_prob_fn = prob_fn

        self.model: Any = None
        self.utils: Any = None
        self._active_backend: str = "uninitialized"
        self._dsp_fallback = _LowCpuDspVad(sample_rate=sample_rate)

        # Silero v5 prefers 512 samples at 16 kHz (32 ms); 480 (30 ms) works for v4 & DSP
        self._frame_size = 512 if (sample_rate == 16000 and frame_duration_ms == 32) else int(
            round(sample_rate * frame_duration_ms / 1000.0)
        )
        self._effective_frame_ms = (self._frame_size / sample_rate) * 1000.0

        self._audio_buffer: list[float] = []
        self._speech_frames = 0
        self._silence_frames = 0
        self._onset_frames = 0
        self._in_speech = False
        self._onset_emitted = False

        pre_roll_frames = max(1, int(math.ceil(pre_roll_ms / max(1.0, self._effective_frame_ms))))
        self._pre_roll: Deque[list[float]] = deque(maxlen=pre_roll_frames)
        self._active_segment: list[float] = []

        # CPU / latency telemetry
        self._total_frames = 0
        self._total_process_ns = 0
        self._max_process_ms = 0.0
        self._last_process_ms = 0.0

    @property
    def active_backend(self) -> str:
        return self._active_backend

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    @property
    def frame_size(self) -> int:
        return self._frame_size

    @property
    def metrics(self) -> dict[str, Any]:
        total_audio_ms = self._total_frames * self._effective_frame_ms
        total_proc_ms = self._total_process_ns / 1_000_000.0
        cpu_percent = (total_proc_ms / total_audio_ms * 100.0) if total_audio_ms > 0 else 0.0
        avg_ms = (total_proc_ms / self._total_frames) if self._total_frames > 0 else 0.0
        return {
            "backend": self._active_backend,
            "sampleRate": self.sample_rate,
            "frameSize": self._frame_size,
            "totalFrames": self._total_frames,
            "avgProcessMs": round(avg_ms, 4),
            "maxProcessMs": round(self._max_process_ms, 4),
            "lastProcessMs": round(self._last_process_ms, 4),
            "cpuPercent": round(cpu_percent, 4),
        }

    async def initialize(self) -> None:
        """Load Silero VAD model (ONNX preferred for <1% CPU) or fallback cleanly."""
        if self._custom_prob_fn is not None or self.backend == "custom":
            self._active_backend = "custom"
            return

        if self.backend == "dsp-fallback":
            self._active_backend = "dsp-fallback"
            return

        if self.backend in ("auto", "silero-package"):
            try:
                from silero_vad import load_silero_vad  # type: ignore

                self.model = load_silero_vad(onnx=True)
                self._frame_size = 512 if self.sample_rate == 16000 else 256
                self._effective_frame_ms = (self._frame_size / self.sample_rate) * 1000.0
                self._active_backend = "silero-onnx"
                return
            except Exception:
                if self.backend == "silero-package":
                    raise

        if self.backend in ("auto", "silero-torch") and torch is not None:
            try:
                torch.set_num_threads(1)
                self.model, self.utils = torch.hub.load(
                    repo_or_dir="snakers4/silero-vad",
                    model="silero_vad",
                    force_reload=False,
                    trust_repo=True,
                )
                self.model.eval()
                self._frame_size = 512 if self.sample_rate == 16000 else 256
                self._effective_frame_ms = (self._frame_size / self.sample_rate) * 1000.0
                self._active_backend = "silero-torch"
                return
            except Exception:
                if self.backend == "silero-torch":
                    raise

        self.model = None
        self._active_backend = "dsp-fallback"

    def _score_frame(self, frame: Sequence[float]) -> float:
        if self._custom_prob_fn is not None:
            return float(self._custom_prob_fn(frame, self.sample_rate))

        if self.model is not None and torch is not None:
            with torch.no_grad():
                if np is not None:
                    arr = np.asarray(frame, dtype=np.float32)
                    tensor = torch.from_numpy(arr)
                else:
                    tensor = torch.tensor(list(frame), dtype=torch.float32)
                return float(self.model(tensor, self.sample_rate).item())

        return self._dsp_fallback(frame, self.sample_rate)

    def process_frame_sync(self, audio_chunk: Optional[Any] = None) -> VadResult:
        """Synchronous low-overhead frame processing returning rich VadResult."""
        if self._active_backend == "uninitialized":
            self._active_backend = "custom" if self._custom_prob_fn is not None else "dsp-fallback"

        if audio_chunk is None:
            samples = [0.0] * self._frame_size
        else:
            samples = to_float_samples(audio_chunk)

        if samples:
            self._audio_buffer.extend(samples)

        speech_detected = False
        speech_ended = False
        speech_onset = False
        confidence = 0.0
        state = VadState.SPEECH if self._in_speech else VadState.SILENCE
        completed_segment: Optional[list[float]] = None

        t_start = time.perf_counter_ns()
        frames_processed = 0

        while len(self._audio_buffer) >= self._frame_size:
            frame = self._audio_buffer[: self._frame_size]
            del self._audio_buffer[: self._frame_size]
            frames_processed += 1

            prob = self._score_frame(frame)
            confidence = prob

            if prob >= self.threshold:
                self._speech_frames += 1
                self._onset_frames += 1
                self._silence_frames = 0

                if not self._onset_emitted and self._onset_frames >= self.barge_in_onset_frames:
                    self._onset_emitted = True
                    speech_onset = True

                if not self._in_speech:
                    if not self._active_segment:
                        for pre in self._pre_roll:
                            self._active_segment.extend(pre)
                    self._active_segment.extend(frame)
                    if self._speech_frames * self._effective_frame_ms >= self.min_speech_duration_ms:
                        self._in_speech = True
                        speech_detected = True
                        state = VadState.SPEECH_START
                else:
                    self._active_segment.extend(frame)
                    state = VadState.SPEECH
            else:
                self._silence_frames += 1
                self._speech_frames = 0

                if self._in_speech:
                    self._active_segment.extend(frame)
                    if self._silence_frames * self._effective_frame_ms >= self.min_silence_duration_ms:
                        self._in_speech = False
                        self._onset_frames = 0
                        self._onset_emitted = False
                        speech_ended = True
                        state = VadState.SPEECH_END
                        completed_segment = list(self._active_segment)
                        self._active_segment.clear()
                else:
                    self._onset_frames = 0
                    self._onset_emitted = False
                    self._active_segment.clear()
                    self._pre_roll.append(frame)

        t_elapsed_ns = time.perf_counter_ns() - t_start
        proc_ms = t_elapsed_ns / 1_000_000.0
        if frames_processed > 0:
            self._total_frames += frames_processed
            self._total_process_ns += t_elapsed_ns
            self._last_process_ms = proc_ms
            if proc_ms > self._max_process_ms:
                self._max_process_ms = proc_ms
            audio_window_ms = frames_processed * self._effective_frame_ms
            cpu_ratio = proc_ms / max(audio_window_ms, 1e-6)
        else:
            cpu_ratio = 0.0

        return VadResult(
            speech_detected=speech_detected,
            speech_ended=speech_ended,
            speech_onset=speech_onset,
            in_speech=self._in_speech,
            confidence=confidence,
            state=state,
            processing_ms=proc_ms,
            cpu_ratio=cpu_ratio,
            segment_samples=completed_segment,
        )

    async def process_frame(self, audio_chunk: Optional[Any] = None) -> VadResult:
        """Async wrapper returning detailed VadResult."""
        return self.process_frame_sync(audio_chunk)

    async def process(self, audio_chunk: Optional[Any] = None) -> Tuple[bool, float]:
        """
        Backwards-compatible VAD processing method.
        Returns (speech_detected, confidence).
        """
        result = self.process_frame_sync(audio_chunk)
        return result.speech_detected, result.confidence

    async def process_stream(self, audio_stream: AsyncIterator[Any]) -> Tuple[bool, float]:
        """Process audio stream (async generator) until first speech start."""
        async for chunk in audio_stream:
            detected, conf = await self.process(chunk)
            if detected:
                return True, conf
        return False, 0.0

    def flush_segment(self) -> Optional[list[float]]:
        """Force-flush any buffered speech segment (e.g. on manual stop)."""
        if not self._active_segment:
            return None
        segment = list(self._active_segment)
        self.reset()
        return segment

    def reset(self) -> None:
        """Reset VAD state and buffers."""
        self._audio_buffer.clear()
        self._speech_frames = 0
        self._silence_frames = 0
        self._onset_frames = 0
        self._in_speech = False
        self._onset_emitted = False
        self._pre_roll.clear()
        self._active_segment.clear()
        self._dsp_fallback.reset()
        if self.model is not None and hasattr(self.model, "reset_states"):
            try:
                self.model.reset_states()
            except Exception:
                pass

    async def shutdown(self) -> None:
        """Cleanup VAD resources."""
        self.reset()
        self.model = None
        self.utils = None
        self._active_backend = "uninitialized"
