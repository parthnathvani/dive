"""16 kHz microphone streaming, PCM/WAV fixture I/O, and audio telemetry."""

from __future__ import annotations

import asyncio
import math
import struct
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Iterable, Iterator, Optional, Sequence, Tuple, Union

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover - optional in bare environments
    np = None  # type: ignore


DEFAULT_SAMPLE_RATE = 16000
DEFAULT_CHANNELS = 1
DEFAULT_FRAME_DURATION_MS = 30  # 480 samples at 16 kHz (512 also supported for Silero v5)
_BAND_FREQS_HZ = (250.0, 750.0, 1800.0, 3800.0)


@dataclass(frozen=True)
class AudioStreamConfig:
    """Configuration for 16 kHz mono microphone streaming."""

    sample_rate: int = DEFAULT_SAMPLE_RATE
    channels: int = DEFAULT_CHANNELS
    frame_duration_ms: int = DEFAULT_FRAME_DURATION_MS
    frame_samples: Optional[int] = None
    device: Optional[Union[int, str]] = None
    max_queue_frames: int = 64
    backend: str = "auto"  # "auto" | "sounddevice" | "pyaudio" | "mock"

    @property
    def resolved_frame_samples(self) -> int:
        if self.frame_samples is not None and self.frame_samples > 0:
            return self.frame_samples
        return max(1, int(round(self.sample_rate * self.frame_duration_ms / 1000.0)))


@dataclass(frozen=True)
class AudioTelemetry:
    """Real-time audio amplitude and 4-band spectrum telemetry for the HUD."""

    rms: float
    peak: float
    dbfs: float
    bands: list[float]
    clipped: bool
    timestamp_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "rms": round(self.rms, 5),
            "peak": round(self.peak, 5),
            "dbfs": round(self.dbfs, 2),
            "bands": [round(b, 4) for b in self.bands],
            "clipped": self.clipped,
            "timestampMs": round(self.timestamp_ms, 2),
        }


@dataclass
class AudioFrame:
    """Single 16 kHz mono audio frame."""

    samples: list[float]
    pcm16: bytes
    sample_rate: int = DEFAULT_SAMPLE_RATE
    timestamp_ms: float = 0.0
    sequence: int = 0
    telemetry: Optional[AudioTelemetry] = None


def to_float_samples(data: Any) -> list[float]:
    """Normalize PCM16 bytes, numpy arrays, or sequences into float32-range [-1.0, 1.0] list."""
    if data is None:
        return []
    if isinstance(data, (bytes, bytearray, memoryview)):
        return pcm16_to_float(bytes(data))
    if np is not None and isinstance(data, np.ndarray):
        if data.dtype.kind in ("i", "u"):
            return [max(-1.0, min(1.0, float(v) / 32768.0)) for v in data.reshape(-1).tolist()]
        return [float(v) for v in data.reshape(-1).tolist()]
    if isinstance(data, list):
        return [float(v) for v in data]
    return [float(v) for v in data]


def pcm16_to_float(data: bytes) -> list[float]:
    """Convert little-endian signed 16-bit PCM bytes to float samples in [-1.0, 1.0]."""
    sample_count = len(data) // 2
    if sample_count == 0:
        return []
    ints = struct.unpack(f"<{sample_count}h", data[: sample_count * 2])
    return [v / 32768.0 for v in ints]


def float_to_pcm16(samples: Sequence[float]) -> bytes:
    """Convert float samples in [-1.0, 1.0] to little-endian signed 16-bit PCM bytes."""
    if not samples:
        return b""
    clamped = [max(-32768, min(32767, int(round(s * 32767.0)))) for s in samples]
    return struct.pack(f"<{len(clamped)}h", *clamped)


def downmix_to_mono(samples: Sequence[float], channels: int) -> list[float]:
    """Average interleaved multi-channel samples into mono."""
    if channels <= 1 or not samples:
        return list(samples)
    frame_count = len(samples) // channels
    mono: list[float] = []
    for i in range(frame_count):
        base = i * channels
        mono.append(sum(samples[base : base + channels]) / channels)
    return mono


def resample_linear(samples: Sequence[float], src_rate: int, dst_rate: int) -> list[float]:
    """Lightweight linear resampler for normalizing mic/fixture audio to 16 kHz."""
    if src_rate <= 0 or dst_rate <= 0:
        raise ValueError("Sample rates must be positive")
    if src_rate == dst_rate or len(samples) <= 1:
        return list(samples)
    out_len = max(1, int(round(len(samples) * dst_rate / src_rate)))
    if out_len == 1:
        return [float(samples[0])]
    ratio = (len(samples) - 1) / (out_len - 1)
    out: list[float] = []
    for i in range(out_len):
        pos = i * ratio
        idx = int(pos)
        frac = pos - idx
        if idx + 1 < len(samples):
            out.append(samples[idx] * (1.0 - frac) + samples[idx + 1] * frac)
        else:
            out.append(float(samples[idx]))
    return out


def _goertzel_magnitude(samples: Sequence[float], target_hz: float, sample_rate: int) -> float:
    """Fast single-bin Goertzel magnitude normalized to [0.0, 1.0]."""
    n = len(samples)
    if n == 0 or sample_rate <= 0:
        return 0.0
    k = 0.5 + (n * target_hz) / sample_rate
    omega = (2.0 * math.pi * k) / n
    coeff = 2.0 * math.cos(omega)
    q0 = 0.0
    q1 = 0.0
    q2 = 0.0
    for s in samples:
        q0 = coeff * q1 - q2 + s
        q2 = q1
        q1 = q0
    power = max(0.0, q1 * q1 + q2 * q2 - q1 * q2 * coeff)
    mag = (2.0 * math.sqrt(power)) / n
    return min(1.0, mag)


def compute_telemetry(
    samples: Any,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    timestamp_ms: Optional[float] = None,
) -> AudioTelemetry:
    """Compute RMS, peak, dBFS, and 4 normalized spectral bands for HUD telemetry."""
    ts = timestamp_ms if timestamp_ms is not None else time.monotonic() * 1000.0
    buf = to_float_samples(samples)
    n = len(buf)
    if n == 0:
        return AudioTelemetry(
            rms=0.0,
            peak=0.0,
            dbfs=-96.0,
            bands=[0.0, 0.0, 0.0, 0.0],
            clipped=False,
            timestamp_ms=ts,
        )

    sq_sum = 0.0
    peak = 0.0
    for s in buf:
        a = abs(s)
        if a > peak:
            peak = a
        sq_sum += s * s
    rms = math.sqrt(sq_sum / n)
    dbfs = 20.0 * math.log10(max(rms, 1e-5))
    clipped = peak >= 0.99

    # Compute 4 speech/ambient frequency band levels with soft perceptual gain
    bands = [
        min(1.0, _goertzel_magnitude(buf, freq, sample_rate) * 2.5 + rms * 0.35)
        for freq in _BAND_FREQS_HZ
    ]
    return AudioTelemetry(
        rms=min(1.0, rms),
        peak=min(1.0, peak),
        dbfs=max(-96.0, dbfs),
        bands=bands,
        clipped=clipped,
        timestamp_ms=ts,
    )


def load_wav_fixture(
    path: Union[str, Path],
    target_sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> Tuple[list[float], int]:
    """Load a PCM WAV audio fixture and normalize to mono float samples at target_sample_rate."""
    wav_path = Path(path)
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        src_rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        samples = pcm16_to_float(raw)
    elif sampwidth == 1:
        samples = [(b - 128) / 128.0 for b in raw]
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if channels > 1:
        samples = downmix_to_mono(samples, channels)
    if target_sample_rate and src_rate != target_sample_rate:
        samples = resample_linear(samples, src_rate, target_sample_rate)
        return samples, target_sample_rate
    return samples, src_rate


def save_wav_fixture(
    path: Union[str, Path],
    samples: Any,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> Path:
    """Write float or PCM16 samples to a mono 16-bit WAV file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pcm = samples if isinstance(samples, (bytes, bytearray)) else float_to_pcm16(to_float_samples(samples))
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return out_path


def iter_audio_frames(
    samples: Any,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    frame_samples: int = 480,
    pad_last: bool = True,
) -> Iterator[AudioFrame]:
    """Slice an audio buffer into fixed-size 16 kHz AudioFrame chunks."""
    buf = to_float_samples(samples)
    total = len(buf)
    seq = 0
    for start in range(0, total, frame_samples):
        chunk = buf[start : start + frame_samples]
        if len(chunk) < frame_samples:
            if not pad_last:
                break
            chunk = chunk + [0.0] * (frame_samples - len(chunk))
        ts_ms = (start / sample_rate) * 1000.0
        yield AudioFrame(
            samples=chunk,
            pcm16=float_to_pcm16(chunk),
            sample_rate=sample_rate,
            timestamp_ms=ts_ms,
            sequence=seq,
            telemetry=compute_telemetry(chunk, sample_rate, ts_ms),
        )
        seq += 1


def generate_speech_like_signal(
    duration_ms: int,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    fundamental_hz: float = 165.0,
    amplitude: float = 0.45,
    syllable_hz: float = 4.5,
) -> list[float]:
    """Generate a synthetic voiced multi-formant speech-like fixture for deterministic tests."""
    count = max(1, int(round(sample_rate * duration_ms / 1000.0)))
    samples: list[float] = []
    for i in range(count):
        t = i / sample_rate
        envelope = 0.35 + 0.65 * max(0.0, math.sin(2.0 * math.pi * syllable_hz * t))
        voiced = (
            0.50 * math.sin(2.0 * math.pi * fundamental_hz * t)
            + 0.32 * math.sin(2.0 * math.pi * 520.0 * t)
            + 0.18 * math.sin(2.0 * math.pi * 1450.0 * t)
            + 0.08 * math.sin(2.0 * math.pi * 2450.0 * t)
        )
        val = max(-1.0, min(1.0, amplitude * envelope * voiced))
        samples.append(val)
    return samples


def generate_silence(
    duration_ms: int,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    noise_floor: float = 0.0,
) -> list[float]:
    """Generate a silent or low-level deterministic ambient noise fixture."""
    count = max(0, int(round(sample_rate * duration_ms / 1000.0)))
    if noise_floor <= 0.0:
        return [0.0] * count
    return [noise_floor * math.sin(2.0 * math.pi * 60.0 * (i / sample_rate)) for i in range(count)]


class MicrophoneStream:
    """Async 16 kHz mono microphone input stream with live/mock/fixture backends."""

    def __init__(
        self,
        config: Optional[AudioStreamConfig] = None,
        source: Optional[Iterable[Any]] = None,
    ):
        self.config = config or AudioStreamConfig()
        self._source = source
        self._queue: asyncio.Queue[AudioFrame] = asyncio.Queue(maxsize=self.config.max_queue_frames)
        self._running = False
        self._sequence = 0
        self._dropped_frames = 0
        self._captured_frames = 0
        self._active_backend = "none"
        self._sd_stream: Any = None
        self._pyaudio: Any = None
        self._pa_stream: Any = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._feeder_task: Optional[asyncio.Task[None]] = None

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def active_backend(self) -> str:
        return self._active_backend

    @property
    def stats(self) -> dict[str, Any]:
        return {
            "backend": self._active_backend,
            "sampleRate": self.config.sample_rate,
            "channels": self.config.channels,
            "frameSamples": self.config.resolved_frame_samples,
            "capturedFrames": self._captured_frames,
            "droppedFrames": self._dropped_frames,
            "queuedFrames": self._queue.qsize(),
        }

    def _enqueue_frame(self, samples: Sequence[float], timestamp_ms: Optional[float] = None) -> None:
        buf = list(samples)
        ts = timestamp_ms if timestamp_ms is not None else time.monotonic() * 1000.0
        frame = AudioFrame(
            samples=buf,
            pcm16=float_to_pcm16(buf),
            sample_rate=self.config.sample_rate,
            timestamp_ms=ts,
            sequence=self._sequence,
            telemetry=compute_telemetry(buf, self.config.sample_rate, ts),
        )
        self._sequence += 1
        self._captured_frames += 1

        if self._queue.full():
            try:
                self._queue.get_nowait()
                self._dropped_frames += 1
            except asyncio.QueueEmpty:
                pass
        try:
            self._queue.put_nowait(frame)
        except asyncio.QueueFull:
            self._dropped_frames += 1

    async def start(self) -> str:
        """Start capturing 16 kHz frames and return the active backend name."""
        if self._running:
            return self._active_backend

        self._loop = asyncio.get_running_loop()
        self._running = True

        if self._source is not None or self.config.backend == "mock":
            self._active_backend = "mock"
            if self._source is not None:
                self._feeder_task = asyncio.create_task(self._feed_source())
            return self._active_backend

        backend = self.config.backend
        if backend in ("auto", "sounddevice"):
            if self._try_start_sounddevice():
                self._active_backend = "sounddevice"
                return self._active_backend
            if backend == "sounddevice":
                self._running = False
                raise RuntimeError("sounddevice backend requested but unavailable")

        if backend in ("auto", "pyaudio"):
            if self._try_start_pyaudio():
                self._active_backend = "pyaudio"
                return self._active_backend
            if backend == "pyaudio":
                self._running = False
                raise RuntimeError("pyaudio backend requested but unavailable")

        # Headless/no-hardware fallback allows push_samples/push_pcm16 injection
        self._active_backend = "loopback"
        return self._active_backend

    def _try_start_sounddevice(self) -> bool:
        try:
            import sounddevice as sd  # type: ignore

            frame_len = self.config.resolved_frame_samples

            def callback(indata, frames, _time_info, _status) -> None:
                if not self._running or self._loop is None:
                    return
                samples = to_float_samples(indata)
                if self.config.channels > 1:
                    samples = downmix_to_mono(samples, self.config.channels)
                self._loop.call_soon_threadsafe(self._enqueue_frame, samples[:frame_len])

            stream = sd.InputStream(
                samplerate=self.config.sample_rate,
                channels=self.config.channels,
                dtype="float32",
                blocksize=frame_len,
                device=self.config.device,
                callback=callback,
            )
            stream.start()
            self._sd_stream = stream
            return True
        except Exception:
            return False

    def _try_start_pyaudio(self) -> bool:
        try:
            import pyaudio  # type: ignore

            pa = pyaudio.PyAudio()
            frame_len = self.config.resolved_frame_samples

            def callback(in_data, _frame_count, _time_info, _status):
                if self._running and self._loop is not None:
                    samples = pcm16_to_float(in_data)
                    if self.config.channels > 1:
                        samples = downmix_to_mono(samples, self.config.channels)
                    self._loop.call_soon_threadsafe(self._enqueue_frame, samples[:frame_len])
                return (None, pyaudio.paContinue)

            stream = pa.open(
                format=pyaudio.paInt16,
                channels=self.config.channels,
                rate=self.config.sample_rate,
                input=True,
                frames_per_buffer=frame_len,
                stream_callback=callback,
            )
            stream.start_stream()
            self._pyaudio = pa
            self._pa_stream = stream
            return True
        except Exception:
            return False

    async def _feed_source(self) -> None:
        assert self._source is not None
        frame_len = self.config.resolved_frame_samples
        if hasattr(self._source, "__aiter__"):
            async for item in self._source:  # type: ignore
                if not self._running:
                    break
                samples = to_float_samples(item)
                for frame in iter_audio_frames(samples, self.config.sample_rate, frame_len):
                    self._enqueue_frame(frame.samples, frame.timestamp_ms)
        else:
            for item in self._source:  # type: ignore
                if not self._running:
                    break
                samples = to_float_samples(item)
                for frame in iter_audio_frames(samples, self.config.sample_rate, frame_len):
                    self._enqueue_frame(frame.samples, frame.timestamp_ms)
                await asyncio.sleep(0)

    def push_samples(self, samples: Any, timestamp_ms: Optional[float] = None) -> list[AudioFrame]:
        """Push arbitrary samples (sliced into 16 kHz frames) for testing or loopback input."""
        buf = to_float_samples(samples)
        frame_len = self.config.resolved_frame_samples
        emitted: list[AudioFrame] = []
        for frame in iter_audio_frames(buf, self.config.sample_rate, frame_len):
            ts = timestamp_ms if timestamp_ms is not None else frame.timestamp_ms
            self._enqueue_frame(frame.samples, ts)
            emitted.append(frame)
        return emitted

    def push_pcm16(self, pcm_bytes: bytes, timestamp_ms: Optional[float] = None) -> list[AudioFrame]:
        """Push raw PCM16 mono bytes into the 16 kHz frame stream."""
        return self.push_samples(pcm16_to_float(pcm_bytes), timestamp_ms=timestamp_ms)

    async def read_frame(self, timeout: Optional[float] = None) -> Optional[AudioFrame]:
        """Read the next queued 16 kHz AudioFrame."""
        if timeout is None:
            return await self._queue.get()
        try:
            return await asyncio.wait_for(self._queue.get(), timeout=timeout)
        except asyncio.TimeoutError:
            return None

    async def frames(self) -> AsyncIterator[AudioFrame]:
        """Yield 16 kHz audio frames while the stream is active."""
        while self._running or not self._queue.empty():
            frame = await self.read_frame(timeout=0.05)
            if frame is not None:
                yield frame

    async def stop(self) -> None:
        """Stop microphone capture and release hardware resources."""
        self._running = False
        if self._feeder_task is not None:
            self._feeder_task.cancel()
            try:
                await self._feeder_task
            except asyncio.CancelledError:
                pass
            self._feeder_task = None

        if self._sd_stream is not None:
            try:
                self._sd_stream.stop()
                self._sd_stream.close()
            except Exception:
                pass
            self._sd_stream = None

        if self._pa_stream is not None:
            try:
                self._pa_stream.stop_stream()
                self._pa_stream.close()
            except Exception:
                pass
            self._pa_stream = None

        if self._pyaudio is not None:
            try:
                self._pyaudio.terminate()
            except Exception:
                pass
            self._pyaudio = None
