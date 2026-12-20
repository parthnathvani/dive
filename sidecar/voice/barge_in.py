"""Immediate barge-in interruption and cancellation controller."""

from __future__ import annotations

import asyncio
import inspect
import time
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional

from .vad import VadResult


class CancellationToken:
    """Thread-safe / async-compatible cancellation primitive for turns and TTS streams."""

    def __init__(self) -> None:
        self._cancelled = False
        self._reason: Optional[str] = None
        self._cancelled_at_ns: Optional[int] = None
        self._event: Optional[asyncio.Event] = None
        self._callbacks: List[Callable[[str], Any]] = []

    @property
    def is_cancelled(self) -> bool:
        return self._cancelled

    @property
    def reason(self) -> Optional[str]:
        return self._reason

    @property
    def cancelled_at_ns(self) -> Optional[int]:
        return self._cancelled_at_ns

    def add_callback(self, callback: Callable[[str], Any]) -> None:
        if self._cancelled:
            self._invoke_callback(callback, self._reason or "cancelled")
        else:
            self._callbacks.append(callback)

    def _invoke_callback(self, callback: Callable[[str], Any], reason: str) -> None:
        res = callback(reason)
        if inspect.isawaitable(res):
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(res)
            except RuntimeError:
                pass

    def cancel(self, reason: str = "barge_in") -> bool:
        """Cancel token immediately; returns True if this call transitioned state."""
        if self._cancelled:
            return False
        self._cancelled = True
        self._reason = reason
        self._cancelled_at_ns = time.perf_counter_ns()
        if self._event is not None:
            self._event.set()
        for cb in list(self._callbacks):
            self._invoke_callback(cb, reason)
        self._callbacks.clear()
        return True

    async def wait(self) -> str:
        """Suspend until cancelled and return the cancellation reason."""
        if self._cancelled:
            return self._reason or "cancelled"
        if self._event is None:
            self._event = asyncio.Event()
        await self._event.wait()
        return self._reason or "cancelled"


@dataclass(frozen=True)
class BargeInEvent:
    """Event emitted immediately when user speech interrupts active speech or action."""

    turn_id: str
    transcript: str
    confidence: float
    interrupted_speaking: bool
    interrupted_acting: bool
    latency_ms: float
    timestamp_ms: float

    def to_ipc_data(self) -> dict[str, Any]:
        return {
            "transcript": self.transcript,
            "turnId": self.turn_id,
            "confidence": round(self.confidence, 4),
            "interruptedSpeaking": self.interrupted_speaking,
            "interruptedActing": self.interrupted_acting,
            "latencyMs": round(self.latency_ms, 3),
            "timestampMs": round(self.timestamp_ms, 2),
        }


class BargeInController:
    """
    Monitors assistant speaking/acting state and immediately cancels active turns
    when local VAD detects user speech onset.
    """

    def __init__(
        self,
        enabled: bool = True,
        cooldown_ms: float = 250.0,
        on_barge_in: Optional[Callable[[BargeInEvent], Any]] = None,
    ):
        self.enabled = enabled
        self.cooldown_ms = cooldown_ms
        self._on_barge_in = on_barge_in

        self._assistant_speaking = False
        self._assistant_acting = False
        self._active_turn_id: Optional[str] = None
        self._active_token: Optional[CancellationToken] = None
        self._turn_counter = 0
        self._last_barge_in_ms = 0.0
        self._events: List[BargeInEvent] = []

    @property
    def assistant_speaking(self) -> bool:
        return self._assistant_speaking

    @property
    def assistant_acting(self) -> bool:
        return self._assistant_acting

    @property
    def is_interruptible(self) -> bool:
        return self.enabled and (self._assistant_speaking or self._assistant_acting)

    @property
    def active_turn_id(self) -> Optional[str]:
        return self._active_turn_id

    @property
    def active_token(self) -> Optional[CancellationToken]:
        return self._active_token

    @property
    def history(self) -> List[BargeInEvent]:
        return list(self._events)

    def begin_turn(
        self,
        turn_id: Optional[str] = None,
        speaking: bool = False,
        acting: bool = False,
    ) -> CancellationToken:
        """Start an interruptible assistant speaking/acting turn and return its CancellationToken."""
        if turn_id is None:
            self._turn_counter += 1
            turn_id = f"turn-{self._turn_counter}"

        self._active_turn_id = turn_id
        self._assistant_speaking = speaking
        self._assistant_acting = acting
        self._active_token = CancellationToken()
        return self._active_token

    def set_assistant_state(
        self,
        speaking: Optional[bool] = None,
        acting: Optional[bool] = None,
        turn_id: Optional[str] = None,
    ) -> CancellationToken:
        """Update assistant speaking/acting state, creating a token if none is active."""
        if speaking is not None:
            self._assistant_speaking = speaking
        if acting is not None:
            self._assistant_acting = acting
        if turn_id is not None:
            self._active_turn_id = turn_id

        if (self._assistant_speaking or self._assistant_acting) and (
            self._active_token is None or self._active_token.is_cancelled
        ):
            if self._active_turn_id is None:
                self._turn_counter += 1
                self._active_turn_id = f"turn-{self._turn_counter}"
            self._active_token = CancellationToken()

        if not self._assistant_speaking and not self._assistant_acting:
            self._active_turn_id = None
        return self._active_token or CancellationToken()

    def end_turn(self, turn_id: Optional[str] = None) -> None:
        """Mark the current assistant speaking/acting turn finished."""
        if turn_id is not None and self._active_turn_id != turn_id:
            return
        self._assistant_speaking = False
        self._assistant_acting = False
        self._active_turn_id = None

    def _emit_barge_in(self, event: BargeInEvent) -> None:
        self._events.append(event)
        if self._on_barge_in is not None:
            res = self._on_barge_in(event)
            if inspect.isawaitable(res):
                try:
                    loop = asyncio.get_running_loop()
                    loop.create_task(res)
                except RuntimeError:
                    pass

    def on_vad_result(
        self,
        vad_result: VadResult,
        partial_transcript: str = "",
    ) -> Optional[BargeInEvent]:
        """
        Check whether a VAD result should trigger an immediate barge-in interruption.
        Fires synchronously on speech onset while the assistant is speaking or acting.
        """
        if not self.is_interruptible:
            return None

        if not (vad_result.speech_onset or vad_result.speech_detected or vad_result.in_speech):
            return None

        now_ms = time.monotonic() * 1000.0
        if (now_ms - self._last_barge_in_ms) < self.cooldown_ms:
            return None

        return self._execute_interrupt(
            confidence=vad_result.confidence,
            transcript=partial_transcript,
            onset_ms=now_ms,
        )

    def trigger_manual(self, transcript: str = "", reason: str = "manual_barge_in") -> Optional[BargeInEvent]:
        """Trigger immediate cancellation explicitly (e.g. from UI or hotkey)."""
        if not (self._assistant_speaking or self._assistant_acting):
            return None
        return self._execute_interrupt(
            confidence=1.0,
            transcript=transcript,
            onset_ms=time.monotonic() * 1000.0,
            reason=reason,
        )

    def _execute_interrupt(
        self,
        confidence: float,
        transcript: str,
        onset_ms: float,
        reason: str = "user_speech_barge_in",
    ) -> BargeInEvent:
        t0 = time.perf_counter_ns()
        was_speaking = self._assistant_speaking
        was_acting = self._assistant_acting
        turn_id = self._active_turn_id or "turn-unknown"

        if self._active_token is not None:
            self._active_token.cancel(reason)

        self._assistant_speaking = False
        self._assistant_acting = False
        self._active_turn_id = None
        self._last_barge_in_ms = onset_ms

        latency_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        event = BargeInEvent(
            turn_id=turn_id,
            transcript=transcript,
            confidence=confidence,
            interrupted_speaking=was_speaking,
            interrupted_acting=was_acting,
            latency_ms=latency_ms,
            timestamp_ms=onset_ms,
        )
        self._emit_barge_in(event)
        return event

    def reset(self) -> None:
        """Reset controller state and cancel any active turn."""
        if self._active_token is not None and not self._active_token.is_cancelled:
            self._active_token.cancel("reset")
        self._assistant_speaking = False
        self._assistant_acting = False
        self._active_turn_id = None
        self._active_token = None
        self._last_barge_in_ms = 0.0
