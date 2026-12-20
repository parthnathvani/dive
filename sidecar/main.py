#!/usr/bin/env python3
"""
Skydive Assistant - Python Sidecar
Provides computer vision, voice processing, and UI automation capabilities
"""

import asyncio
import sys
import os
import signal
import json
from pathlib import Path
from typing import Optional
from loguru import logger

# Add sidecar to path
sys.path.insert(0, str(Path(__file__).parent))

from ipc.schema import (
    IpcMessage, IpcEvent, JsonRpcRequest, JsonRpcResponse,
    Settings, OverlayConfig, HudDock, AssistantMode,
    AiEngine, DesktopStack, SafetyMode, SidecarStatus
)
from vision.capture import ScreenCapture
from vision.diff import FrameDiff
from voice.vad import SileroVAD
from voice.stt import WhisperSTT
from voice.tts import KokoroTTS
from voice.engine import VoiceIOEngine
from automation.uia import UIAutomation
from automation.cdp import CDPAutomation
from automation.input import InputSimulator


class Sidecar:
    """Main sidecar process coordinating all subsystems"""
    
    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or Settings()
        self.running = False
        self.capture: Optional[ScreenCapture] = None
        self.frame_diff: Optional[FrameDiff] = None
        self.vad: Optional[SileroVAD] = None
        self.stt: Optional[WhisperSTT] = None
        self.tts: Optional[KokoroTTS] = None
        self.voice_engine: Optional[VoiceIOEngine] = None
        self.uia: Optional[UIAutomation] = None
        self.cdp: Optional[CDPAutomation] = None
        self.input_sim: Optional[InputSimulator] = None
        self._ipc_reader: Optional[asyncio.StreamReader] = None
        self._ipc_writer: Optional[asyncio.StreamWriter] = None
    
    async def initialize(self) -> None:
        """Initialize all subsystems"""
        logger.info("Initializing Skydive Assistant sidecar...")
        
        # Initialize screen capture
        self.capture = ScreenCapture()
        await self.capture.initialize()
        
        # Initialize frame diff
        self.frame_diff = FrameDiff()
        
        # Initialize voice processing
        self.vad = SileroVAD(
            threshold=self.settings.voice.vad_threshold,
            min_speech_duration_ms=self.settings.voice.vad_min_speech_duration_ms,
            min_silence_duration_ms=self.settings.voice.vad_min_silence_duration_ms,
        )
        await self.vad.initialize()
        
        self.stt = WhisperSTT(model=self.settings.providers.local_whisper_model)
        await self.stt.initialize()
        
        self.tts = KokoroTTS(model=self.settings.providers.local_tts_model)
        await self.tts.initialize()

        self.voice_engine = VoiceIOEngine(
            self.settings,
            vad=self.vad,
            emit_event=self.send_event,
        )
        await self.voice_engine.adapter.connect()
        
        # Initialize automation
        self.uia = UIAutomation()
        await self.uia.initialize()
        
        self.cdp = CDPAutomation()
        await self.cdp.initialize()
        
        self.input_sim = InputSimulator()
        await self.input_sim.initialize()
        
        logger.info("All subsystems initialized")
    
    async def start_ipc(self, host: str = "127.0.0.1", port: int = 8765) -> None:
        """Start IPC connection to Rust core"""
        logger.info(f"Connecting to Rust core at {host}:{port}...")
        self._ipc_reader, self._ipc_writer = await asyncio.open_connection(host, port)
        
        # Send ready status
        await self.send_event(IpcEvent.sidecar_status(SidecarStatus.READY))
        
        # Start message loop
        asyncio.create_task(self._ipc_loop())
    
    async def _ipc_loop(self) -> None:
        """Process incoming IPC messages"""
        try:
            while self.running and self._ipc_reader:
                line = await self._ipc_reader.readline()
                if not line:
                    break
                
                try:
                    message = IpcMessage.from_json(line.decode().strip())
                    await self._handle_message(message)
                except json.JSONDecodeError:
                    logger.warning("Failed to decode IPC message")
                except Exception as e:
                    logger.error(f"Error handling IPC message: {e}")
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"IPC loop error: {e}")
            await self.send_event(IpcEvent.sidecar_status(SidecarStatus.ERROR, str(e)))
    
    async def _handle_message(self, message: IpcMessage) -> None:
        """Handle incoming IPC message"""
        if isinstance(message.message, JsonRpcRequest):
            await self._handle_request(message.message)
        elif isinstance(message.message, IpcEvent):
            await self._handle_event(message.message)
    
    async def _handle_request(self, request: JsonRpcRequest) -> None:
        """Handle JSON-RPC request"""
        response = JsonRpcResponse(id=request.id)
        
        try:
            if request.method == "vision.capture":
                frame = await self.capture.capture_frame()
                response.result = {
                    "frame_id": str(frame.frame_id),
                    "width": frame.width,
                    "height": frame.height,
                    "timestamp": frame.timestamp.isoformat(),
                }
            elif request.method == "vision.diff":
                # Frame diff request
                response.result = {"changed": True, "regions": []}
            elif request.method == "voice.vad":
                audio = (request.params or {}).get("audio")
                result = await self.vad.process_frame(audio) if self.vad else None
                response.result = {
                    "speech_detected": bool(result and result.speech_detected),
                    "speech_ended": bool(result and result.speech_ended),
                    "in_speech": bool(result and result.in_speech),
                    "confidence": result.confidence if result else 0.0,
                    "processing_ms": result.processing_ms if result else 0.0,
                }
            elif request.method == "voice.stt":
                audio = (request.params or {}).get("audio")
                language = (request.params or {}).get("language")
                text = await self.stt.transcribe(audio, language=language) if (self.stt and audio) else ""
                response.result = {"text": text}
            elif request.method == "voice.tts":
                text = (request.params or {}).get("text", "")
                speed = float((request.params or {}).get("speed", 1.0))
                audio = await self.tts.synthesize(text, speed=speed) if (self.tts and text) else []
                audio_list = audio.tolist() if hasattr(audio, "tolist") else list(audio)
                response.result = {"audio": audio_list, "sampleRate": self.tts.sample_rate if self.tts else 24000}
            elif request.method == "voice.start":
                if self.voice_engine:
                    await self.voice_engine.start()
                response.result = {
                    "started": True,
                    "adapter": self.voice_engine.adapter.name if self.voice_engine else "none",
                }
            elif request.method == "voice.stop":
                if self.voice_engine:
                    await self.voice_engine.stop()
                response.result = {"stopped": True}
            elif request.method == "voice.barge_in":
                transcript = (request.params or {}).get("transcript", "")
                evt = self.voice_engine.barge_in.trigger_manual(transcript=transcript) if self.voice_engine else None
                if evt is not None:
                    await self.send_event(IpcEvent.voice_barge_in(evt.transcript, turn_id=evt.turn_id, latency_ms=evt.latency_ms))
                response.result = {"interrupted": evt is not None}
            elif request.method == "voice.status":
                response.result = {
                    "vad": self.vad.metrics if self.vad else None,
                    "mic": self.voice_engine.mic.stats if self.voice_engine else None,
                    "adapter": self.voice_engine.adapter.name if self.voice_engine else None,
                    "assistantSpeaking": self.voice_engine.barge_in.assistant_speaking if self.voice_engine else False,
                    "assistantActing": self.voice_engine.barge_in.assistant_acting if self.voice_engine else False,
                }
            elif request.method == "automation.uia.find":
                # UIA element find
                response.result = {"elements": []}
            elif request.method == "automation.cdp.execute":
                # CDP command
                response.result = {"result": None}
            elif request.method == "automation.input.execute":
                # Input simulation
                response.result = {"success": True}
            elif request.method == "settings.get":
                response.result = self.settings.__dict__
            elif request.method == "settings.set":
                if request.params:
                    # Update settings
                    response.result = {"success": True}
            else:
                response.error = JsonRpcError(-32601, f"Method not found: {request.method}")
        except Exception as e:
            logger.error(f"Error handling request {request.method}: {e}")
            response.error = JsonRpcError(-32603, str(e))
        
        await self.send_response(response)
    
    async def _handle_event(self, event: IpcEvent) -> None:
        """Handle IPC event"""
        logger.debug(f"Received event: {event.event}")
        
        if event.event == "kill_switch_triggered":
            await self.shutdown()
        elif event.event == "overlay_config_updated":
            if self.capture:
                await self.capture.update_config(event.data.get("config", {}))
    
    async def send_event(self, event: IpcEvent) -> None:
        """Send event to Rust core"""
        if self._ipc_writer:
            message = IpcMessage(event)
            self._ipc_writer.write((message.to_json() + "\n").encode())
            await self._ipc_writer.drain()
    
    async def send_response(self, response: JsonRpcResponse) -> None:
        """Send JSON-RPC response"""
        if self._ipc_writer:
            self._ipc_writer.write((response.to_json() + "\n").encode())
            await self._ipc_writer.drain()
    
    async def run(self) -> None:
        """Main run loop"""
        self.running = True
        logger.info("Sidecar running")
        
        # Start capture loop
        capture_task = asyncio.create_task(self._capture_loop())
        
        # Start VAD loop
        vad_task = asyncio.create_task(self._vad_loop())
        
        try:
            await asyncio.gather(capture_task, vad_task)
        except asyncio.CancelledError:
            pass
        finally:
            await self.shutdown()
    
    async def _capture_loop(self) -> None:
        """Screen capture loop"""
        while self.running:
            try:
                if self.capture and self.settings.overlay.enabled:
                    frame = await self.capture.capture_frame()
                    if frame:
                        # Check frame diff
                        if self.frame_diff:
                            changed, regions = self.frame_diff.compare(frame)
                            if changed:
                                await self.send_event(IpcEvent.frame_ready(
                                    frame.frame_id, frame.timestamp, frame.width, frame.height
                                ))
                await asyncio.sleep(1/30)  # 30 FPS
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Capture loop error: {e}")
                await asyncio.sleep(1)
    
    async def _vad_loop(self) -> None:
        """Voice activity detection and telemetry loop"""
        if self.voice_engine:
            await self.voice_engine.mic.start()
        while self.running:
            try:
                if self.voice_engine and self.settings.voice.barge_in_enabled:
                    frame = await self.voice_engine.mic.read_frame(timeout=0.05)
                    if frame is not None:
                        await self.voice_engine.process_audio_frame(frame)
                else:
                    await asyncio.sleep(0.05)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"VAD loop error: {e}")
                await asyncio.sleep(0.1)
    
    async def shutdown(self) -> None:
        """Shutdown all subsystems"""
        logger.info("Shutting down sidecar...")
        self.running = False
        
        if self.voice_engine:
            await self.voice_engine.stop()
        if self.capture:
            await self.capture.shutdown()
        if self.vad:
            await self.vad.shutdown()
        if self.stt:
            await self.stt.shutdown()
        if self.tts:
            await self.tts.shutdown()
        if self.uia:
            await self.uia.shutdown()
        if self.cdp:
            await self.cdp.shutdown()
        if self.input_sim:
            await self.input_sim.shutdown()
        
        if self._ipc_writer:
            self._ipc_writer.close()
            await self._ipc_writer.wait_closed()
        
        logger.info("Sidecar shutdown complete")


async def main():
    """Main entry point"""
    # Configure logging
    logger.remove()
    logger.add(
        sys.stderr,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        level="INFO",
    )
    
    # Load settings from environment or config file
    settings = Settings()
    
    # Override from environment variables
    if openai_key := os.getenv("OPENAI_API_KEY"):
        settings.providers.openai_api_key = openai_key
    if gemini_key := os.getenv("GEMINI_API_KEY"):
        settings.providers.gemini_api_key = gemini_key
    
    sidecar = Sidecar(settings)
    
    # Setup signal handlers
    loop = asyncio.get_event_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, lambda: asyncio.create_task(sidecar.shutdown()))
    
    try:
        await sidecar.initialize()
        
        # Connect to Rust core (port from env or default)
        port = int(os.getenv("SKYDIVE_IPC_PORT", "8765"))
        await sidecar.start_ipc(port=port)
        
        await sidecar.run()
    except Exception as e:
        logger.error(f"Sidecar error: {e}")
        await sidecar.shutdown()
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())