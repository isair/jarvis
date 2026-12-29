"""Home Assistant Wyoming Vosk speech-to-text client.

Uses the Wyoming client library for reliable protocol handling.
"""

from __future__ import annotations

import asyncio
import io
import json
import time
import wave
from typing import Optional

import numpy as np

from ..debug import debug_log


class VoskSTT:
    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.host = str(getattr(cfg, "vosk_wyoming_host", "homeassistant.local"))
        self.port = int(getattr(cfg, "vosk_wyoming_port", 10400))
        self.ha_url = str(getattr(cfg, "vosk_ha_url", "http://homeassistant.local:8123")).rstrip("/")
        self.ha_entity = str(getattr(cfg, "vosk_ha_entity", "stt.vosk"))
        self.language = str(getattr(cfg, "vosk_language", "de"))
        self.model = str(getattr(cfg, "vosk_model", "vosk-model-small-de-0.15"))
        self.timeout = float(getattr(cfg, "vosk_timeout_sec", 10.0))
        self._failure_count = 0
        self._max_failures = 3
        self._disabled_until = 0.0
        self._last_error: Optional[str] = None
        self._health_cache: Optional[bool] = None
        self._health_checked_at = 0.0
        self._health_ttl = 5.0

    def transcribe(self, audio, sample_rate: int = 16000) -> Optional[str]:
        import time as _time

        if _time.monotonic() < self._disabled_until:
            self._last_error = "Vosk circuit breaker active"
            debug_log("Vosk: circuit breaker active, skipping", "voice")
            return None

        pcm = self._to_pcm16(audio)
        if not pcm:
            return None

        min_bytes = int(0.3 * sample_rate * 2)
        if len(pcm) < min_bytes:
            debug_log(f"Vosk: audio too short ({len(pcm)} bytes < {min_bytes}), skipping", "voice")
            return ""

        debug_log(f"Vosk: sending {len(pcm)} bytes ({len(pcm)/sample_rate/2:.2f}s) at {sample_rate}Hz", "voice")

        text = self._transcribe_wyoming(pcm, sample_rate)
        if text is None:
            if self._last_error is None:
                self._last_error = "Wyoming STT request failed or timed out"
            debug_log("Vosk Wyoming: no response, trying HA REST", "voice")
            text = self._transcribe_ha_rest(pcm, sample_rate)

        if text is not None:
            self._last_error = None
            self._failure_count = 0
            debug_log(f"Vosk: transcript={text!r}", "voice")
        else:
            self._last_error = self._last_error or "Wyoming and Home Assistant STT requests failed"
        return text

    def _to_pcm16(self, audio) -> bytes:
        if isinstance(audio, (bytes, bytearray)):
            return bytes(audio)
        if isinstance(audio, np.ndarray):
            if audio.dtype != np.int16:
                arr = np.clip(audio.astype(np.float32), -1.0, 1.0)
                arr = (arr * 32767.0).astype(np.int16)
            else:
                arr = audio.astype(np.int16)
            return arr.tobytes()
        try:
            arr = np.asarray(audio)
            if arr.dtype != np.int16:
                arr = (np.clip(arr.astype(np.float32), -1.0, 1.0) * 32767.0).astype(np.int16)
            return arr.tobytes()
        except Exception:
            return b""

    def _transcribe_wyoming(self, pcm: bytes, sample_rate: int) -> Optional[str]:
        import asyncio

        async def _run():
            from wyoming.client import AsyncClient
            from wyoming.asr import Transcribe, Transcript
            from wyoming.audio import AudioChunk, AudioStart, AudioStop

            client = AsyncClient.from_uri(f"tcp://{self.host}:{self.port}")
            await client.connect()
            try:
                await client.write_event(Transcribe(language=self.language, name=self.model).event())
                await client.write_event(AudioStart(rate=sample_rate, width=2, channels=1).event())
                chunk_size = 4096
                for offset in range(0, len(pcm), chunk_size):
                    await client.write_event(AudioChunk(rate=sample_rate, width=2, channels=1, audio=pcm[offset:offset + chunk_size]).event())
                await client.write_event(AudioStop().event())

                deadline = time.monotonic() + self.timeout
                while time.monotonic() < deadline:
                    try:
                        ev = await asyncio.wait_for(client.read_event(), timeout=min(5.0, deadline - time.monotonic()))
                    except asyncio.TimeoutError:
                        break
                    if ev is None:
                        break
                    if ev.type == "transcript":
                        try:
                            tr = Transcript.from_event(ev)
                            text = tr.text
                        except Exception:
                            data = getattr(ev, "data", {}) or {}
                            text = data.get("text", "")
                        return text if isinstance(text, str) else ""
                    if ev.type == "error":
                        return None
                return None
            finally:
                try:
                    await client.disconnect()
                except Exception as exc:
                    debug_log(f"Vosk Wyoming disconnect failed: {type(exc).__name__}", "voice")

        try:
            result = asyncio.run(_run())
            if result is None:
                self._failure_count += 1
                if self._failure_count >= self._max_failures:
                    self._disabled_until = time.monotonic() + 30.0
                    debug_log(f"Vosk: circuit breaker activated for 30s", "voice")
            return result
        except Exception as exc:
            self._last_error = f"Vosk Wyoming request failed: {type(exc).__name__}: {exc}"
            debug_log(f"Vosk Wyoming transcription failed: {type(exc).__name__}", "voice")
            self._failure_count += 1
            if self._failure_count >= self._max_failures:
                self._disabled_until = time.monotonic() + 30.0
            return None

    def check_connection(self, timeout: Optional[float] = None) -> bool:
        """Check the Wyoming endpoint with a Describe/Info handshake.

        The result is cached briefly so dashboard polling does not open a new
        connection on every refresh. A false result means the dashboard must
        not advertise Vosk as connected.
        """
        now = time.monotonic()
        if now < self._disabled_until:
            self._last_error = "Vosk circuit breaker active"
            return False
        if self._health_cache is not None and now - self._health_checked_at < self._health_ttl:
            return self._health_cache

        if timeout is None:
            timeout = min(2.0, max(0.5, self.timeout))
        healthy = False
        try:
            healthy = asyncio.run(self._check_connection_async(float(timeout)))
        except Exception as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"
            healthy = False
        self._health_cache = healthy
        self._health_checked_at = time.monotonic()
        if healthy:
            self._last_error = None
        elif self._last_error is None:
            self._last_error = "Vosk health check failed: no Wyoming Info response"
        return healthy

    async def _check_connection_async(self, timeout: float) -> bool:
        from wyoming.client import AsyncClient
        from wyoming.info import Describe

        client = AsyncClient.from_uri(f"tcp://{self.host}:{self.port}")
        await client.connect()
        try:
            await client.write_event(Describe().event())
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                try:
                    ev = await asyncio.wait_for(
                        client.read_event(),
                        timeout=min(2.0, max(0.1, deadline - time.monotonic())),
                    )
                except asyncio.TimeoutError:
                    break
                if ev is None:
                    break
                event_type = getattr(ev, "type", None)
                if event_type == "info":
                    return True
                if event_type == "error":
                    return False
            return False
        finally:
            try:
                await client.disconnect()
            except Exception as exc:
                debug_log(f"Vosk health disconnect failed: {type(exc).__name__}", "voice")

    def _transcribe_ha_rest(self, pcm: bytes, sample_rate: int) -> Optional[str]:
        try:
            import urllib.request
            import os

            token = None
            token_path = getattr(self.cfg, "tts_home_assistant_token_file", None)
            if token_path:
                path = os.path.expanduser(str(token_path))
                try:
                    with open(path, encoding="utf-8") as handle:
                        token = handle.read().strip()
                except Exception:
                    token = None
            if not token:
                try:
                    with open(os.path.expanduser("~/.config/jarvis/ha_token"), encoding="utf-8") as handle:
                        token = handle.read().strip()
                except Exception:
                    token = None

            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(pcm)
            wav_bytes = buf.getvalue()

            header = (
                f"format=wav; codec=pcm; sample_rate={sample_rate}; "
                f"bit_rate=16; channel=1; language={self.language}"
            )
            req = urllib.request.Request(
                f"{self.ha_url}/api/stt/{self.ha_entity}",
                data=wav_bytes,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "audio/wav",
                    "X-Speech-Content": header,
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            text = payload.get("text")
            if isinstance(text, str):
                return text
            return None
        except Exception as exc:
            debug_log(f"Vosk HA REST transcription failed: {type(exc).__name__}", "voice")
            return None
