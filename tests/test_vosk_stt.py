"""Vosk STT client tests (network mocked, no physical audio)."""

import io
import json
import socket
import time
import wave
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from jarvis.listening.vosk_stt import VoskSTT

pytestmark = pytest.mark.unit


def _cfg(**overrides):
    base = {
        "vosk_wyoming_host": "127.0.0.1",
        "vosk_wyoming_port": 10400,
        "vosk_ha_url": "http://127.0.0.1:8123",
        "vosk_ha_entity": "stt.vosk",
        "vosk_language": "de",
        "vosk_timeout_sec": 2.0,
        "tts_home_assistant_token_file": "/tmp/does-not-exist",
    }
    base.update(overrides)
    return type("Cfg", (), base)()


def test_to_pcm16_converts_float_audio():
    cfg = _cfg()
    client = VoskSTT(cfg)
    audio = np.array([0.0, 0.5, -0.5, 1.0], dtype=np.float32)
    pcm = client._to_pcm16(audio)
    assert len(pcm) == 8
    import struct

    values = struct.unpack("<hhhh", pcm)
    assert values[0] == 0
    assert values[1] > 16000
    assert values[2] < -16000


def test_empty_audio_returns_none():
    cfg = _cfg()
    client = VoskSTT(cfg)
    assert client.transcribe(np.array([], dtype=np.float32)) is None


def test_wyoming_connect_failure_falls_back_to_ha_rest(monkeypatch):
    # Force Wyoming to fail.
    def fail_connect(self, *a, **k):
        raise OSError("refused")

    monkeypatch.setattr(socket.socket, "connect", fail_connect)

    # Mock HA REST response.
    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"text": "hallo welt", "result": "success"}).encode()

    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=None: FakeResponse())

    # Provide a token file.
    token_path = "/tmp/jarvis-test-ha-token"
    with open(token_path, "w") as handle:
        handle.write("secret-token")
    cfg = _cfg(tts_home_assistant_token_file=token_path)
    client = VoskSTT(cfg)
    # Force HA token lookup path by setting env home.
    result = client.transcribe(np.ones(8000, dtype=np.float32) * 0.1)
    assert result == "hallo welt"


def test_ha_rest_header_uses_german():
    import urllib.request

    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"text": "ok", "result": "success"}).encode()

    def fake_urlopen(req, timeout=None):
        captured["headers"] = dict(req.headers)
        captured["url"] = req.full_url
        return FakeResponse()

    token_path = "/tmp/jarvis-test-ha-token"
    with open(token_path, "w") as handle:
        handle.write("secret-token")
    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        cfg = _cfg(
            tts_home_assistant_token_file=token_path,
            vosk_wyoming_host="255.255.255.255",  # force Wyoming to fail quickly
            vosk_wyoming_port=1,
            vosk_timeout_sec=0.2,
        )
        client = VoskSTT(cfg)
        # Make Wyoming fail immediately.
        with patch.object(client, "_transcribe_wyoming", return_value=None):
            result = client.transcribe(np.ones(8000, dtype=np.float32) * 0.1)
    assert result == "ok"
    # urllib normalizes header keys to Title-Case.
    header_value = captured["headers"].get("X-speech-content") or captured["headers"].get(
        "X-Speech-Content"
    )
    assert header_value is not None
    assert "language=de" in header_value
    assert "sample_rate=16000" in header_value


def test_check_connection_uses_describe_info_and_disconnects(monkeypatch):
    import wyoming.client as wyoming_client

    class Client:
        last = None

        def __init__(self):
            self.events = []
            self.reads = []
            self.disconnected = False
            Client.last = self

        @classmethod
        def from_uri(cls, uri):
            return cls()

        async def connect(self):
            self.connected = True

        async def write_event(self, ev):
            self.events.append(ev)
            if getattr(ev, "type", None) == "describe":
                self.reads.append(SimpleNamespace(type="info"))

        async def read_event(self):
            return self.reads.pop(0) if self.reads else None

        async def disconnect(self):
            self.disconnected = True

    monkeypatch.setattr(wyoming_client, "AsyncClient", Client)
    client = VoskSTT(_cfg())
    assert client.check_connection() is True
    assert Client.last.disconnected is True
    assert Client.last.events[0].type == "describe"
    assert client._last_error is None


def test_check_connection_false_on_wyoming_error(monkeypatch):
    import wyoming.client as wyoming_client

    class Client:
        last = None

        def __init__(self):
            self.events = []
            self.reads = []
            self.disconnected = False
            Client.last = self

        @classmethod
        def from_uri(cls, uri):
            return cls()

        async def connect(self):
            pass

        async def write_event(self, ev):
            self.events.append(ev)
            if getattr(ev, "type", None) == "describe":
                self.reads.append(SimpleNamespace(type="error"))

        async def read_event(self):
            return self.reads.pop(0) if self.reads else None

        async def disconnect(self):
            self.disconnected = True

    monkeypatch.setattr(wyoming_client, "AsyncClient", Client)
    client = VoskSTT(_cfg())
    assert client.check_connection() is False
    assert Client.last.disconnected is True
    assert client._last_error is not None


def test_check_connection_respects_circuit_breaker(monkeypatch):
    import wyoming.client as wyoming_client

    constructed = []

    class Client:
        def __init__(self):
            constructed.append(self)

        @classmethod
        def from_uri(cls, uri):
            return cls()

        async def connect(self):
            pass

        async def disconnect(self):
            pass

    monkeypatch.setattr(wyoming_client, "AsyncClient", Client)
    client = VoskSTT(_cfg())
    client._disabled_until = time.monotonic() + 100
    assert client.check_connection() is False
    assert constructed == []
    assert "circuit breaker" in client._last_error


def test_wyoming_sends_audio_stop_and_disconnects(monkeypatch):
    import wyoming.client as wyoming_client

    class Client:
        last = None

        def __init__(self):
            self.events = []
            self.reads = []
            self.disconnected = False
            Client.last = self

        @classmethod
        def from_uri(cls, uri):
            return cls()

        async def connect(self):
            pass

        async def write_event(self, ev):
            self.events.append(ev)
            if getattr(ev, "type", None) == "audio-stop":
                self.reads.append(SimpleNamespace(
                    type="transcript", data={"text": "hallo welt"}
                ))

        async def read_event(self):
            return self.reads.pop(0) if self.reads else None

        async def disconnect(self):
            self.disconnected = True

    monkeypatch.setattr(wyoming_client, "AsyncClient", Client)
    client = VoskSTT(_cfg())
    audio = np.ones(8000, dtype=np.float32) * 0.1
    assert client.transcribe(audio) == "hallo welt"
    types = [getattr(event, "type", None) for event in Client.last.events]
    assert types[0] == "transcribe"
    assert "audio-start" in types
    assert types[-1] == "audio-stop"
    assert Client.last.disconnected is True


def test_wyoming_disconnects_on_error(monkeypatch):
    import wyoming.client as wyoming_client

    class Client:
        last = None

        def __init__(self):
            self.events = []
            self.reads = []
            self.disconnected = False
            Client.last = self

        @classmethod
        def from_uri(cls, uri):
            return cls()

        async def connect(self):
            pass

        async def write_event(self, ev):
            self.events.append(ev)
            if getattr(ev, "type", None) == "audio-stop":
                self.reads.append(SimpleNamespace(type="error"))

        async def read_event(self):
            return self.reads.pop(0) if self.reads else None

        async def disconnect(self):
            self.disconnected = True

    monkeypatch.setattr(wyoming_client, "AsyncClient", Client)
    client = VoskSTT(_cfg())
    client._transcribe_ha_rest = lambda *args, **kwargs: None
    assert client.transcribe(np.ones(8000, dtype=np.float32) * 0.1) is None
    assert Client.last.disconnected is True
    assert client._last_error is not None


def test_check_connection_false_when_unreachable(monkeypatch):
    import wyoming.client as wyoming_client

    class Client:
        async def connect(self):
            raise OSError("refused")

        async def disconnect(self):
            pass

    monkeypatch.setattr(wyoming_client, "AsyncClient", Client)
    client = VoskSTT(_cfg(vosk_wyoming_port=1, vosk_timeout_sec=0.5))
    assert client.check_connection() is False
    assert client._last_error is not None
