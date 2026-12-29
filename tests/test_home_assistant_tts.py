"""Home Assistant TTS integration tests with local fakes (no physical audio)."""

import json
import os
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from jarvis.output.tts import HomeAssistantTTS

pytestmark = pytest.mark.unit

TOKEN = "test-token-do-not-log"
AUDIO = b"ID3-fake-mp3-payload-for-tests"


class _Handler(BaseHTTPRequestHandler):
    fail_tts = False
    requests = 0

    def do_POST(self):  # noqa: N802
        if self.path != "/api/tts_get_url":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", 0))
        self.rfile.read(length)
        _Handler.requests += 1
        if self.headers.get("Authorization") != f"Bearer {TOKEN}":
            self.send_error(401)
            return
        if _Handler.fail_tts:
            self.send_error(500)
            return
        body = json.dumps({"path": "/clip.mp3"}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        if self.path != "/clip.mp3":
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "audio/mpeg")
        self.send_header("Content-Length", str(len(AUDIO)))
        self.end_headers()
        self.wfile.write(AUDIO)

    def log_message(self, fmt, *args):  # keep test output clean
        pass


@pytest.fixture
def ha_server():
    _Handler.fail_tts = False
    _Handler.requests = 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.fixture
def fake_player(tmp_path, monkeypatch):
    log = tmp_path / "player.log"
    monkeypatch.setenv("FAKE_PLAYER_LOG", str(log))
    monkeypatch.setenv("FAKE_PLAYER_SLEEP", "0")
    script = tmp_path / "fake-mpg123"
    script.write_text(
        "#!/bin/sh\n"
        "for last; do :; done\n"
        'echo "$last" >> "$FAKE_PLAYER_LOG"\n'
        "sleep ${FAKE_PLAYER_SLEEP:-0}\n"
        "exit 0\n"
    )
    script.chmod(0o755)
    return script, log


def _tts(base_url, token_file, player):
    tts = HomeAssistantTTS(
        enabled=True,
        base_url=base_url,
        entity_id="tts.test",
        token_file=str(token_file),
    )
    tts.player = str(player)
    return tts


def _wait_finished(request, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not request._finished and time.monotonic() < deadline:
        time.sleep(0.01)
    assert request._finished, "TTS request did not finish"


def _leftover_temp_files():
    return list(Path(tempfile.gettempdir()).glob("jarvis-ha-tts-*"))


def test_home_assistant_tts_success_plays_and_cleans_temp(
    ha_server, fake_player, tmp_path, capsys
):
    token_file = tmp_path / "ha_token"
    token_file.write_text(TOKEN)
    player, log = fake_player
    tts = _tts(ha_server, token_file, player)

    outcomes = []
    done = threading.Event()
    request = tts.speak(
        "Hallo",
        terminal_callback=lambda outcome: (outcomes.append(outcome), done.set()),
    )
    assert done.wait(5.0), "TTS request did not finish"
    _wait_finished(request)

    assert outcomes == ["completed"]
    played = [line for line in log.read_text().splitlines() if line.strip()]
    assert played, "fake mpg123 did not receive the audio file"
    played_path = Path(played[-1])
    assert played_path.exists() is False  # cleaned up after playback
    assert not _leftover_temp_files()
    captured = capsys.readouterr()
    assert TOKEN not in (captured.out + captured.err)
    assert _Handler.requests == 1


def test_home_assistant_tts_http_error_fails_without_temp_leak(
    ha_server, fake_player, tmp_path, capsys
):
    _Handler.fail_tts = True
    token_file = tmp_path / "ha_token"
    token_file.write_text(TOKEN)
    player, log = fake_player
    tts = _tts(ha_server, token_file, player)

    outcomes = []
    done = threading.Event()
    request = tts.speak(
        "Hallo",
        terminal_callback=lambda outcome: (outcomes.append(outcome), done.set()),
    )
    assert done.wait(5.0)
    _wait_finished(request)

    assert outcomes == ["failed"]
    assert not log.exists() or not log.read_text().strip()
    assert not _leftover_temp_files()
    captured = capsys.readouterr()
    assert TOKEN not in (captured.out + captured.err)


def test_home_assistant_tts_missing_token_fails_without_network(
    ha_server, fake_player, tmp_path
):
    token_file = tmp_path / "missing-token"
    player, log = fake_player
    tts = _tts(ha_server, token_file, player)

    outcomes = []
    done = threading.Event()
    request = tts.speak(
        "Hallo",
        terminal_callback=lambda outcome: (outcomes.append(outcome), done.set()),
    )
    assert done.wait(5.0)
    _wait_finished(request)

    assert outcomes in (["failed"], ["rejected"])
    assert not log.exists() or not log.read_text().strip()
    assert _Handler.requests == 0


def test_home_assistant_tts_interrupt_stops_player_and_cleans_temp(
    ha_server, fake_player, tmp_path
):
    token_file = tmp_path / "ha_token"
    token_file.write_text(TOKEN)
    player, log = fake_player
    # Make the fake player block long enough to interrupt it.
    os.environ["FAKE_PLAYER_SLEEP"] = "5"
    try:
        tts = _tts(ha_server, token_file, player)
        outcomes = []
        done = threading.Event()
        request = tts.speak(
            "Hallo",
            terminal_callback=lambda outcome: (outcomes.append(outcome), done.set()),
        )
        deadline = time.monotonic() + 3.0
        while (not log.exists() or not log.read_text().strip()) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert log.exists() and log.read_text().strip(), "fake player never started"
        played_path = Path(log.read_text().splitlines()[-1])
        tts.interrupt()
        assert done.wait(5.0), "interrupted TTS request did not finish"
        _wait_finished(request)
        assert outcomes == ["interrupted"]
        assert played_path.exists() is False
        assert not _leftover_temp_files()
    finally:
        os.environ["FAKE_PLAYER_SLEEP"] = "0"