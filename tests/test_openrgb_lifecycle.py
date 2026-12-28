"""Tests for the OpenRGB SDK server lifecycle.

These tests use a local TCP listener as the OpenRGB SDK endpoint and a fake
server command. They do not require the Flatpak or OpenRGB hardware.
"""
from __future__ import annotations

import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from jarvis.rgb.openrgb_lifecycle import OpenRGBServerManager


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _port_open(port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout):
            return True
    except OSError:
        return False


def _wait_port(port: int, timeout: float = 4.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _port_open(port):
            return True
        time.sleep(0.05)
    return False


def _wait_port_closed(port: int, timeout: float = 4.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _port_open(port):
            return True
        time.sleep(0.05)
    return False


def _write_server_script(tmp_path: Path, port: int, delay: float = 0.0) -> Path:
    script = tmp_path / f"fake_openrgb_{port}_{delay}.py"
    script.write_text(
        "import socket\n"
        "import time\n"
        f"delay = {delay!r}\n"
        f"port = {port}\n"
        "if delay:\n"
        "    time.sleep(delay)\n"
        "sock = socket.socket()\n"
        "sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
        f"sock.bind(('127.0.0.1', port))\n"
        "sock.listen(5)\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    return script


def _listener(port: int) -> socket.socket:
    sock = socket.socket()
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", port))
    sock.listen(5)
    return sock


def test_external_server_is_not_started_and_not_stopped(tmp_path):
    port = _free_port()
    listener = _listener(port)
    marker = tmp_path / "start_marker"
    log_path = tmp_path / "openrgb.log"
    # If the manager wrongly started a server, this command would create the
    # marker and then sleep without opening the port.
    command = [
        sys.executable, "-c",
        f"from pathlib import Path; Path({str(marker)!r}).write_text('started'); "
        "import time; time.sleep(30)",
    ]
    manager = OpenRGBServerManager(
        port=port,
        command=command,
        timeout=2.0,
        log_path=log_path,
    )
    try:
        status = manager.ensure_running()
        assert status.ready
        assert status.mode == "external"
        assert manager.start_count == 0
        assert not marker.exists()
        assert manager.stop() is False
        # The external listener must still be accepting connections.
        assert _wait_port(port)
    finally:
        listener.close()


def test_managed_server_starts_and_second_initialization_reuses_it(tmp_path):
    port = _free_port()
    script = _write_server_script(tmp_path, port)
    log_path = tmp_path / "openrgb.log"
    manager = OpenRGBServerManager(
        port=port,
        command=[sys.executable, str(script)],
        timeout=5.0,
        log_path=log_path,
    )
    try:
        status = manager.ensure_running()
        assert status.ready
        assert status.mode == "managed"
        assert status.pid is not None
        assert _wait_port(port)
        assert manager.start_count == 1

        # A second initialization must not launch another process.
        status2 = manager.ensure_running()
        assert status2.ready
        assert status2.mode == "managed"
        assert manager.start_count == 1
        assert manager._process.pid == status.pid
    finally:
        if manager.owns_server:
            manager.stop()
    assert _wait_port_closed(port)


def test_managed_server_is_stopped_on_stop(tmp_path):
    port = _free_port()
    script = _write_server_script(tmp_path, port)
    manager = OpenRGBServerManager(
        port=port,
        command=[sys.executable, str(script)],
        timeout=5.0,
        log_path=tmp_path / "openrgb.log",
    )
    try:
        assert manager.ensure_running().ready
        assert manager.stop() is True
        assert _wait_port_closed(port)
        assert not manager.owns_server
    finally:
        if manager.owns_server:
            manager.stop()


def test_start_failure_is_reported_without_raising(tmp_path):
    manager = OpenRGBServerManager(
        port=_free_port(),
        command=["/nonexistent/openrgb-server"],
        timeout=1.0,
        log_path=tmp_path / "openrgb.log",
    )
    status = manager.ensure_running()
    assert not status.ready
    assert status.mode == "failed"
    assert "could not start" in status.message
    assert manager.start_count == 1
    assert manager.stop() is False


def test_timeout_stops_the_managed_server(tmp_path):
    port = _free_port()
    script = tmp_path / "sleep_only.py"
    script.write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    manager = OpenRGBServerManager(
        port=port,
        command=[sys.executable, str(script)],
        timeout=0.5,
        stop_timeout=1.0,
        log_path=tmp_path / "openrgb.log",
    )
    status = manager.ensure_running()
    assert not status.ready
    assert status.mode == "timeout"
    assert manager.start_count == 1
    assert not manager.owns_server
    assert _wait_port_closed(port)


def test_late_server_readiness_is_respected(tmp_path):
    port = _free_port()
    script = _write_server_script(tmp_path, port, delay=0.4)
    manager = OpenRGBServerManager(
        port=port,
        command=[sys.executable, str(script)],
        timeout=5.0,
        log_path=tmp_path / "openrgb.log",
    )
    try:
        status = manager.ensure_running()
        assert status.ready
        assert status.mode == "managed"
        assert _wait_port(port)
    finally:
        if manager.owns_server:
            manager.stop()


def test_second_manager_does_not_stop_first_managed_server(tmp_path):
    port = _free_port()
    script = _write_server_script(tmp_path, port)
    first = OpenRGBServerManager(
        port=port,
        command=[sys.executable, str(script)],
        timeout=5.0,
        log_path=tmp_path / "first.log",
    )
    second = OpenRGBServerManager(
        port=port,
        command=[sys.executable, "-c", "import time; time.sleep(60)"],
        timeout=2.0,
        log_path=tmp_path / "second.log",
    )
    try:
        assert first.ensure_running().ready
        external = second.ensure_running()
        assert external.ready
        assert external.mode == "external"
        assert second.start_count == 0
        # Stopping the second instance must not stop the first instance's
        # server, even though that server is running on the shared port.
        assert second.stop() is False
        assert _wait_port(port)
        assert first.stop() is True
        assert _wait_port_closed(port)
    finally:
        if first.owns_server:
            first.stop()
        if second.owns_server:
            second.stop()


def test_status_payload_reports_ownership(tmp_path):
    port = _free_port()
    script = _write_server_script(tmp_path, port)
    manager = OpenRGBServerManager(
        port=port,
        command=[sys.executable, str(script)],
        timeout=5.0,
        log_path=tmp_path / "openrgb.log",
    )
    try:
        assert manager.ensure_running().ready
        payload = manager.status_payload()
        assert payload["managed_by_jarvis"] is True
        assert payload["pid"] is not None
        assert payload["start_count"] == 1
    finally:
        if manager.owns_server:
            manager.stop()