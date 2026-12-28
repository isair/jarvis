import os
import stat
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from desktop_app.kglobalaccel_helper_client import KGlobalAccelHelperClient


def _write_script(path, body):
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def test_helper_client_forwards_events(tmp_path):
    script = tmp_path / "fake_helper"
    _write_script(script, """#!/bin/sh
printf '{"event":"ready","shortcut":"F9","component":"test","action":"ptt"}\\n'
sleep 0.1
printf '{"event":"press"}\\n'
sleep 0.1
printf '{"event":"release"}\\n'
sleep 0.2
""")
    events = []
    done_press = threading.Event()
    done_release = threading.Event()
    client = KGlobalAccelHelperClient(
        str(script),
        on_press=lambda: (events.append("press"), done_press.set()),
        on_release=lambda: (events.append("release"), done_release.set()),
    )
    ok, reason = client.start()
    assert ok, reason
    assert done_press.wait(5)
    assert done_release.wait(5)
    client.stop()
    assert "press" in events and "release" in events
    assert client.details.get("shortcut") == "F9"


def test_helper_client_missing_executable(tmp_path):
    client = KGlobalAccelHelperClient(str(tmp_path / "nope"), lambda: None, lambda: None)
    ok, reason = client.start()
    assert not ok
    assert "not executable" in reason


def test_helper_client_requires_ready(tmp_path):
    script = tmp_path / "slow_helper"
    _write_script(script, "#!/bin/sh\nsleep 5\n")
    client = KGlobalAccelHelperClient(
        str(script), lambda: None, lambda: None, ready_timeout=0.5
    )
    ok, reason = client.start()
    assert not ok
    assert "did not become ready" in reason
    client.stop()


def test_helper_client_reports_disconnect(tmp_path):
    script = tmp_path / "exit_helper"
    _write_script(script, """#!/bin/sh
printf '{"event":"ready","shortcut":"F9","component":"test","action":"ptt"}\\n'
sleep 0.1
exit 0
""")
    disconnected = []
    client = KGlobalAccelHelperClient(
        str(script),
        lambda: None,
        lambda: None,
        on_disconnect=lambda message: disconnected.append(message),
        ready_timeout=2,
    )
    ok, reason = client.start()
    assert ok, reason
    deadline = time.time() + 3
    while time.time() < deadline and not disconnected:
        time.sleep(0.05)
    client.stop()
    assert disconnected