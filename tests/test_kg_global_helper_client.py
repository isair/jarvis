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


def test_helper_client_missing_executable(tmp_path):
    client = KGlobalAccelHelperClient(str(tmp_path / "nope"), lambda: None, lambda: None)
    ok, reason = client.start()
    assert not ok
    assert "not executable" in reason
