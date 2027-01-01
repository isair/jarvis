"""Owned accessibility doubles never open a native app."""

import sys
from unittest.mock import Mock

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="macOS adapter")


@pytest.mark.parametrize("mode", ["takeover", "refused", "pending", "closed"])
def test_trial_file_lives_until_confirmed_exit(tmp_path, monkeypatch, mode):
    from evals.computer import mac_ax

    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    monkeypatch.setattr(mac_ax.ax, "AXIsProcessTrusted", lambda: True)
    monkeypatch.setattr(mac_ax.ax, "AXUIElementCreateApplication", lambda pid: object())
    monkeypatch.setattr(mac_ax, "inputs", lambda: (1,))
    monkeypatch.setattr(mac_ax.time, "sleep", lambda _: None)
    monkeypatch.setattr(mac_ax, "NSRunLoop", Mock())
    files = []
    app = Mock()
    app.terminate.return_value = mode != "refused"
    app.isTerminated.return_value = mode == "closed"
    monkeypatch.setattr(mac_ax, "launch", lambda name, doc: files.append(doc) or app)
    monkeypatch.setattr(
        mac_ax, "get", lambda _, k: [object()] if k == "Windows" else files[0].as_uri()
    )
    window = Mock()
    monkeypatch.setattr(mac_ax, "Window", lambda *_: window)

    def exercise():
        with mac_ax.session("TextEdit", False, (1,)):
            if mode == "takeover":
                window.guard.side_effect = InterruptedError

    if mode == "closed":
        exercise()
    else:
        with pytest.raises(InterruptedError):
            exercise()
    assert files[0].exists() == (mode != "closed")


def test_input_between_trials_prevents_launch(monkeypatch):
    from evals.computer import mac_ax

    monkeypatch.setattr(mac_ax.ax, "AXIsProcessTrusted", lambda: True)
    monkeypatch.setattr(mac_ax, "inputs", lambda: (2,))
    monkeypatch.setattr(mac_ax, "launch", lambda *_: pytest.fail("unexpected launch"))
    with pytest.raises(InterruptedError), mac_ax.session("TextEdit", False, (1,)):
        pytest.fail("unexpected session")
