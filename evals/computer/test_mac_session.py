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


@pytest.mark.parametrize(
    "change", ["playing", "ambiguous", "different film", "missing time"]
)
def test_reel_requires_one_paused_timeline(monkeypatch, change):
    from evals.computer import mac_ax

    slider = {
        "Role": "AXSlider",
        "Description": "timeline",
        "Enabled": True,
        "Value": 0,
        "MaxValue": 60,
    }
    play = {
        "Role": "AXCheckBox",
        "Description": "play/pause",
        "Enabled": True,
        "Value": 0,
    }
    controls = [slider, play]
    monkeypatch.setattr(mac_ax, "nodes", lambda _: controls)
    monkeypatch.setattr(mac_ax, "get", lambda item, key: item.get(key))
    window = mac_ax.CueWindow(None, None, None, "", ())
    monkeypatch.setattr(window, "guard", lambda: None)
    assert window.read() == (0, slider)
    if change == "playing":
        play["Value"] = 1
    elif change == "different film":
        slider["MaxValue"] = 90
    elif change == "ambiguous":
        controls.append(slider.copy())
    else:
        slider.pop("Value")
    with pytest.raises((InterruptedError, RuntimeError)):
        window.read()


def test_cue_sheet_rejects_other_document_content(monkeypatch):
    from evals.computer import mac_ax

    source = {
        "Role": "AXTextArea",
        "Description": "script source",
        "Enabled": True,
        "Value": "other",
    }
    monkeypatch.setattr(mac_ax, "nodes", lambda _: [source])
    monkeypatch.setattr(mac_ax, "get", lambda item, key: item.get(key))
    window = mac_ax.CueWindow(None, None, None, "(* fixture *)", ())
    monkeypatch.setattr(window, "guard", lambda: None)
    with pytest.raises(InterruptedError):
        window.read()


@pytest.mark.parametrize(
    "enabled, settable, accepted",
    [
        (None, True, True),
        (False, True, False),
        (None, False, False),
        (True, False, False),
    ],
)
def test_source_requires_verified_selection_permission(
    monkeypatch, enabled, settable, accepted
):
    from evals.computer import mac_ax

    text = "(* fixture *)"
    source = {
        "Role": "AXTextArea",
        "Description": "script source",
        "Enabled": enabled,
        "Value": text,
        "SelectedText": "",
    }
    monkeypatch.setattr(mac_ax, "nodes", lambda _: [source])
    monkeypatch.setattr(mac_ax, "get", lambda item, key: item.get(key))
    monkeypatch.setattr(
        mac_ax.ax,
        "AXUIElementIsAttributeSettable",
        lambda item, key, _: (0, settable and key == "AXSelectedTextRange"),
    )
    window = mac_ax.CueWindow(None, None, None, text, ())
    monkeypatch.setattr(window, "guard", lambda: None)
    if accepted:
        assert window.read() == (None, source)
    else:
        with pytest.raises(InterruptedError):
            window.read()
