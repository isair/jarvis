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


@pytest.mark.parametrize(
    "fault", ["duplicate", "disabled", "replaced", "permission", "changed", "unknown"]
)
def test_dispatch_rejects_untrusted_controls(monkeypatch, fault):
    from evals.computer import mac_dispatch as md
    from evals.computer.dispatch import DOCS

    text = DOCS["Console"].text(False)
    area = {"Role": "AXTextArea", "Value": text, "SelectedText": "", "Enabled": True}
    controls = [area]
    win = md.DispatchWindow(None, None, None, text, ())
    win.allowed_rows = DOCS["Console"].rows
    monkeypatch.setattr(win, "guard", lambda: None)
    monkeypatch.setattr(md, "nodes", lambda w: controls)
    monkeypatch.setattr(md, "get", lambda obj, key: obj.get(key))
    monkeypatch.setattr(
        md.ax, "AXUIElementIsAttributeSettable", lambda *_: (0, fault != "permission")
    )
    monkeypatch.setattr(
        md.ax,
        "AXUIElementSetAttributeValue",
        lambda *_: pytest.fail("unsafe selection"),
    )
    if fault == "duplicate":
        controls.append(area.copy())
    if fault == "disabled":
        area["Enabled"] = False
    if fault == "changed":
        area["Value"] = "different"
    if fault == "replaced":
        controls[0] = {**area, "replacement": True}
    with pytest.raises((InterruptedError, ValueError)):
        win.select(
            "arbitrary text" if fault == "unknown" else DOCS["Console"].rows[0], area
        )


def test_empty_markdown_selection_must_have_zero_length(monkeypatch, tmp_path):
    from evals.computer import mac_dispatch as md
    from evals.computer.dispatch import DOCS

    text = DOCS["MarkEdit"].text(False)
    area = {"Role": "AXTextArea", "Value": text + "\n", "SelectedTextRange": (0, 0)}
    win = md.DispatchWindow(None, None, tmp_path / "Trial.md", text, ())
    monkeypatch.setattr(win, "guard", lambda: None)
    monkeypatch.setattr(md, "nodes", lambda w: [area])
    monkeypatch.setattr(md, "get", lambda obj, key: obj.get(key))
    monkeypatch.setattr(md.ax, "AXUIElementIsAttributeSettable", lambda *_: (0, True))
    monkeypatch.setattr(md.ax, "AXValueGetValue", lambda span, *_: (True, span))
    assert win.read() == (text, "", area)
    area["SelectedTextRange"] = (3, 5)
    with pytest.raises(InterruptedError):
        win.read()


@pytest.mark.parametrize("gate", ["spctl", "codesign", "input"])
def test_dispatch_never_launches_after_trust_failure_or_input(
    monkeypatch, tmp_path, gate
):
    import subprocess

    from evals.computer import mac_dispatch as md

    def reject(args, **kwargs):
        if args[0].endswith(gate):
            raise subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(md.ax, "AXIsProcessTrusted", lambda: True)
    monkeypatch.setattr(md.subprocess, "run", reject)
    monkeypatch.setattr(md, "inputs", lambda: (2,) if gate == "input" else (1,))
    monkeypatch.setattr(
        md, "launch_document", lambda *_: pytest.fail("unexpected launch")
    )
    with (
        pytest.raises(
            InterruptedError if gate == "input" else subprocess.CalledProcessError
        ),
        md.desktop(tmp_path, {})("CotEditor", False, (1,)),
    ):
        pytest.fail("unexpected document")


def test_selection_range_uses_complete_line_in_native_units():
    from evals.computer.mac_dispatch import row_range

    prefix = "Name,Value\n🎵AB,7\n"
    assert row_range(prefix + "B,7\n", "B,7") == (len(prefix) + 1, 3)
    with pytest.raises(ValueError):
        row_range(prefix, "B,7")


def test_only_trial_editor_raises_writing_tools_button_threshold(tmp_path, monkeypatch):
    from evals.computer import mac_ax

    workspace = Mock()
    workspace.runningApplications.return_value = []
    monkeypatch.setattr(mac_ax, "NSWorkspace", Mock(sharedWorkspace=lambda: workspace))
    configs = []

    def launch(urls, bundle, config, handler):
        configs.append(config)
        handler(
            Mock(
                processIdentifier=lambda: 123,
                bundleIdentifier=lambda: identifier,
                bundleURL=lambda: bundle,
            ),
            None,
        )

    workspace.openURLs_withApplicationAtURL_configuration_completionHandler_ = launch
    for identifier in ("com.coteditor.CotEditor", "com.apple.Console"):
        mac_ax.launch_document(
            "/Applications/Trial.app", identifier, tmp_path / "Trial.txt"
        )
    editor, other = (list(c.arguments()) for c in configs)
    assert editor[:-2] == other
    assert editor[-2] == "-WTAffordanceUIControllerMinNumberOfLines"
    assert int(editor[-1]) > 1


def test_unicode_fixture_reaches_native_launcher_unchanged(monkeypatch, tmp_path):
    from evals.computer import mac_dispatch as md
    from evals.computer.fixtures import Document

    doc = Document("Übersicht", "Résumé", ("💡 Łódź / Αθήνα",))
    monkeypatch.setattr(md.ax, "AXIsProcessTrusted", lambda: True)
    monkeypatch.setattr(md.subprocess, "run", lambda *a, **kw: None)
    monkeypatch.setattr(md, "inputs", lambda: ())
    monkeypatch.setattr(md, "mkdtemp", lambda: tmp_path)

    def launch(bundle, identifier, path):
        assert path.read_bytes() == doc.text(False).encode("utf-8")
        raise InterruptedError("checked")

    monkeypatch.setattr(md, "launch_document", launch)
    with (
        pytest.raises(InterruptedError, match="checked"),
        md.desktop(tmp_path, {"Console": doc})("Console", False, ()),
    ):
        pytest.fail("unowned document")
