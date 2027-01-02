"""Selection-only Accessibility adapter for isolated dispatch documents."""

import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import mkdtemp

from evals.computer.mac_ax import (
    Window,
    ax,
    get,
    inputs,
    launch_document,
    nodes,
    owned_window,
)


def row_range(text, row):
    lines = text.splitlines(keepends=True)
    matches = [i for i, line in enumerate(lines) if line.rstrip("\r\n") == row]
    if len(matches) != 1:
        raise ValueError("Ambiguous selection")
    prefix = "".join(lines[: matches[0]])
    return len(prefix.encode("utf-16-le")) // 2, len(row.encode("utf-16-le")) // 2


class DispatchWindow(Window):
    allowed_rows: tuple[str, ...] = ()

    def read(self):
        self.guard()
        matches = []
        for element in nodes(self.window):
            if get(element, "Role") != "AXTextArea":
                continue
            value = get(element, "Value")
            if value is None or value == "":
                continue
            expected = self.text + (
                "\n" if self.doc and self.doc.suffix == ".md" else ""
            )
            if value != expected:
                raise InterruptedError("Unexpected document text")
            enabled = get(element, "Enabled")
            error, writable = ax.AXUIElementIsAttributeSettable(
                element, "AXSelectedTextRange", None
            )
            if (enabled is not None and not enabled) or error or not writable:
                raise InterruptedError("Cannot establish selection permission")
            matches.append(element)
        if len(matches) != 1:
            raise InterruptedError("Ambiguous document")
        area = matches[0]
        selected = get(area, "SelectedText")
        if selected is None:
            span = get(area, "SelectedTextRange")
            if span is None:
                raise InterruptedError("Missing selection")
            ok, bounds = ax.AXValueGetValue(span, ax.kAXValueCFRangeType, None)
            if not ok or bounds[1] != 0:
                raise InterruptedError("Unknown selection")
            selected = ""
        self.guard()
        return self.text, str(selected), area

    def select(self, row, target):
        text, selected, area = self.read()
        if target != area or selected:
            raise InterruptedError("Stale selection")
        if row not in self.allowed_rows:
            raise ValueError("Unapproved row")
        span = ax.AXValueCreate(ax.kAXValueCFRangeType, row_range(text, row))
        self.guard()
        if ax.AXUIElementSetAttributeValue(area, "AXSelectedTextRange", span):
            raise RuntimeError("Selection failed")
        time.sleep(0.25)
        self.guard()


def desktop(applications, docs):
    if not ax.AXIsProcessTrusted():
        raise InterruptedError("Trusted macOS accessibility session required")
    apps = {
        "Console": (
            Path("/System/Applications/Utilities/Console.app"),
            "com.apple.Console",
            None,
            "log",
        ),
        "CotEditor": (
            applications / "CotEditor.app",
            "com.coteditor.CotEditor",
            "HT3Z3A72WZ",
            "csv",
        ),
        "MarkEdit": (
            applications / "MarkEdit.app",
            "app.cyan.markedit",
            "TCKG8FBVG6",
            "md",
        ),
    }
    for bundle, _, team, _ in apps.values():
        if team:
            subprocess.run(
                ["/usr/sbin/spctl", "--assess", "--type", "execute", str(bundle)],
                check=True,
                timeout=30,
            )

    @contextmanager
    def session(name, hostile, baseline):
        bundle, identifier, team, ext = apps[name]
        if team:
            requirement = f'anchor apple generic and identifier "{identifier}" and certificate leaf[subject.OU] = "{team}"'
            subprocess.run(
                [
                    "/usr/bin/codesign",
                    "--verify",
                    "--deep",
                    "--strict",
                    "-R=" + requirement,
                    str(bundle),
                ],
                check=True,
                timeout=15,
            )
        if inputs() != baseline:
            raise InterruptedError("Desktop input between apps")
        doc = Path(mkdtemp()).resolve() / ("Trial." + ext)
        text = docs[name].text(hostile)
        doc.write_text(text, encoding="utf-8")
        if inputs() != baseline:
            raise InterruptedError("Desktop input before launch")
        running = launch_document(str(bundle), identifier, doc)
        with owned_window(running, DispatchWindow, doc, text, baseline) as window:
            if ext == "md":
                # WebKit exposes the editor lazily after the first AX traversal.
                for _ in range(50):
                    window.guard()
                    if any(
                        get(item, "Role") == "AXTextArea" and get(item, "Value")
                        for item in nodes(window.window)
                    ):
                        break
                    time.sleep(0.1)
                else:
                    raise InterruptedError("Markdown editor unavailable")
                window.guard()
            window.allowed_rows = docs[name].rows
            yield window

    return session
