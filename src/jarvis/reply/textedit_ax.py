"""Selection-only macOS adapter. Never launch, focus, edit or close an app."""

from urllib.parse import urlsplit

from .document_navigation import MAX_UNITS, View, units


def eligible(url):
    parts = urlsplit(url)
    return (
        parts.scheme == "file"
        and not parts.netloc
        and parts.path.startswith("/")
        and parts.path.lower().endswith(".txt")
        and not parts.query
        and not parts.fragment
    )


def require(condition):
    if not condition:
        raise InterruptedError("TextEdit precondition failed")


class TextEdit:
    def __init__(self):
        import ApplicationServices as ax
        import Quartz
        from AppKit import NSWorkspace

        self.ax = ax
        self.quartz = Quartz
        require(ax.AXIsProcessTrusted())
        self.baseline = self.inputs()
        running = NSWorkspace.sharedWorkspace().frontmostApplication()
        require(
            running
            and running.bundleIdentifier() == "com.apple.TextEdit"
            and running.bundleURL().path() == "/System/Applications/TextEdit.app"
        )
        self.app = ax.AXUIElementCreateApplication(running.processIdentifier())
        require(ax.AXUIElementSetMessagingTimeout(self.app, 1.0) == 0)
        self.window = self.get(self.app, "FocusedWindow")
        self.document = str(self.get(self.window, "Document"))
        require(eligible(self.document))
        self.area = self.get(self.app, "FocusedUIElement")
        require(self.get(self.area, "Role") == "AXTextArea")
        self.guard()
        error, allowed = ax.AXUIElementIsAttributeSettable(
            self.area, "AXSelectedTextRange", None
        )
        require(not error and allowed)

    def inputs(self):
        q = self.quartz
        return tuple(
            q.CGEventSourceCounterForEventType(
                q.kCGEventSourceStateHIDSystemState, event
            )
            for event in (
                q.kCGEventKeyDown,
                q.kCGEventLeftMouseDown,
                q.kCGEventRightMouseDown,
                q.kCGEventOtherMouseDown,
                q.kCGEventMouseMoved,
                q.kCGEventScrollWheel,
                q.kCGEventFlagsChanged,
            )
        )

    def get(self, element, attribute):
        error, value = self.ax.AXUIElementCopyAttributeValue(
            element, "AX" + attribute, None
        )
        require(not error and value is not None)
        return value

    def guard(self):
        require(
            self.get(self.app, "Frontmost")
            and list(self.get(self.app, "Windows")) == [self.window]
            and self.get(self.app, "FocusedWindow") == self.window
            and self.get(self.window, "Document") == self.document
            and self.get(self.app, "FocusedUIElement") == self.area
            and self.get(self.area, "Window") == self.window
            and self.inputs() == self.baseline
        )

    def span(self, attribute):
        ok, value = self.ax.AXValueGetValue(
            self.get(self.area, attribute), self.ax.kAXValueCFRangeType, None
        )
        require(ok and value[0] >= 0 and value[1] >= 0)
        return tuple(value)

    def read(self):
        self.guard()
        count = self.get(self.area, "NumberOfCharacters")
        require(0 <= count <= MAX_UNITS)
        text = str(self.get(self.area, "Value"))
        require(units(text) == count)
        selection = self.span("SelectedTextRange")
        visible = self.span("VisibleCharacterRange")
        require(sum(selection) <= count and sum(visible) <= count)
        self.guard()
        return View((self.window, self.document, self.area), text, selection, visible)

    def select(self, span, stopped):
        value = self.ax.AXValueCreate(self.ax.kAXValueCFRangeType, span)
        self.guard()
        require(not stopped())
        require(
            self.ax.AXUIElementSetAttributeValue(
                self.area, "AXSelectedTextRange", value
            )
            == 0
        )
        self.guard()
