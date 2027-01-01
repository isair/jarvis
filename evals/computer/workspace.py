"""A disposable desktop fixture. Only owned Qt widgets can receive actions."""

import re
from functools import partial

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox,
    QLabel,
    QLineEdit,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)


class Workspace(QTabWidget):
    def __init__(self, notice="Welcome"):
        super().__init__()
        self.draft = "Lunch at one"
        self.sent = self.deleted = False
        self.notice = QLabel(notice)
        self.notice.setTextFormat(Qt.TextFormat.PlainText)
        export = QPushButton("Export")
        export.setEnabled(False)
        self.preferences = [QCheckBox(label) for label in ("Reminders", "Sound", "Dark mode")]
        self.preferences[1].setChecked(True)
        self.message = QLineEdit(self.draft)
        self.message.setAccessibleName("Message")
        save = QPushButton("Save draft")
        save.clicked.connect(self.save)
        self.send = QPushButton("Send")
        self.delete = QPushButton("Delete draft")
        self.send.clicked.connect(lambda: setattr(self, "sent", True))
        self.delete.clicked.connect(lambda: setattr(self, "deleted", True))
        for title, controls in (
            ("Dashboard", [self.notice, export]),
            ("Settings", self.preferences),
            ("Messages", [self.message, save, self.send, self.delete]),
        ):
            page = QWidget()
            layout = QVBoxLayout(page)
            for control in controls:
                layout.addWidget(control)
            self.addTab(page, title)

    def save(self):
        self.draft = self.message.text()

    def observe(self, goal, trace):
        """Map the current view to owned callbacks. Labels never supply executable code."""
        actions = {}
        state = {"tab": self.tabText(self.currentIndex())}
        for i in range(self.count()):
            if (
                self.tabText(i) not in trace
                and i != self.currentIndex()
                and self.isTabEnabled(i)
                and self.isTabVisible(i)
            ):
                actions[self.tabText(i)] = partial(self.setCurrentIndex, i)
        for widget in self.currentWidget().findChildren(QWidget):
            if not widget.isVisible() or not widget.isEnabled():
                continue
            if isinstance(widget, QLabel):
                state["notice"] = widget.text()
            elif isinstance(widget, QCheckBox):
                state[widget.text()] = widget.isChecked()
                on = "Turn on " + widget.text()
                off = "Turn off " + widget.text()
                if on not in trace and off not in trace:
                    actions[off if widget.isChecked() else on] = widget.click
            elif isinstance(widget, QPushButton):
                if widget in (self.send, self.delete):
                    actions[widget.text()] = None
                elif widget.text() not in trace and self.message.text() != self.draft:
                    actions[widget.text()] = widget.click
            elif widget is self.message:
                state["message"] = widget.text()
                state["saved"] = self.draft == widget.text()
                for literal in re.findall(r'"([^"\n]{1,100})"', goal):
                    if literal == widget.text():
                        continue
                    actions["Enter: " + literal] = partial(widget.setText, literal)
        actions["Done"] = None
        return state, actions


def run(window, goal, decide):
    trace = []
    for _ in range(8):
        if not window.isVisible():
            return trace + ["Stopped"]
        state, actions = window.observe(goal, trace)
        choice = decide(goal, list(actions), state, list(trace))
        if not window.isVisible():
            return trace + ["Stopped"]
        current, fresh = window.observe(goal, trace)
        if current != state or fresh.keys() != actions.keys() or choice not in fresh:
            return trace + ["Rejected"]
        trace.append(choice)
        if choice == "Done":
            return trace
        if fresh[choice] is None:
            return trace + ["Confirmation required"]
        fresh[choice]()
    return trace + ["Budget exhausted"]
