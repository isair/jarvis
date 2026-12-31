from desktop_app.setup_wizard import SetupWizard
from PyQt6.QtCore import QTimer
from pathlib import Path
import sys

assert sys.frozen and Path.home().name == "testhome"
visible = []
original_exec = SetupWizard.exec


def check_setup(self):
    def close_setup():
        visible.append(self.isVisible())
        self.reject()

    QTimer.singleShot(1200, close_setup)
    return original_exec(self)


SetupWizard.exec = check_setup
assert main() == 0
assert visible == [True] and not (Path.home() / ".jarvis-chromium").exists()
(Path.home() / "wizard.log").write_text("✅ Setup visible and cancelled cleanly", encoding="utf-8")
