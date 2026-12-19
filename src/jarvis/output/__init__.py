"""Local speech output capabilities."""

import sys


def chatterbox_installation_hint() -> str | None:
    """Explain how to use speech when the desktop package excludes Chatterbox."""
    if getattr(sys, "frozen", False):
        return (
            "Choose Piper for speech in this app. "
            "Chatterbox is available when running Jarvis from source."
        )
    return None
