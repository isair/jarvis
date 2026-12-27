"""Modern Jarvis Dashboard with a large central AI core.

A holographic control center with the AI core as the dominant element,
compact status panels on the sides, and an activity timeline below.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QFrame, QScrollArea,
    QSizePolicy, QGridLayout, QSplitter, QPushButton,
)
from PyQt6.QtGui import QFont

from desktop_app.ai_core_widget import AICoreWidget
from desktop_app.core_previews import ensure_previews
from desktop_app.themes import COLORS, apply_theme, get_theme_stylesheet


class StatusCard(QFrame):
    """A compact status card with label + value."""

    def __init__(self, label: str, value: str = "—", parent=None):
        super().__init__(parent)
        self.setObjectName("statusCard")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(2)
        self._label = QLabel(label)
        self._label.setObjectName("cardLabel")
        self._label.setStyleSheet("font-size: 10px; font-weight: 600; letter-spacing: 1px;")
        self._value = QLabel(value)
        self._value.setObjectName("cardValue")
        self._value.setWordWrap(True)
        self._value.setStyleSheet("font-size: 12px;")
        layout.addWidget(self._label)
        layout.addWidget(self._value)

    def set_value(self, value: str) -> None:
        self._value.setText(value)


class DashboardWindow(QWidget):
    """A modern dashboard with a large central AI core."""

    def __init__(self, parent=None, theme: str = "dark_amber", accent: str | None = None,
                 core_theme: str | None = None, core_style: str | None = None,
                 energy_core: str | None = None, ui_core_theme: str | None = None, **kwargs):
        super().__init__(parent)
        self.setWindowTitle("🤖 Jarvis Dashboard")
        self.setMinimumSize(900, 700)
        self.resize(1200, 800)
        apply_theme(self, theme, accent)
        self.setStyleSheet(self.styleSheet() + "\nQWidget { background-color: #050a14; }")

        self._theme = theme
        self._accent = accent
        self._core_theme = (core_theme or core_style or energy_core or ui_core_theme
                            or kwargs.get('ui_core') or kwargs.get('style'))
        self._daemon_running = False
        self._ptt_mode = "wake_word"
        try:
            from jarvis.config import load_settings
            self._ptt_mode = str(getattr(load_settings(), "voice_control_mode", "wake_word") or "wake_word")
        except Exception:
            pass
        self._stt_status_override = False
        self._last_input = "—"
        self._last_response = "—"

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(10)

        # Title row
        title_row = QHBoxLayout()
        title = QLabel("JARVIS")
        title.setStyleSheet("font-size: 24px; font-weight: 800; letter-spacing: 4px;")
        title_row.addWidget(title)
        title_row.addStretch()
        self.status_label = QLabel("● ONLINE")
        self.status_label.setStyleSheet("font-size: 12px; font-weight: 600; color: #22c55e;")
        title_row.addWidget(self.status_label)
        self.time_label = QLabel("")
        self.time_label.setStyleSheet("font-size: 12px; color: #94a3b8;")
        title_row.addWidget(self.time_label)
        self.ptt_label = QLabel("VOICE: WAKE WORD")
        self.ptt_label.setStyleSheet("font-size: 11px; font-weight: 600; color: #fbbf24;")
        title_row.addWidget(self.ptt_label)
        cores_btn = QPushButton("⚡ Cores")
        cores_btn.setToolTip("Compare and select an energy core")
        cores_btn.clicked.connect(self._open_core_selection)
        title_row.addWidget(cores_btn)
        root.addLayout(title_row)

        # Main area: left status | core | right info
        middle = QHBoxLayout()
        middle.setSpacing(12)

        # Left column: compact status cards
        left_col = QVBoxLayout()
        left_col.setSpacing(8)
        left_cards = [("Microphone", "mic"), ("STT Engine", "stt"), ("LLM Model", "llm"), ("LM Studio", "lm")]
        self.cards = {}
        for label, key in left_cards:
            card = StatusCard(label, "—")
            self.cards[key] = card
            left_col.addWidget(card)
        left_col.addStretch()
        left_widget = QWidget()
        left_widget.setLayout(left_col)
        left_widget.setMinimumWidth(160)
        middle.addWidget(left_widget, 1)

        # Center: large AI core
        center = QVBoxLayout()
        center.setSpacing(8)
        center.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.core = AICoreWidget(theme=theme, accent=accent, core_theme=self._core_theme)
        self.core.setMinimumSize(500, 500)
        center.addWidget(self.core, 1, Qt.AlignmentFlag.AlignCenter)
        self.state_label = QLabel("IDLE")
        self.state_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.state_label.setStyleSheet("font-size: 16px; font-weight: 700; letter-spacing: 3px;")
        center.addWidget(self.state_label, 0, Qt.AlignmentFlag.AlignCenter)
        self.status_msg = QLabel("SYSTEM READY")
        self.status_msg.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_msg.setStyleSheet("font-size: 11px; color: #64748b; letter-spacing: 2px;")
        center.addWidget(self.status_msg, 0, Qt.AlignmentFlag.AlignCenter)
        center_widget = QWidget()
        center_widget.setLayout(center)
        middle.addWidget(center_widget, 3)

        # Right column: TTS, HA, last input/response
        right_col = QVBoxLayout()
        right_col.setSpacing(8)
        for label, key in [("TTS", "tts"), ("Home Assistant", "ha")]:
            card = StatusCard(label, "—")
            self.cards[key] = card
            right_col.addWidget(card)
        # Last input
        in_lbl = QLabel("Last Input")
        in_lbl.setStyleSheet("font-size: 10px; font-weight: 600; letter-spacing: 1px; color: #64748b;")
        right_col.addWidget(in_lbl)
        self.last_input_label = QLabel(self._last_input)
        self.last_input_label.setWordWrap(True)
        self.last_input_label.setStyleSheet("font-size: 11px;")
        right_col.addWidget(self.last_input_label)
        out_lbl = QLabel("Last Response")
        out_lbl.setStyleSheet("font-size: 10px; font-weight: 600; letter-spacing: 1px; color: #64748b;")
        right_col.addWidget(out_lbl)
        self.last_response_label = QLabel(self._last_response)
        self.last_response_label.setWordWrap(True)
        self.last_response_label.setStyleSheet("font-size: 11px;")
        right_col.addWidget(self.last_response_label)
        right_col.addStretch()
        right_widget = QWidget()
        right_widget.setLayout(right_col)
        right_widget.setMinimumWidth(180)
        middle.addWidget(right_widget, 1)

        root.addLayout(middle, 1)

        # System status strip: real values from config/diagnostics.
        self.system_cards = {}
        status_grid = QGridLayout()
        status_grid.setSpacing(6)
        system_items = [
            ("Microphone", "mic"), ("STT Engine", "stt"), ("LLM Model", "llm"),
            ("LM Studio", "lm"), ("TTS Engine", "tts"), ("Home Assistant", "ha"),
            ("Intent Router", "intent"), ("Embeddings", "embed"),
            ("Jarvis Daemon", "daemon"),
        ]
        for idx, (label, key) in enumerate(system_items):
            card = StatusCard(label, "—")
            self.system_cards[key] = card
            status_grid.addWidget(card, idx // 4, idx % 4)
        status_widget = QWidget()
        status_widget.setLayout(status_grid)
        root.addWidget(status_widget)

        # Bottom: activity timeline
        activity = QFrame()
        activity.setObjectName("activityFrame")
        act_layout = QVBoxLayout(activity)
        act_layout.setContentsMargins(12, 8, 12, 8)
        act_layout.setSpacing(4)
        act_title = QLabel("ACTIVITY TIMELINE")
        act_title.setStyleSheet("font-size: 10px; font-weight: 600; letter-spacing: 1px; color: #64748b;")
        act_layout.addWidget(act_title)
        self.activity_list = QLabel("—")
        self.activity_list.setWordWrap(True)
        self.activity_list.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.activity_list.setStyleSheet("font-size: 11px;")
        act_layout.addWidget(self.activity_list)
        root.addWidget(activity)

        # Poll jarvis state
        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._poll_state)
        self._timer.start()

        # Time update
        self._time_timer = QTimer(self)
        self._time_timer.setInterval(1000)
        self._time_timer.timeout.connect(self._update_time)
        self._time_timer.start()
        self._update_time()
        self._status_timer = QTimer(self)
        self._status_timer.setInterval(2000)
        self._status_timer.timeout.connect(self._refresh_system_status)
        self._status_timer.start()
        self._refresh_system_status()

    def _open_core_selection(self) -> None:
        try:
            from desktop_app.core_selection_dialog import CoreSelectionDialog
            dlg = CoreSelectionDialog(
                current=self._core_theme or "classic_amber",
                parent=self,
                theme=self._theme,
                accent=self._accent,
            )
            dlg.core_selected.connect(self._on_core_selected)
            dlg.exec()
        except Exception as exc:
            from jarvis.debug import debug_log
            debug_log(f"core selection failed: {exc}", "gui")

    def _on_core_selected(self, core_name: str) -> None:
        self.apply_core_theme(core_name)
        try:
            from jarvis.config import get_config_path, _save_json
            import json
            path = get_config_path()
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    cfg = json.load(fh)
            except Exception:
                cfg = {}
            cfg["ui_core_theme"] = core_name
            for alias in ("core_theme", "ai_core_theme", "core_style", "energy_core",
                          "reactor_theme", "ai_core_style", "ui_core", "ui_core_style",
                          "ui_energy_core", "core", "style"):
                cfg[alias] = core_name
            _save_json(path, cfg)
            try:
                from desktop_app.themes import ThemeManager
                ThemeManager.instance().set_core_theme(core_name)
            except Exception:
                pass
            self.append_activity(f"Energy core selected: {core_name}")
        except Exception as exc:
            from jarvis.debug import debug_log
            debug_log(f"core selection save failed: {exc}", "gui")

    def set_stt_status(self, vosk_connected: bool, whisper_loaded: bool,
                      active_engine: str, ptt_state: str = "IDLE",
                      vosk_error: Optional[str] = None) -> None:
        self._stt_status_override = True
        vosk_text = "Connected" if vosk_connected else "Disconnected"
        if not vosk_connected and vosk_error:
            detail = str(vosk_error).strip()
            if len(detail) > 80:
                detail = detail[:77] + "..."
            vosk_text = f"Disconnected ({detail})"
        whisper_text = "Loaded" if whisper_loaded else "not loaded"
        if str(active_engine).lower() == "whisper":
            engine_text = "Whisper (explicit)"
        else:
            engine_text = "Vosk (Home Assistant)"
        self.set_status(
            "stt",
            f"{engine_text} | Vosk: {vosk_text} | Whisper: {whisper_text}",
        )
        self.ptt_label.setText(f"PTT: {ptt_state}")

    def set_ptt_state(self, state: str) -> None:
        ptt_mode = getattr(self, "_ptt_mode", "wake_word") == "push_to_talk"
        if state == "IDLE":
            text = "PTT: READY" if ptt_mode else "VOICE: WAKE WORD"
        elif state in ("KEY_HOLD_PENDING", "ACTIVATION_SOUND"):
            text = "PTT: READY"
        elif state == "DEACTIVATION_SOUND":
            text = "PTT: FINALIZING"
        elif state == "RECORDING":
            text = "PTT: LISTENING"
        elif state == "TRANSCRIBING":
            text = "PTT: TRANSCRIBING"
        elif state == "PROCESSING":
            text = "PTT: THINKING"
        elif state == "SPEAKING":
            text = "PTT: SPEAKING"
        elif state == "ERROR":
            text = "PTT: ERROR"
        else:
            text = f"PTT: {state}"
        self.ptt_label.setText(text)
        if state in ("RECORDING", "TRANSCRIBING", "PROCESSING", "SPEAKING"):
            self.ptt_label.setStyleSheet("font-size: 11px; font-weight: 700; color: #22d3ee;")
        elif state == "ERROR":
            self.ptt_label.setStyleSheet("font-size: 11px; font-weight: 700; color: #ef4444;")
        else:
            self.ptt_label.setStyleSheet("font-size: 11px; font-weight: 600; color: #fbbf24;")

    def _poll_state(self) -> None:
        try:
            from jarvis.activity import get_jarvis_state, JarvisState
            st = get_jarvis_state().state
            self.state_label.setText(str(st.value).upper())
            self.core._state = st
            self.core.update()
            # Update status message
            msgs = {
                "asleep": "SYSTEM OFFLINE",
                "idle": "SYSTEM READY",
                "listening": "LISTENING...",
                "thinking": "ANALYZING...",
                "speaking": "SPEAKING...",
                "dictating": "DICTATING...",
                "dictation_processing": "PROCESSING...",
            }
            self.status_msg.setText(msgs.get(st.value, "SYSTEM READY"))
            # Update status label color. A running daemon in PTT mode is
            # online even though no wake-word activity is happening.
            daemon_online = bool(getattr(self, "_daemon_running", False))
            ptt_mode = getattr(self, "_ptt_mode", "wake_word") == "push_to_talk"
            if st.value in ("listening", "thinking", "speaking"):
                self.status_label.setText("● ACTIVE")
                self.status_label.setStyleSheet("font-size: 12px; font-weight: 600; color: #22d3ee;")
            elif st.value == "asleep" and daemon_online:
                self.state_label.setText("IDLE")
                self.status_label.setText("● ONLINE" if not ptt_mode else "● PTT READY")
                self.status_label.setStyleSheet("font-size: 12px; font-weight: 600; color: #22c55e;")
                self.status_msg.setText("PTT READY" if ptt_mode else "SYSTEM READY")
            elif st.value == "asleep":
                self.status_label.setText("● OFFLINE")
                self.status_label.setStyleSheet("font-size: 12px; font-weight: 600; color: #6b7280;")
            else:
                self.status_label.setText("● ONLINE")
                self.status_label.setStyleSheet("font-size: 12px; font-weight: 600; color: #22c55e;")
        except Exception:
            pass

    def _update_time(self) -> None:
        self.time_label.setText(datetime.now().strftime("%H:%M:%S  %d.%m.%Y"))

    def _refresh_system_status(self) -> None:
        try:
            import threading
            import time

            from jarvis.config import load_settings
            cfg = load_settings()
            if not getattr(self, "_stt_status_override", False):
                self.set_status("stt", str(getattr(cfg, "stt_engine", "auto")))
            model = str(getattr(cfg, "llm_chat_model", "") or "—")
            self.set_status("llm", f"LM Studio | {model}")
            self.set_status("intent", "Local deterministic")
            self.set_status(
                "embed",
                "Enabled" if getattr(cfg, "embeddings_enabled", False) else "Disabled",
            )
            if getattr(cfg, "tts_engine", "") == "home_assistant":
                self.set_status("tts", "Home Assistant Pico")
            else:
                self.set_status("tts", str(getattr(cfg, "tts_engine", "—")).replace("_", " ").title())
            self.set_status("daemon", "Running" if hasattr(self, "_daemon_running") else "Starting")

            # Probe LM Studio and Home Assistant asynchronously so the UI
            # never blocks on a dead server. The results are applied on the
            # Qt main thread via a zero-delay timer.
            if not hasattr(self, "_last_live_check") or time.monotonic() - self._last_live_check > 5.0:
                self._last_live_check = time.monotonic()
                threading.Thread(target=self._live_status_worker, daemon=True).start()
            try:
                import sounddevice as sd
                inputs = [d for d in sd.query_devices() if d.get("max_input_channels", 0) > 0]
                self.set_status("mic", f"Ready ({len(inputs)} device(s))")
            except Exception:
                self.set_status("mic", "Unavailable")
            self.set_status("daemon", "Running" if hasattr(self, "_daemon_running") else "Starting")
        except Exception:
            pass

    def _live_status_worker(self) -> None:
        try:
            import requests

            from jarvis.config import load_settings
            cfg = load_settings()
            lm_ok = False
            ha_ok = False
            try:
                base = str(getattr(cfg, "llm_base_url", "") or "").rstrip("/")
                if base:
                    resp = requests.get(f"{base}/models", timeout=1.5)
                    lm_ok = resp.status_code == 200
            except Exception:
                lm_ok = False
            try:
                base = str(getattr(cfg, "home_assistant_url", "") or "").rstrip("/")
                token_file = str(getattr(cfg, "home_assistant_token_file", "") or "")
                if base and token_file and Path(token_file).expanduser().is_file():
                    token = Path(token_file).expanduser().read_text().strip()
                    resp = requests.get(
                        f"{base}/api/",
                        headers={"Authorization": f"Bearer {token}"},
                        timeout=1.5,
                    )
                    ha_ok = resp.status_code == 200
            except Exception:
                ha_ok = False
            QTimer.singleShot(0, lambda: self._apply_live_status(lm_ok, ha_ok))
        except Exception:
            pass

    def _apply_live_status(self, lm_ok: bool, ha_ok: bool) -> None:
        self.set_status("lm", "Connected" if lm_ok else "Disconnected")
        self.set_status("ha", "Connected" if ha_ok else "Disconnected")

    def set_status(self, key: str, value: str) -> None:
        card = self.cards.get(key)
        if card is not None:
            card.set_value(value)
        system_card = getattr(self, "system_cards", {}).get(key)
        if system_card is not None:
            system_card.set_value(value)

    def set_last_input(self, text: str) -> None:
        self._last_input = text or "—"
        self.last_input_label.setText(self._last_input)

    def set_last_response(self, text: str) -> None:
        self._last_response = text or "—"
        self.last_response_label.setText(self._last_response)

    def append_activity(self, text: str) -> None:
        prev = self.activity_list.text()
        if prev == "—":
            prev = ""
        stamp = datetime.now().strftime("%H:%M:%S")
        new = f"[{stamp}] {text}"
        self.activity_list.setText((prev + "\n" + new).strip() if prev else new)

    def apply_theme_name(self, theme: str, accent: str | None = None, core_theme: str | None = None) -> None:
        apply_theme(self, theme, accent)
        self._theme = theme
        self._accent = accent
        if core_theme is not None:
            self._core_theme = (core_theme or core_style or energy_core or ui_core_theme
                            or kwargs.get('ui_core') or kwargs.get('style'))
        self.core.apply_theme(theme, accent, core_theme=self._core_theme)

    def apply_core_theme(self, core_theme: str) -> None:
        self._core_theme = (core_theme or core_style or energy_core or ui_core_theme
                            or kwargs.get('ui_core') or kwargs.get('style'))
        self.core.apply_core_theme(core_theme)
