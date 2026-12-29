"""Jarvis HUD dashboard.

The AI core is the dominant, fully visible element in the centre. Around it
there are exactly four compact status cards, a compact CPU/RAM/GPU/disk/network
strip and a compact performance strip. Activity logs, last-input/last-response
echoes and unrelated cards are intentionally absent; diagnostics stay in logs
and the performance detail view.
"""

from __future__ import annotations

import json
import queue
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from PyQt6.QtGui import QFont
from PyQt6.QtCore import QPropertyAnimation, Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QApplication, QDialog, QFrame, QGridLayout, QHBoxLayout, QHeaderView,
    QLabel, QPushButton, QSizePolicy, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget, QGraphicsOpacityEffect,
)

from desktop_app.ai_core_widget import AICoreWidget
from desktop_app.themes import apply_theme
from jarvis.performance import COMPONENTS, _default_store_path


HUD_STYLESHEET = """
QFrame#statusCard {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #131720, stop:1 #0b0e14);
    border: 1px solid rgba(245, 158, 11, 0.18);
    border-radius: 18px;
}
QFrame#statusCard:hover {
    border: 1px solid rgba(245, 158, 11, 0.32);
}
QFrame#statusCard[status="ok"] { border: 1px solid rgba(34, 197, 94, 0.42); }
QFrame#statusCard[status="active"] { border: 1px solid rgba(245, 158, 11, 0.48); }
QFrame#statusCard[status="error"] { border: 1px solid rgba(239, 68, 68, 0.5); }
QFrame#statusCard[status="idle"] { border: 1px solid rgba(148, 163, 184, 0.24); }
QFrame#statusCard QLabel#statusIcon { color: #f59e0b; font-size: 21px; }
QFrame#statusCard[status="ok"] QLabel#statusIcon { color: #22c55e; }
QFrame#statusCard[status="active"] QLabel#statusIcon { color: #f59e0b; }
QFrame#statusCard[status="error"] QLabel#statusIcon { color: #ef4444; }
QFrame#statusCard QLabel#statusName {
    color: #94a3b8; font-size: 10px; font-weight: 700; letter-spacing: 1.2px;
}
QFrame#statusCard QLabel#statusValue {
    color: #f8fafc; font-size: 15px; font-weight: 700;
}
QFrame#statusCard[status="ok"] QLabel#statusValue { color: #4ade80; }
QFrame#statusCard[status="active"] QLabel#statusValue { color: #fbbf24; }
QFrame#statusCard[status="error"] QLabel#statusValue { color: #f87171; }
QFrame#statusCard[status="idle"] QLabel#statusValue { color: #cbd5e1; }

QFrame#performancePanel {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #10141d, stop:1 #080a0f);
    border: 1px solid rgba(245, 158, 11, 0.16);
    border-radius: 18px;
}
QFrame#systemPanel {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 #10141d, stop:1 #080a0f);
    border: 1px solid rgba(245, 158, 11, 0.16);
    border-radius: 18px;
}
QFrame#systemTile {
    background: #11151d;
    border: 1px solid #22262e;
    border-radius: 10px;
}
QLabel#systemLabel {
    color: #71717a; font-size: 9px; font-weight: 700; letter-spacing: 1px;
}
QLabel#systemValue {
    color: #f8fafc; font-size: 16px; font-weight: 700;
}
QFrame#perfStat {
    background: #11151d;
    border: 1px solid #22262e;
    border-radius: 10px;
}
QLabel#perfLabel {
    color: #71717a; font-size: 9px; font-weight: 700; letter-spacing: 1px;
}
QLabel#perfValue {
    color: #f8fafc; font-size: 16px; font-weight: 700;
}
QFrame#performancePanel QLabel#perfNote {
    color: #71717a; font-size: 10px;
}
QPushButton#perfButton {
    background: #1b2029; color: #fbbf24; border: 1px solid #3a3f4b;
    border-radius: 8px; padding: 4px 10px; font-size: 10px; font-weight: 700;
}
QPushButton#perfButton:hover {
    background: #232a35; border-color: #f59e0b;
}
QDialog {
    background: #0a0b0f;
}
QTableWidget {
    background: #0d1017; alternate-background-color: #11151d;
    color: #e5e7eb; border: 1px solid #27272a; border-radius: 8px;
    gridline-color: #22262e; font-size: 11px;
}
QTableWidget::item {
    padding: 4px 6px;
}
QHeaderView::section {
    background: #161920; color: #94a3b8; border: none;
    padding: 6px; font-size: 10px; font-weight: 700;
}
"""


def _format_ms(value: Optional[float]) -> str:
    if value is None:
        return "-"
    value = float(value)
    if value < 1000:
        return f"{int(round(value))} ms"
    return f"{value / 1000:.2f} s"


class StatusCard(QFrame):
    """Compact card: icon, short name and a short, colour-coded status."""

    def __init__(self, icon: str, name: str, parent=None):
        super().__init__(parent)
        self.setObjectName("statusCard")
        self.setProperty("status", "idle")
        self.setMinimumHeight(64)
        self.setMaximumHeight(88)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(10)

        self._icon_label = QLabel(icon)
        self._icon_label.setObjectName("statusIcon")
        self._icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._icon_label.setFixedSize(30, 30)
        layout.addWidget(self._icon_label)

        text_col = QVBoxLayout()
        text_col.setSpacing(1)
        self._name_label = QLabel(name)
        self._name_label.setObjectName("statusName")
        self._name_label.setStyleSheet(
            "font-size: 11px; font-weight: 600; letter-spacing: 0.8px;"
            " color: #94a3b8;"
        )
        self._status_label = QLabel("-")
        self._status_label.setObjectName("statusValue")
        self._status_label.setStyleSheet(
            "font-size: 15px; font-weight: 700; color: #f4f4f5;"
        )
        text_col.addWidget(self._name_label)
        text_col.addWidget(self._status_label)
        layout.addLayout(text_col, 1)

        self._status_text = "-"
        self._status_state = "idle"
        self._status_effect = QGraphicsOpacityEffect(self._status_label)
        self._status_effect.setOpacity(1.0)
        self._status_label.setGraphicsEffect(self._status_effect)
        self._status_anim: Optional[QPropertyAnimation] = None

    def set_status(self, text: str, state: str = "idle") -> None:
        if text == self._status_text and state == self._status_state:
            return
        self._status_text = text
        self._status_state = state
        if state not in ("ok", "active", "error", "idle"):
            state = "idle"
        self.setProperty("status", state)
        self.style().unpolish(self)
        self.style().polish(self)
        self._status_label.setText(text)
        if self._status_anim is not None:
            self._status_anim.stop()
        self._status_anim = QPropertyAnimation(self._status_effect, b"opacity", self)
        self._status_anim.setDuration(150)
        self._status_anim.setStartValue(0.45)
        self._status_anim.setEndValue(1.0)
        self._status_anim.start()


class PerformancePanel(QFrame):
    """Compact HUD strip with the latest completed request and 20-request averages."""

    def __init__(self, performance_path: Optional[str | Path] = None, parent=None):
        super().__init__(parent)
        self.setObjectName("performancePanel")
        self._path = (
            Path(performance_path).expanduser()
            if performance_path
            else _default_store_path()
        )
        self.setMinimumHeight(176)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(6)

        header = QHBoxLayout()
        header.setSpacing(8)
        title = QLabel("PERFORMANCE")
        title.setStyleSheet(
            "color: #94a3b8; font-size: 10px; font-weight: 700; letter-spacing: 1.4px;"
        )
        header.addWidget(title)
        header.addStretch(1)
        self.details_button = QPushButton("Details")
        self.details_button.setObjectName("perfButton")
        self.details_button.setFixedHeight(24)
        self.details_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.details_button.clicked.connect(self._open_details)
        header.addWidget(self.details_button)
        layout.addLayout(header)

        stats = QGridLayout()
        stats.setSpacing(8)
        self.answer_value = self._make_stat(stats, 0, 0, "ANSWER")
        self.first_word_value = self._make_stat(stats, 0, 1, "FIRST WORD")
        self.total_response_value = self._make_stat(stats, 0, 2, "TOTAL RESPONSE")
        self.total_request_value = self._make_stat(stats, 0, 3, "TOTAL REQUEST")
        self.stt_value = self._make_stat(stats, 1, 0, "STT")
        self.llm_value = self._make_stat(stats, 1, 1, "LLM")
        self.tts_value = self._make_stat(stats, 1, 2, "TTS")
        self.playback_value = self._make_stat(stats, 1, 3, "PLAYBACK")
        layout.addLayout(stats, 1)

        self.avg_label = QLabel("Avg last 20: -")
        self.avg_label.setObjectName("perfNote")
        self.counts_label = QLabel("Characters - · Words -")
        self.counts_label.setObjectName("perfNote")
        self.note_label = QLabel("No performance data yet")
        self.note_label.setObjectName("perfNote")
        layout.addWidget(self.avg_label)
        layout.addWidget(self.counts_label)
        layout.addWidget(self.note_label)

    def _make_stat(self, grid: QGridLayout, row: int, col: int, label: str) -> QLabel:
        box = QFrame()
        box.setObjectName("perfStat")
        box_layout = QVBoxLayout(box)
        box_layout.setContentsMargins(8, 6, 8, 6)
        box_layout.setSpacing(2)
        caption = QLabel(label)
        caption.setObjectName("perfLabel")
        caption.setStyleSheet(
            "font-size: 9px; font-weight: 700; letter-spacing: 1px; color: #71717a;"
        )
        value_label = QLabel("-")
        value_label.setObjectName("perfValue")
        value_label.setStyleSheet(
            "font-size: 15px; font-weight: 700; color: #f4f4f5;"
        )
        box_layout.addWidget(caption)
        box_layout.addWidget(value_label)
        grid.addWidget(box, row, col)
        return value_label

    def update_performance(self, data: Optional[dict[str, Any]],
                           averages: Optional[dict[str, Any]] = None) -> None:
        data = data.to_dict() if hasattr(data, "to_dict") else (data or {})
        averages = averages or {}
        completed = bool(data) and data.get("status") == "completed"

        if completed:
            self.answer_value.setText(_format_ms(data.get("response_ms")))
            self.first_word_value.setText(_format_ms(data.get("first_speech_ms")))
            self.total_response_value.setText(_format_ms(data.get("total_response_ms")))
            self.total_request_value.setText(_format_ms(data.get("total_request_ms")))
            self.stt_value.setText(_format_ms(_component_ms(data, "stt")))
            self.llm_value.setText(_format_ms(_component_ms(data, "llm_generation")))
            self.tts_value.setText(_format_ms(
                _component_ms(data, "tts_synthesis", "tts_synthesis_ms")
            ))
            self.playback_value.setText(_format_ms(
                _component_ms(data, "playback", "playback_ms")
            ))
            self.note_label.setText("Last request completed")
            self.note_label.setStyleSheet("color: #4ade80; font-size: 10px;")
        else:
            self.answer_value.setText("-")
            self.first_word_value.setText("-")
            self.total_response_value.setText("-")
            self.total_request_value.setText("-")
            if data and data.get("status"):
                self.note_label.setText(
                    f"Last request {str(data.get('status'))} - timings withheld"
                )
            else:
                self.note_label.setText("No performance data yet")
            self.note_label.setStyleSheet("color: #f87171; font-size: 10px;")

        characters = data.get("characters") if completed else None
        words = data.get("words") if completed else None
        self.counts_label.setText(
            f"Characters {characters if characters is not None else '-'}"
            f" · Words {words if words is not None else '-'}"
        )

        avg_answer = averages.get("response_ms")
        avg_total = averages.get("total_response_ms")
        if avg_answer is not None or avg_total is not None:
            self.avg_label.setText(
                "Avg last 20: answer "
                f"{_format_ms(avg_answer)} · total response {_format_ms(avg_total)}"
            )
        else:
            self.avg_label.setText("Avg last 20: -")

    def _open_details(self) -> None:
        dialog = PerformanceDialog(self._path, self)
        dialog.exec()


class PerformanceDialog(QDialog):
    """Separate detailed view for one request, components, averages and history."""

    def __init__(self, performance_path: Optional[str | Path] = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Jarvis performance details")
        self.resize(760, 620)
        apply_theme(self, "dark_amber")
        self.setStyleSheet(self.styleSheet() + "\n" + HUD_STYLESHEET)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        self.title_label = QLabel("No performance data yet")
        self.title_label.setStyleSheet(
            "color: #f4f4f5; font-size: 18px; font-weight: 700;"
        )
        layout.addWidget(self.title_label)

        self.totals_label = QLabel("-")
        self.totals_label.setWordWrap(True)
        self.totals_label.setStyleSheet("color: #a1a1aa; font-size: 12px;")
        layout.addWidget(self.totals_label)

        components_title = QLabel("COMPONENTS")
        components_title.setStyleSheet(
            "color: #94a3b8; font-size: 10px; font-weight: 700; letter-spacing: 1.2px;"
        )
        layout.addWidget(components_title)
        self.components_table = QTableWidget(0, 4, self)
        self.components_table.setHorizontalHeaderLabels(
            ["Component", "Time", "Status", "Calls"]
        )
        self.components_table.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers
        )
        self.components_table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows
        )
        self.components_table.verticalHeader().setVisible(False)
        self.components_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch
        )
        for column in (1, 2, 3):
            self.components_table.horizontalHeader().setSectionResizeMode(
                column, QHeaderView.ResizeMode.ResizeToContents
            )
        layout.addWidget(self.components_table, 1)

        self.avg_label = QLabel("Averages (last 20 completed): -")
        self.avg_label.setWordWrap(True)
        self.avg_label.setStyleSheet("color: #a1a1aa; font-size: 12px;")
        layout.addWidget(self.avg_label)

        history_title = QLabel("RECENT REQUESTS")
        history_title.setStyleSheet(
            "color: #94a3b8; font-size: 10px; font-weight: 700; letter-spacing: 1.2px;"
        )
        layout.addWidget(history_title)
        self.history_table = QTableWidget(0, 6, self)
        self.history_table.setHorizontalHeaderLabels(
            ["Status", "Answer", "First word", "Total response", "Total request", "Chars / Words"]
        )
        self.history_table.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers
        )
        self.history_table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows
        )
        self.history_table.verticalHeader().setVisible(False)
        self.history_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch
        )
        for column in range(1, 6):
            self.history_table.horizontalHeader().setSectionResizeMode(
                column, QHeaderView.ResizeMode.ResizeToContents
            )
        layout.addWidget(self.history_table, 2)

        footer = QHBoxLayout()
        self.log_label = QLabel("Log: -")
        self.log_label.setStyleSheet("color: #71717a; font-size: 10px;")
        self.log_label.setWordWrap(True)
        footer.addWidget(self.log_label, 1)
        copy_button = QPushButton("Copy log path")
        copy_button.clicked.connect(self._copy_log_path)
        footer.addWidget(copy_button)
        layout.addLayout(footer)

        close_button = QPushButton("Close")
        close_button.clicked.connect(self.close)
        layout.addWidget(close_button, 0, Qt.AlignmentFlag.AlignRight)

        self._path = (
            Path(performance_path).expanduser()
            if performance_path
            else _default_store_path()
        )
        self._reload()

    def _reload(self) -> None:
        try:
            payload = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            payload = {}

        latest = payload.get("latest") or {}
        averages = payload.get("averages") or {}
        history = payload.get("history") or []

        if latest.get("request_id"):
            status = str(latest.get("status", "unknown"))
            if status == "completed":
                self.title_label.setText(f"Latest request · completed")
                totals = [
                    f"Answer: {_format_ms(latest.get('response_ms'))}",
                    f"First word: {_format_ms(latest.get('first_speech_ms'))}",
                    f"Total response: {_format_ms(latest.get('total_response_ms'))}",
                    f"Total request: {_format_ms(latest.get('total_request_ms'))}",
                    f"First visible: {_format_ms(latest.get('first_visible_ms'))}",
                    f"Chars/words: {latest.get('characters', 0)} / {latest.get('words', 0)}",
                ]
                self.totals_label.setText(" · ".join(totals))
            else:
                self.title_label.setText(f"Latest request · {status}")
                self.totals_label.setText(
                    "Timings withheld for non-completed requests."
                )
        else:
            self.title_label.setText("No performance data yet")
            self.totals_label.setText("-")

        self.components_table.setRowCount(0)
        components = latest.get("components") or {}
        for name in COMPONENTS:
            data = components.get(name) or {"ms": 0, "status": "skipped", "calls": 0}
            row = self.components_table.rowCount()
            self.components_table.insertRow(row)
            values = [
                name,
                _format_ms(data.get("ms")),
                str(data.get("status", "skipped")),
                str(data.get("calls", 0)),
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if column in (1, 3):
                    item.setTextAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
                self.components_table.setItem(row, column, item)

        if averages:
            self.avg_label.setText(
                "Averages (last 20 completed): "
                f"answer {_format_ms(averages.get('response_ms'))} · "
                f"first word {_format_ms(averages.get('first_speech_ms'))} · "
                f"total response {_format_ms(averages.get('total_response_ms'))} · "
                f"total request {_format_ms(averages.get('total_request_ms'))}"
            )
        else:
            self.avg_label.setText("Averages (last 20 completed): -")

        self.history_table.setRowCount(0)
        for entry in list(history)[-20:]:
            row = self.history_table.rowCount()
            self.history_table.insertRow(row)
            completed = str(entry.get("status", "")) == "completed"
            values = [
                str(entry.get("status", "-")),
                _format_ms(entry.get("response_ms")) if completed else "-",
                _format_ms(entry.get("first_speech_ms")) if completed else "-",
                _format_ms(entry.get("total_response_ms")) if completed else "-",
                _format_ms(entry.get("total_request_ms")) if completed else "-",
                f"{entry.get('characters', 0)} / {entry.get('words', 0)}",
            ]
            for column, value in enumerate(values):
                self.history_table.setItem(row, column, QTableWidgetItem(value))

        self.log_label.setText(f"Log: {self._path}")

    def _copy_log_path(self) -> None:
        QApplication.clipboard().setText(str(self._path))


def _component_ms(data: dict[str, Any], name: str,
                  flat_key: Optional[str] = None) -> Optional[float]:
    components = data.get("components") or {}
    entry = components.get(name) or {}
    value = entry.get("ms")
    if value is None and flat_key:
        value = data.get(flat_key)
    return value


def _short_gpu_name(name: str) -> str:
    cleaned = str(name).split("[")[0].split(",")[0].strip()
    return cleaned[:24] + "..." if len(cleaned) > 24 else cleaned


def _read_system_metrics() -> dict[str, Any]:
    """Read compact system values off the GUI thread.

    The dashboard calls this from a worker thread.  Failures stay as None so
    the panel can show an em dash instead of a fabricated value.
    """
    import psutil

    metrics: dict[str, Any] = {
        "cpu": None,
        "ram": None,
        "gpu": None,
        "disk": None,
        "network": None,
        "details": {},
    }
    try:
        metrics["cpu"] = psutil.cpu_percent(interval=0.1)
    except Exception:
        pass
    try:
        memory = psutil.virtual_memory()
        metrics["ram"] = {
            "percent": memory.percent,
            "total": memory.total,
            "available": memory.available,
        }
    except Exception:
        pass
    try:
        usage = psutil.disk_usage("/")
        metrics["disk"] = {
            "percent": usage.percent,
            "total": usage.total,
            "free": usage.free,
        }
    except Exception:
        pass
    try:
        import socket

        addresses = psutil.net_if_addrs()
        for name, entries in addresses.items():
            if name == "lo":
                continue
            for entry in entries:
                if entry.family == socket.AF_INET:
                    metrics["network"] = entry.address
                    metrics["details"]["network_interface"] = name
                    break
            if metrics["network"]:
                break
    except Exception:
        pass
    try:
        from jarvis.tools.builtin.system_info import _gpu_info

        gpu = _gpu_info()
        if gpu.get("available") and gpu.get("gpus"):
            first = gpu["gpus"][0]
            metrics["gpu"] = _short_gpu_name(first.get("name") or "GPU")
            metrics["details"]["gpu_name"] = first.get("name")
    except Exception:
        pass
    return metrics


class SystemPanel(QFrame):
    """Compact CPU/RAM/GPU/disk/network strip."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("systemPanel")
        self.setMinimumHeight(82)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 8, 14, 10)
        layout.setSpacing(6)

        header = QHBoxLayout()
        header.setSpacing(8)
        title = QLabel("SYSTEM")
        title.setStyleSheet(
            "color: #94a3b8; font-size: 10px; font-weight: 700; letter-spacing: 1.4px;"
        )
        header.addWidget(title)
        header.addStretch(1)
        live = QLabel("LIVE")
        live.setStyleSheet("color: #475569; font-size: 9px; font-weight: 700;")
        header.addWidget(live)
        layout.addLayout(header)

        grid = QGridLayout()
        grid.setSpacing(6)
        self.cpu_value = self._make_metric(grid, 0, 0, "CPU")
        self.ram_value = self._make_metric(grid, 0, 1, "RAM")
        self.gpu_value = self._make_metric(grid, 0, 2, "GPU")
        self.disk_value = self._make_metric(grid, 0, 3, "DISK")
        self.network_value = self._make_metric(grid, 0, 4, "NETWORK")
        layout.addLayout(grid, 1)

    def _make_metric(self, grid: QGridLayout, row: int, col: int, label: str) -> QLabel:
        box = QFrame()
        box.setObjectName("systemTile")
        box_layout = QVBoxLayout(box)
        box_layout.setContentsMargins(8, 6, 8, 6)
        box_layout.setSpacing(1)
        caption = QLabel(label)
        caption.setObjectName("systemLabel")
        caption.setStyleSheet(
            "font-size: 9px; font-weight: 700; letter-spacing: 1px; color: #71717a;"
        )
        value = QLabel("-")
        value.setObjectName("systemValue")
        value.setStyleSheet("font-size: 14px; font-weight: 700; color: #f4f4f5;")
        box_layout.addWidget(caption)
        box_layout.addWidget(value)
        grid.addWidget(box, row, col)
        return value

    def set_metrics(self, metrics: dict[str, Any]) -> None:
        cpu = metrics.get("cpu")
        self.cpu_value.setText(f"{float(cpu):.0f}%" if cpu is not None else "-")

        ram = metrics.get("ram") or {}
        ram_percent = ram.get("percent")
        self.ram_value.setText(
            f"{float(ram_percent):.0f}%" if ram_percent is not None else "-"
        )

        gpu = metrics.get("gpu")
        self.gpu_value.setText(str(gpu) if gpu else "-")

        disk = metrics.get("disk") or {}
        disk_percent = disk.get("percent")
        self.disk_value.setText(
            f"{float(disk_percent):.0f}%" if disk_percent is not None else "-"
        )

        network = metrics.get("network")
        self.network_value.setText(str(network) if network else "-")

        details = metrics.get("details") or {}
        ram_total = ram.get("total")
        ram_free = ram.get("available")
        disk_total = disk.get("total")
        disk_free = disk.get("free")
        tooltip = (
            f"CPU: {float(cpu):.1f}% load\n"
            if cpu is not None else "CPU: unavailable\n"
        )
        if ram_total is not None and ram_free is not None:
            tooltip += (
                f"RAM: {_human_bytes(int(ram_total))} total, "
                f"{_human_bytes(int(ram_free))} available\n"
            )
        if disk_total is not None and disk_free is not None:
            tooltip += (
                f"Disk: {_human_bytes(int(disk_total))} total, "
                f"{_human_bytes(int(disk_free))} free\n"
            )
        if details.get("gpu_name"):
            tooltip += f"GPU: {details['gpu_name']}\n"
        if network and details.get("network_interface"):
            tooltip += f"Network: {network} on {details['network_interface']}\n"
        elif network:
            tooltip += f"Network: {network}\n"
        if not tooltip.endswith("\n"):
            tooltip += "\n"
        tooltip += "Values unavailable are shown as -."
        self.setToolTip(tooltip)


def _human_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(value) < 1024.0 or unit == "TB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{value:.1f} TB"


class DashboardWindow(QWidget):
    core_preview_requested = pyqtSignal(str)

    """Responsive Jarvis HUD with a central AI core, four status cards, a
    compact system metric strip and a performance strip."""

    def __init__(self, parent=None, theme: str = "dark_amber", accent: str | None = None,
                 core_theme: str | None = None, core_style: str | None = None,
                 energy_core: str | None = None, ui_core_theme: str | None = None,
                 ui_core: str | None = None, ui_core_style: str | None = None,
                 performance_path: Optional[str | Path] = None,
                 poll_performance: bool = True, **kwargs):
        super().__init__(parent)
        self.setWindowTitle("🤖 Jarvis Dashboard")
        self.setMinimumSize(760, 780)
        self.resize(1200, 820)
        self._theme = theme
        self._accent = accent
        self._core_theme = (core_theme or core_style or energy_core or ui_core_theme
                            or ui_core or ui_core_style or kwargs.get('ui_core')
                            or kwargs.get('style') or "classic_amber")
        self._daemon_running = False
        self._ptt_mode = "wake_word"
        try:
            from jarvis.config import load_settings
            self._ptt_mode = str(
                getattr(load_settings(), "voice_control_mode", "wake_word")
                or "wake_word"
            )
        except Exception:
            pass
        self._mic_available = False
        self._stt_ok = True
        self._tts_available = self._read_tts_available()
        self._lm_connected = False
        self._lm_checked = False
        self._ha_state = "unreachable"
        self._ptt_listening = False
        self._ptt_error = False
        self._system_metrics_tick = 0
        self._last_performance_id: Optional[str] = None
        self._last_live_check = 0.0
        self._system_metrics_queue: queue.Queue = queue.Queue()
        self._live_status_queue: queue.Queue = queue.Queue()
        self._live_status_seq = 0
        self._performance_path = (
            Path(performance_path).expanduser() if performance_path else _default_store_path()
        )

        self._apply_styles()
        self._build_ui()
        self._update_time()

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

        # Refresh probe-backed cards and performance snapshot.
        self._status_timer = QTimer(self)
        self._status_timer.setInterval(2000)
        self._status_timer.timeout.connect(self._refresh_system_status)
        self._status_timer.start()
        self._refresh_system_status()

        self._performance_timer = QTimer(self)
        self._performance_timer.setInterval(1000)
        self._performance_timer.timeout.connect(self._poll_performance)
        self._performance_timer.start()
        if not poll_performance:
            self._performance_timer.stop()

        # Worker results are handed to the GUI thread through a queue; worker
        # threads never touch widgets directly, so they stay safe if the window
        # is closed while a read is still in flight.
        self._worker_timer = QTimer(self)
        self._worker_timer.setInterval(500)
        self._worker_timer.timeout.connect(self._drain_worker_queues)
        self._worker_timer.start()

    # ── construction helpers ────────────────────────────────────────────
    def _read_tts_available(self) -> bool:
        try:
            from jarvis.config import load_settings
            cfg = load_settings()
            engine = str(getattr(cfg, "tts_engine", "") or "").lower()
            if not engine or engine in ("none", "off", "disabled"):
                return False
            if not bool(getattr(cfg, "tts_enabled", True)):
                return False
            if engine == "home_assistant" and shutil.which("mpg123") is None:
                return False
            return True
        except Exception:
            return False

    def _apply_styles(self) -> None:
        apply_theme(self, self._theme, self._accent)
        self.setStyleSheet(self.styleSheet() + "\n" + HUD_STYLESHEET)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(10)

        # ── Header ────────────────────────────────────────────────────────
        header = QHBoxLayout()
        header.setSpacing(12)
        title = QLabel("JARVIS")
        title.setStyleSheet("font-size: 24px; font-weight: 900; letter-spacing: 6px; color: #fbbf24;")
        header.addWidget(title)
        self.status_label = QLabel("● ONLINE")
        self.status_label.setStyleSheet("font-size: 12px; font-weight: 600; color: #22c55e;")
        header.addWidget(self.status_label)
        header.addStretch()
        self.time_label = QLabel("")
        self.time_label.setStyleSheet("font-size: 12px; color: #94a3b8;")
        header.addWidget(self.time_label)
        self.ptt_label = QLabel("VOICE: WAKE WORD")
        self.ptt_label.setStyleSheet("font-size: 11px; font-weight: 600; color: #fbbf24;")
        header.addWidget(self.ptt_label)
        cores_btn = QPushButton("⚡ Cores")
        cores_btn.setToolTip("Compare and select an energy core")
        cores_btn.clicked.connect(self._open_core_selection)
        header.addWidget(cores_btn)
        root.addLayout(header)

        # ── Main three-column area ────────────────────────────────────────
        main = QHBoxLayout()
        main.setSpacing(12)

        # Left column: system panel
        left_col = QVBoxLayout()
        left_col.setSpacing(8)
        self.system_panel = SystemPanel()
        left_col.addWidget(self.system_panel, 1)
        main.addLayout(left_col, 1)

        # Center column: energy core + state
        center_col = QVBoxLayout()
        center_col.setSpacing(6)
        self.core = AICoreWidget(
            theme=self._theme, accent=self._accent,
            core_theme=self._core_theme,
        )
        center_col.addWidget(self.core, 1)
        self.state_label = QLabel("IDLE")
        self.state_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.state_label.setStyleSheet(
            "font-size: 15px; font-weight: 700; letter-spacing: 3px;"
        )
        center_col.addWidget(self.state_label, 0, Qt.AlignmentFlag.AlignCenter)
        self.status_msg = QLabel("SYSTEM READY")
        self.status_msg.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_msg.setStyleSheet(
            "font-size: 11px; color: #64748b; letter-spacing: 2px;"
        )
        center_col.addWidget(self.status_msg, 0, Qt.AlignmentFlag.AlignCenter)
        main.addLayout(center_col, 3)

        # Right column: performance panel
        right_col = QVBoxLayout()
        right_col.setSpacing(8)
        self.performance_panel = PerformancePanel(self._performance_path)
        self.performance_panel.details_button.clicked.connect(
            self._show_performance_details
        )
        right_col.addWidget(self.performance_panel, 1)
        main.addLayout(right_col, 1)

        root.addLayout(main, 1)

        # ── Status cards row ──────────────────────────────────────────────
        status_row = QHBoxLayout()
        status_row.setSpacing(10)
        self.status_cards: dict[str, StatusCard] = {}
        cards = [
            ("microphone", "🎤", "Microphone"),
            ("ai", "🧠", "AI"),
            ("speech", "🔊", "Speech output"),
            ("home_assistant", "🏠", "Home Assistant"),
        ]
        for key, icon, name in cards:
            card = StatusCard(icon, name)
            self.status_cards[key] = card
            status_row.addWidget(card, 1)
        root.addLayout(status_row)

    # ── status cards ────────────────────────────────────────────────────
    def _update_status_cards(self, state: Any = None) -> None:
        if state is None:
            try:
                from jarvis.activity import get_jarvis_state
                state = get_jarvis_state().state
            except Exception:
                return
        state_name = str(getattr(state, "value", state)).lower()
        listening = self._ptt_listening or state_name in (
            "listening", "dictating", "dictation_processing"
        )

        mic_card = self.status_cards.get("microphone")
        if listening:
            mic_card.set_status("Hört zu", "ok")
        elif not self._mic_available or not self._stt_ok:
            mic_card.set_status("Fehler", "error")
        else:
            mic_card.set_status("Bereit", "idle")

        ai_card = self.status_cards.get("ai")
        if not self._lm_connected:
            ai_card.set_status("Fehler", "error")
        elif state_name in ("thinking", "dictation_processing"):
            ai_card.set_status("Verarbeitet", "active")
        else:
            ai_card.set_status("Verbunden", "ok")

        speech_card = self.status_cards.get("speech")
        if state_name == "speaking":
            speech_card.set_status("Spricht", "ok")
        elif not self._tts_available:
            speech_card.set_status("Fehler", "error")
        else:
            speech_card.set_status("Bereit", "idle")

        ha_card = self.status_cards.get("home_assistant")
        if self._ha_state == "connected":
            ha_card.set_status("Verbunden", "ok")
        elif self._ha_state == "unreachable":
            ha_card.set_status("Getrennt", "idle")
        else:
            ha_card.set_status("Fehler", "error")
        self._sync_core_error()

    def _sync_core_error(self) -> None:
        error = (
            (self._lm_checked and not self._lm_connected)
            or not self._stt_ok
            or not self._tts_available
            or self._ptt_error
        )
        self.core.set_error(error)
        if error:
            self.state_label.setText("ERROR")
            self.status_msg.setText("SYSTEM ERROR")

    def _poll_state(self) -> None:
        try:
            from jarvis.activity import get_jarvis_state, JarvisState
            st = get_jarvis_state().state
            self.state_label.setText(str(st.value).upper())
            self.core._state = st
            self.core.update()
            msgs = {
                "asleep": "PTT READY" if (
                    getattr(self, "_ptt_mode", "wake_word") == "push_to_talk"
                    and getattr(self, "_daemon_running", False)
                ) else "SYSTEM READY",
                "idle": "SYSTEM READY",
                "listening": "LISTENING...",
                "thinking": "ANALYZING...",
                "speaking": "SPEAKING...",
                "dictating": "DICTATING...",
                "dictation_processing": "PROCESSING...",
            }
            self.status_msg.setText(msgs.get(st.value, "SYSTEM READY"))
            daemon_online = bool(getattr(self, "_daemon_running", False))
            ptt_mode = getattr(self, "_ptt_mode", "wake_word") == "push_to_talk"
            if st.value in ("listening", "thinking", "speaking"):
                self.status_label.setText("● ACTIVE")
                self.status_label.setStyleSheet(
                    "font-size: 12px; font-weight: 600; color: #22d3ee;"
                )
            elif st.value == "asleep" and daemon_online:
                self.state_label.setText("IDLE")
                self.status_label.setText(
                    "● PTT READY" if ptt_mode else "● ONLINE"
                )
                self.status_label.setStyleSheet(
                    "font-size: 12px; font-weight: 600; color: #22c55e;"
                )
                self.status_msg.setText(
                    "PTT READY" if ptt_mode else "SYSTEM READY"
                )
            elif st.value == "asleep":
                self.status_label.setText("● OFFLINE")
                self.status_label.setStyleSheet(
                    "font-size: 12px; font-weight: 600; color: #6b7280;"
                )
            else:
                self.status_label.setText("● ONLINE")
                self.status_label.setStyleSheet(
                    "font-size: 12px; font-weight: 600; color: #22c55e;"
                )
            self._update_status_cards(st)
        except Exception:
            pass

    def _update_time(self) -> None:
        self.time_label.setText(datetime.now().strftime("%H:%M:%S  %d.%m.%Y"))

    def _refresh_system_status(self) -> None:
        try:
            import threading
            import time

            # Probe microphone availability without touching the audio device.
            try:
                import sounddevice as sd
                inputs = [
                    d for d in sd.query_devices()
                    if d.get("max_input_channels", 0) > 0
                ]
                self._mic_available = bool(inputs)
            except Exception:
                self._mic_available = False

            # Re-check the TTS player dependency so a newly installed mpg123
            # is picked up without restarting the HUD.
            self._tts_available = self._read_tts_available()

            if not hasattr(self, "_last_live_check") or (
                time.monotonic() - self._last_live_check > 5.0
            ):
                self._last_live_check = time.monotonic()
                threading.Thread(target=self._live_status_worker, daemon=True).start()
            self._update_status_cards()
            self._system_metrics_tick += 1
            if self._system_metrics_tick >= 3:
                self._system_metrics_tick = 0
                self._refresh_system_metrics()
        except Exception:
            pass

    def _drain_worker_queues(self) -> None:
        while True:
            try:
                metrics = self._system_metrics_queue.get_nowait()
            except queue.Empty:
                break
            self._apply_system_metrics(metrics)
        while True:
            try:
                seq, lm_ok, ha_state = self._live_status_queue.get_nowait()
            except queue.Empty:
                break
            if seq == self._live_status_seq:
                self._apply_live_status(lm_ok, ha_state)

    def _refresh_system_metrics(self) -> None:
        if getattr(self, "_system_metrics_refresh_active", False):
            return
        if not hasattr(self, "system_panel"):
            return
        self._system_metrics_refresh_active = True

        result_queue = self._system_metrics_queue

        def worker() -> None:
            try:
                metrics = _read_system_metrics()
            except Exception:
                metrics = {}
            result_queue.put(metrics)

        import threading

        threading.Thread(target=worker, daemon=True).start()

    def _apply_system_metrics(self, metrics: dict) -> None:
        self._system_metrics_refresh_active = False
        try:
            self.system_panel.set_metrics(metrics)
        except Exception:
            pass

    def _live_status_worker(self) -> None:
        self._live_status_seq += 1
        seq = self._live_status_seq
        result_queue = self._live_status_queue

        def worker() -> None:
            lm_ok = False
            ha_state = "error"
            try:
                import requests

                from jarvis.config import load_settings
                cfg = load_settings()

                base = str(getattr(cfg, "llm_base_url", "") or "").rstrip("/")
                if base:
                    try:
                        resp = requests.get(f"{base}/models", timeout=1.5)
                        lm_ok = resp.status_code == 200
                    except Exception:
                        lm_ok = False

                ha_base = str(getattr(cfg, "home_assistant_url", "") or "").rstrip("/")
                token_file = str(getattr(cfg, "home_assistant_token_file", "") or "")
                if not ha_base or not token_file or not Path(token_file).expanduser().is_file():
                    ha_state = "error"
                else:
                    try:
                        token = Path(token_file).expanduser().read_text().strip()
                        resp = requests.get(
                            f"{ha_base}/api/",
                            headers={"Authorization": f"Bearer {token}"},
                            timeout=1.5,
                        )
                        ha_state = "connected" if resp.status_code == 200 else "error"
                    except Exception:
                        ha_state = "unreachable"
            except Exception:
                lm_ok, ha_state = False, "error"

            result_queue.put((seq, bool(lm_ok), str(ha_state)))

        import threading

        threading.Thread(target=worker, daemon=True).start()

    def _apply_live_status(self, lm_ok: bool, ha_state: str) -> None:
        self._lm_connected = bool(lm_ok)
        self._lm_checked = True
        self._ha_state = str(ha_state)
        self._update_status_cards()

    # ── compatibility updates from the app/daemon ───────────────────────
    def set_stt_status(self, vosk_connected: bool, whisper_loaded: bool,
                       active_engine: str, ptt_state: str = "IDLE",
                       vosk_error: Optional[str] = None) -> None:
        engine = str(active_engine or "").lower()
        if engine == "whisper":
            self._stt_ok = bool(whisper_loaded)
        else:
            self._stt_ok = bool(vosk_connected)
        self._update_status_cards()

    def set_ptt_state(self, state: str) -> None:
        ptt_mode = getattr(self, "_ptt_mode", "wake_word") == "push_to_talk"
        self._ptt_listening = state in ("RECORDING", "TRANSCRIBING")
        self._ptt_error = state == "ERROR"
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
            self.ptt_label.setStyleSheet(
                "font-size: 11px; font-weight: 700; color: #22d3ee;"
            )
        elif state == "ERROR":
            self.ptt_label.setStyleSheet(
                "font-size: 11px; font-weight: 700; color: #ef4444;"
            )
        else:
            self.ptt_label.setStyleSheet(
                "font-size: 11px; font-weight: 600; color: #fbbf24;"
            )
        self._update_status_cards()

    def set_tts_available(self, available: bool) -> None:
        self._tts_available = bool(available)
        self._update_status_cards()

    # ── performance display ─────────────────────────────────────────────
    def update_performance(self, data: Optional[dict[str, Any]],
                           averages: Optional[dict[str, Any]] = None) -> None:
        self.performance_panel.update_performance(data, averages)
        if data and isinstance(data, dict) and data.get("request_id"):
            self._last_performance_id = str(data["request_id"])

    def _poll_performance(self) -> None:
        try:
            payload = json.loads(
                self._performance_path.read_text(encoding="utf-8")
            )
        except (OSError, ValueError):
            return
        latest = payload.get("latest")
        if not latest:
            return
        request_id = latest.get("request_id")
        if request_id and request_id == self._last_performance_id:
            return
        self.update_performance(latest, payload.get("averages") or {})

    def _show_performance_details(self) -> None:
        dialog = PerformanceDialog(self)
        dialog.exec()

    # ── core selection / theming ────────────────────────────────────────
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
            self.core_preview_requested.emit(core_name)
        except Exception:
            pass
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
        except Exception as exc:
            from jarvis.debug import debug_log
            debug_log(f"core selection save failed: {exc}", "gui")

    def apply_theme_name(self, theme: str, accent: str | None = None,
                         core_theme: str | None = None) -> None:
        self._theme = theme
        self._accent = accent
        if core_theme is not None:
            self._core_theme = core_theme
        self._apply_styles()
        self.core.apply_theme(theme, accent, core_theme=self._core_theme)

    def apply_core_theme(self, core_theme: str) -> None:
        self._core_theme = core_theme
        self.core.apply_core_theme(core_theme)