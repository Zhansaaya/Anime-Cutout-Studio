"""Dark theme: Fusion style + dark palette + a small stylesheet."""
from __future__ import annotations

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

ACCENT = "#e0457b"        # sakura pink
ACCENT_DARK = "#b8325f"
BG = "#1b1c22"
PANEL = "#23252d"
PANEL_2 = "#2c2f39"
TEXT = "#e6e6ea"
MUTED = "#9a9cab"
KEYFRAME = "#f2c94c"
PROCESSED = "#3ecf8e"

STYLESHEET = f"""
QWidget {{ font-size: 10pt; }}
QMainWindow, QDialog {{ background: {BG}; }}
QDockWidget::title {{ background: {PANEL}; padding: 6px; font-weight: 600; }}
QGroupBox {{
    border: 1px solid {PANEL_2}; border-radius: 6px; margin-top: 14px; padding: 8px 6px 6px 6px;
}}
QGroupBox::title {{ subcontrol-origin: margin; left: 8px; padding: 0 4px; color: {MUTED}; }}
QPushButton, QToolButton {{
    background: {PANEL_2}; border: 1px solid #3a3e4b; border-radius: 5px; padding: 5px 10px;
}}
QPushButton:hover, QToolButton:hover {{ border-color: {ACCENT}; }}
QPushButton:pressed, QToolButton:pressed, QToolButton:checked {{ background: {ACCENT_DARK}; }}
QPushButton:disabled, QToolButton:disabled {{ color: #5d606c; border-color: #2f323c; }}
QPushButton#primary {{ background: {ACCENT}; border-color: {ACCENT}; color: white; font-weight: 600; }}
QPushButton#primary:disabled {{ background: #4a3340; color: #8d7b84; }}
QComboBox, QSpinBox, QLineEdit {{
    background: {PANEL_2}; border: 1px solid #3a3e4b; border-radius: 4px; padding: 3px 6px;
}}
QProgressBar {{
    background: {PANEL_2}; border: 1px solid #3a3e4b; border-radius: 4px; text-align: center; height: 16px;
}}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 3px; }}
QStatusBar {{ background: {PANEL}; color: {MUTED}; }}
QMenuBar {{ background: {PANEL}; }}
QMenu::item:selected, QMenuBar::item:selected {{ background: {ACCENT_DARK}; }}
QLabel#muted {{ color: {MUTED}; }}
QLabel#warning {{ color: #f2994a; }}
"""


def apply_dark_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    pal = QPalette()
    c = QColor
    pal.setColor(QPalette.ColorRole.Window, c(BG))
    pal.setColor(QPalette.ColorRole.WindowText, c(TEXT))
    pal.setColor(QPalette.ColorRole.Base, c(PANEL))
    pal.setColor(QPalette.ColorRole.AlternateBase, c(PANEL_2))
    pal.setColor(QPalette.ColorRole.ToolTipBase, c(PANEL_2))
    pal.setColor(QPalette.ColorRole.ToolTipText, c(TEXT))
    pal.setColor(QPalette.ColorRole.Text, c(TEXT))
    pal.setColor(QPalette.ColorRole.Button, c(PANEL_2))
    pal.setColor(QPalette.ColorRole.ButtonText, c(TEXT))
    pal.setColor(QPalette.ColorRole.Highlight, c(ACCENT))
    pal.setColor(QPalette.ColorRole.HighlightedText, c("#ffffff"))
    pal.setColor(QPalette.ColorRole.Link, c(ACCENT))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, c("#5d606c"))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, c("#5d606c"))
    app.setPalette(pal)
    app.setStyleSheet(STYLESHEET)
