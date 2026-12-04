"""Dark theme for the application (Qt style sheet + pyqtgraph defaults)."""

from __future__ import annotations

from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
LOGO_SVG = ASSETS_DIR / "logo.svg"
LOGO_PNG = ASSETS_DIR / "logo.png"
LOGO_ICO = ASSETS_DIR / "logo.ico"

BG = "#0f1115"
SURFACE = "#171a21"
SURFACE_2 = "#1e222b"
BORDER = "#2a303c"
TEXT = "#e6e9ef"
MUTED = "#8b93a5"
ACCENT = "#4f8cff"
GREEN = "#22c55e"
RED = "#ef4444"
PURPLE = "#a855f7"
ORANGE = "#ff4500"
AMBER = "#f59e0b"
PLOT_BG = "#12151b"

STYLE_SHEET = f"""
* {{
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 10pt;
    color: {TEXT};
}}
QMainWindow, QWidget#central {{ background: {BG}; }}
QScrollArea, QScrollArea > QWidget > QWidget {{ background: transparent; border: none; }}

QFrame#card {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 10px;
}}
QLabel#cardTitle {{
    color: {MUTED};
    font-size: 8.5pt;
    font-weight: 600;
}}
QWidget#sectionHeader {{ background: transparent; }}
QWidget#sectionHeader:hover QLabel#cardTitle, QWidget#sectionHeader:hover QLabel#sectionArrow {{ color: {TEXT}; }}
QLabel#sectionArrow {{ color: {MUTED}; font-size: 11pt; }}
QLabel#appTitle {{ font-size: 16pt; font-weight: 700; }}
QLabel#appSubtitle {{ color: {MUTED}; }}
QLabel#metricValue {{ font-size: 15pt; font-weight: 600; }}
QLabel#metricLabel {{ color: {MUTED}; font-size: 8.5pt; }}
QLabel:disabled {{ color: #4b5263; }}

QLineEdit, QDoubleSpinBox, QSpinBox, QComboBox, QPlainTextEdit, QListWidget {{
    background: {SURFACE_2};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 4px 6px;
    selection-background-color: {ACCENT};
}}
QLineEdit:focus, QDoubleSpinBox:focus, QSpinBox:focus, QComboBox:focus {{
    border: 1px solid {ACCENT};
}}
QLineEdit:disabled, QDoubleSpinBox:disabled, QSpinBox:disabled, QComboBox:disabled {{
    color: #4b5263;
    background: #161920;
}}
QComboBox::drop-down {{ border: none; width: 18px; }}
QComboBox QAbstractItemView {{ background: {SURFACE_2}; border: 1px solid {BORDER}; }}
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{ width: 0; border: none; }}
QListWidget::item {{ padding: 3px 2px; }}
QListWidget::item:selected {{ background: #23395f; border-radius: 4px; }}

QCheckBox::indicator {{
    width: 16px; height: 16px; border-radius: 4px;
    border: 1px solid {BORDER}; background: {SURFACE_2};
}}
QCheckBox::indicator:checked {{ background: {ACCENT}; border: 1px solid {ACCENT}; }}
QCheckBox#infinity:checked {{ color: {RED}; font-weight: bold; }}
QCheckBox#infinity::indicator:checked {{ background: {RED}; border: 1px solid {RED}; }}

QPushButton {{
    background: {SURFACE_2};
    border: 1px solid {BORDER};
    border-radius: 7px;
    padding: 6px 12px;
    font-weight: 600;
}}
QPushButton:hover {{ border-color: {ACCENT}; }}
QPushButton:pressed {{ background: #262b36; }}
QPushButton:disabled {{ color: #4b5263; background: #15181e; border-color: #20242d; }}
QPushButton#sparam {{ padding: 5px 0; min-width: 44px; font-size: 9pt; }}
QPushButton#sparam:checked {{ background: {ACCENT}; border: 1px solid {ACCENT}; color: #04101f; }}
QPushButton#sparam:checked:disabled {{ background: #2a3f66; color: #9fb4d9; }}
QPushButton#mode {{ padding: 5px 6px; font-size: 9pt; }}
QPushButton#mode:checked {{ background: {ACCENT}; border: 1px solid {ACCENT}; color: #04101f; }}
QPushButton#mode:checked:disabled {{ background: #2a3f66; color: #9fb4d9; }}
QPushButton#primary {{ background: {GREEN}; border: none; color: #04150a; font-size: 12pt; padding: 9px; }}
QPushButton#primary:hover {{ background: #34d671; }}
QPushButton#danger {{ background: {RED}; border: none; color: #1d0303; font-size: 12pt; padding: 9px; }}
QPushButton#danger:hover {{ background: #f26363; }}
QPushButton#connect {{ background: {PURPLE}; border: none; color: #13021f; }}
QPushButton#connect:hover {{ background: #b874f8; }}
QPushButton#primary:disabled, QPushButton#danger:disabled, QPushButton#connect:disabled {{
    background: #1b1f27; color: #4b5263;
}}

QProgressBar {{
    background: {SURFACE_2};
    border: 1px solid {BORDER};
    border-radius: 6px;
    height: 14px;
    text-align: center;
    font-size: 8.5pt;
}}
QProgressBar::chunk {{ background: {GREEN}; border-radius: 5px; }}

QSplitter::handle {{ background: {BG}; }}
QTabWidget::pane {{ border: none; background: {BG}; }}
QTabWidget#instrumentTabs > QTabBar::tab {{ font-size: 10.5pt; padding: 8px 22px; }}
QTabBar::tab {{
    background: {SURFACE}; color: {MUTED}; padding: 6px 16px; margin-right: 4px;
    border: 1px solid {BORDER}; border-bottom: none;
    border-top-left-radius: 8px; border-top-right-radius: 8px;
}}
QTabBar::tab:selected {{ background: {SURFACE_2}; color: {TEXT}; border-color: {ACCENT}; }}
QTabBar::tab:hover {{ color: {TEXT}; }}
QTableWidget {{
    background: {SURFACE_2}; border: 1px solid {BORDER}; border-radius: 6px;
    gridline-color: {BORDER}; selection-background-color: #23395f;
}}
QHeaderView::section {{
    background: {SURFACE}; color: {MUTED}; border: none; border-right: 1px solid {BORDER};
    border-bottom: 1px solid {BORDER}; padding: 4px; font-size: 8.5pt;
}}
QTableCornerButton::section {{ background: {SURFACE}; border: none; }}
QAbstractScrollArea::corner {{ background: {SURFACE}; border: none; }}
QStatusBar {{ background: {SURFACE}; color: {MUTED}; border-top: 1px solid {BORDER}; }}
QToolTip {{ background: {SURFACE_2}; color: {TEXT}; border: 1px solid {BORDER}; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar::handle:vertical {{ background: #2f3644; border-radius: 5px; min-height: 24px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 0; }}
QScrollBar::handle:horizontal {{ background: #2f3644; border-radius: 5px; min-width: 24px; }}
"""


def configure_pyqtgraph() -> None:
    import pyqtgraph as pg

    pg.setConfigOptions(antialias=True, background=PLOT_BG, foreground=MUTED)


def app_icon():
    """Application icon: crisp SVG rendering plus the PNG as a fallback."""
    from PySide6.QtGui import QIcon

    icon = QIcon(str(LOGO_SVG))
    if icon.isNull() or not icon.availableSizes() and icon.pixmap(32, 32).isNull():
        icon = QIcon(str(LOGO_PNG))
    return icon
