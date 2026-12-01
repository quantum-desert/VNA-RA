"""Command-line entry point: ``python -m vna_ra [--simulate] ...``."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from . import __version__, config


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="vna_ra", description="R&S ZNB sweep logger")
    p.add_argument("--simulate", action="store_true",
                   help="start with the built-in instrument simulator selected")
    p.add_argument("--resource", default=config.DEFAULT_RESOURCE,
                   help="VISA resource string (default: %(default)s)")
    p.add_argument("--data-dir", type=Path, default=config.DEFAULT_DATA_DIR,
                   help="folder for CSV files (default: %(default)s)")
    p.add_argument("--no-warning", action="store_true",
                   help="skip the Windows-update reminder at startup")
    p.add_argument("-v", "--verbose", action="store_true", help="log SCPI traffic")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )

    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from .gui.main_window import MainWindow
    from .gui.theme import STYLE_SHEET, app_icon

    if sys.platform == "win32":
        # Own taskbar identity, so Windows shows our icon instead of python.exe's.
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("VNA-RA.SweepLogger")
        except (AttributeError, OSError):
            pass

    app = QApplication(sys.argv if argv is None else ["vna_ra", *argv])
    app.setApplicationName("VNA-RA")
    app.setWindowIcon(app_icon())
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE_SHEET)

    window = MainWindow(simulate=args.simulate, resource=args.resource, data_dir=args.data_dir)
    window.show()
    if not args.no_warning:
        QTimer.singleShot(0, window.show_startup_warning)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
