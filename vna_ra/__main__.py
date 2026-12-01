"""Command-line entry point: ``python -m vna_ra [--simulate] ...``."""

from __future__ import annotations

import argparse
import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from . import __version__, config


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="vna_ra", description="R&S ZNB sweep logger")
    p.add_argument("--simulate", action="store_true",
                   help="start with the built-in instrument simulator selected")
    p.add_argument("--resource", default=None,
                   help="VISA resource string (default: last used, else "
                        f"{config.DEFAULT_RESOURCE})")
    p.add_argument("--data-dir", type=Path, default=None,
                   help=f"folder for CSV files (default: last used, else {config.DEFAULT_DATA_DIR})")
    p.add_argument("--no-warning", action="store_true",
                   help="skip the Windows-update reminder at startup")
    p.add_argument("-v", "--verbose", action="store_true", help="log SCPI traffic")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p.parse_args(argv)


def setup_logging(verbose: bool, log_file: Path | None = config.LOG_FILE) -> None:
    """Log to the console (if there is one) and to a rotating log file.

    Started with ``pythonw`` (no console, as the desktop shortcut does) the file
    is the only record, so uncaught exceptions are written there too.
    """
    handlers: list[logging.Handler] = []
    if sys.stderr is not None:
        handlers.append(logging.StreamHandler())
    if log_file is not None:
        try:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            handlers.append(RotatingFileHandler(log_file, maxBytes=2_000_000, backupCount=3,
                                                encoding="utf-8"))
        except OSError:
            pass
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        handlers=handlers or [logging.NullHandler()],
    )

    def log_uncaught(exc_type, exc, tb):
        logging.getLogger("vna_ra").critical("Uncaught exception", exc_info=(exc_type, exc, tb))
        if sys.__excepthook__ is not None and sys.stderr is not None:
            sys.__excepthook__(exc_type, exc, tb)

    sys.excepthook = log_uncaught


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(args.verbose)
    logging.getLogger("vna_ra").info("VNA-RA %s starting (Python %s)", __version__,
                                     sys.version.split()[0])

    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from .gui.main_window import MainWindow
    from .gui.persist import user_settings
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

    window = MainWindow(simulate=args.simulate, resource=args.resource, data_dir=args.data_dir,
                        settings=user_settings())
    window.show()
    if not args.no_warning:
        QTimer.singleShot(0, window.show_startup_warning)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
