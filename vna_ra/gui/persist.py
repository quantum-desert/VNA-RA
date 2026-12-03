"""Remembers the sidebar settings between sessions.

Values are stored with :class:`QSettings` in an INI file
(``%APPDATA%\\VNA-RA\\VNA-RA.ini`` on Windows). Each value is restored on its
own, so a missing or unreadable entry just keeps the built-in default.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Callable

from PySide6.QtCore import QSettings

if TYPE_CHECKING:
    from .main_window import MainWindow

log = logging.getLogger(__name__)

ORGANIZATION = "VNA-RA"
APPLICATION = "VNA-RA"


def user_settings() -> QSettings:
    """The settings file used by the real application."""
    return QSettings(QSettings.IniFormat, QSettings.UserScope, ORGANIZATION, APPLICATION)


def _to_bool(v: Any) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "on")
    return bool(v)


def _to_list(v: Any) -> list[str]:
    if isinstance(v, str):
        return [x for x in (p.strip() for p in v.split(",")) if x]
    return [str(x) for x in v or []]


def _spin(name: str) -> tuple[Callable[[MainWindow], Any], Callable[[MainWindow, Any], None]]:
    return (lambda w: getattr(w, name).value(),
            lambda w, v: getattr(w, name).setValue(float(v)))


def _check(name: str) -> tuple[Callable[[MainWindow], Any], Callable[[MainWindow, Any], None]]:
    return (lambda w: getattr(w, name).isChecked(),
            lambda w, v: getattr(w, name).setChecked(_to_bool(v)))


def _mode_value(data: Any) -> str:
    return str(getattr(data, "value", data))


def _set_completion(w: MainWindow, v: Any) -> None:
    combo = w.completion_combo
    for i in range(combo.count()):
        if _mode_value(combo.itemData(i)) == str(v):
            combo.setCurrentIndex(i)
            return
    raise ValueError(f"unknown completion mode {v!r}")


def _set_text(attr: str) -> Callable[[MainWindow, Any], None]:
    def setter(w: MainWindow, v: Any) -> None:
        if str(v).strip():
            getattr(w, attr).setText(str(v))
    return setter


def _set_resource(w: MainWindow, v: Any) -> None:
    if str(v).strip():
        w.resource_combo.setCurrentText(str(v))


#: key -> (read from window, apply to window)
FIELDS: dict[str, tuple[Callable[[MainWindow], Any], Callable[[MainWindow, Any], None]]] = {
    "instrument/resource": (lambda w: w.resource_combo.currentText().strip(), _set_resource),
    "instrument/completion": (lambda w: _mode_value(w.completion_combo.currentData()),
                              _set_completion),
    "sweep/start_mhz": _spin("start_box"),
    "sweep/stop_mhz": _spin("stop_box"),
    "sweep/rbw_hz": _spin("rbw_box"),
    "sweep/power_enabled": _check("power_check"),
    "sweep/power_dbm": _spin("power_box"),
    "sweep/mode": (lambda w: w.sweep_mode(),
                   lambda w, v: w.set_sweep_mode(str(v).strip().lower())),
    "sweep/power_start_dbm": _spin("power_start_box"),
    "sweep/power_stop_dbm": _spin("power_stop_box"),
    "sweep/power_step_db": _spin("power_step_box"),
    "sweep/sweeps_per_power": _spin("sweeps_per_power_box"),
    "sweep/points": _spin("points_box"),
    "sweep/runtime_hr": _spin("runtime_box"),
    "sweep/split": _check("split_check"),
    "sweep/window_mhz": _spin("window_box"),
    "sweep/s_params": (lambda w: ",".join(w.sparam_selector.selected()),
                       lambda w, v: w.sparam_selector.set_selected(_to_list(v)) if _to_list(v)
                       else None),
    "data/dir": (lambda w: w.data_dir_edit.text().strip(), _set_text("data_dir_edit")),
    "data/bluefors_enabled": _check("bluefors_check"),
    "data/bluefors_url": (lambda w: w.bluefors_edit.text().strip(), _set_text("bluefors_edit")),
}


def save(window: MainWindow, settings: QSettings) -> None:
    for key, (get, _set) in FIELDS.items():
        try:
            settings.setValue(key, get(window))
        except Exception as exc:  # never let saving block closing the app
            log.warning("Could not save setting %s: %s", key, exc)
    settings.sync()


def restore(window: MainWindow, settings: QSettings, skip: set[str] = frozenset()) -> None:
    for key, (_get, apply) in FIELDS.items():
        if key in skip or not settings.contains(key):
            continue
        try:
            apply(window, settings.value(key))
        except Exception as exc:
            log.warning("Ignoring saved setting %s=%r: %s", key, settings.value(key), exc)
