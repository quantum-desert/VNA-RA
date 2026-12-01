"""Runs a :class:`SweepController` on a background thread.

Instrument I/O (especially the 60 s ASCII trace transfer) would freeze the
window if it ran on the GUI thread, so the state machine is ticked from a
worker ``QObject`` living in its own ``QThread``. Controller callbacks are
re-emitted as Qt signals, which Qt delivers to the GUI thread.
"""

from __future__ import annotations

import threading

from PySide6.QtCore import QObject, Signal, Slot

from .. import config
from ..controller import ControllerListener, RunStatus, SavedSweep, State, SweepController


class SweepWorker(QObject, ControllerListener):
    state_changed = Signal(str)
    status_changed = Signal(object)  # RunStatus
    message = Signal(list)
    sweeping_changed = Signal(bool)
    saving_changed = Signal(bool)
    sweep_saved = Signal(object)  # SavedSweep
    error = Signal(str)
    run_finished = Signal(bool, str)
    done = Signal()

    def __init__(self, controller: SweepController, period_s: float = config.FSM_PERIOD_S):
        QObject.__init__(self)
        self.controller = controller
        self.controller.listener = self
        self.period_s = period_s
        self._stop = threading.Event()

    # Called from the GUI thread.
    def request_stop(self) -> None:
        self._stop.set()

    @Slot()
    def run(self) -> None:
        try:
            self.controller.start()
            while self.controller.is_running:
                if self._stop.is_set():
                    self.controller.stop("Stopped by user")
                    break
                state = self.controller.tick()
                # Waiting for the sweep: pause between polls. Other states advance immediately.
                if state is State.WAIT_SWEEP_DONE:
                    self._stop.wait(self.period_s)
        except Exception as exc:  # controller.start() failures (e.g. cannot create folder)
            self.error.emit(f"{type(exc).__name__}: {exc}")
            self.run_finished.emit(False, f"Error: {exc}")
        finally:
            self.done.emit()

    # ControllerListener -> Qt signals (emitted from the worker thread).
    def on_state(self, state: State) -> None:
        self.state_changed.emit(state.value)

    def on_status(self, status: RunStatus) -> None:
        self.status_changed.emit(status)

    def on_message(self, lines: list[str]) -> None:
        self.message.emit(lines)

    def on_sweeping(self, active: bool) -> None:
        self.sweeping_changed.emit(active)

    def on_saving(self, active: bool) -> None:
        self.saving_changed.emit(active)

    def on_sweep_saved(self, result: SavedSweep) -> None:
        self.sweep_saved.emit(result)

    def on_finished(self, completed: bool, reason: str) -> None:
        self.run_finished.emit(completed, reason)

    def on_error(self, message: str) -> None:
        self.error.emit(message)
