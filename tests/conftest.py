from __future__ import annotations

import os
from datetime import datetime, timedelta

import pytest

# Run Qt without a display (CI, remote sessions). Must be set before Qt is imported.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from vna_ra.instrument import ZNB  # noqa: E402
from vna_ra.simulator import SimulatedZNB  # noqa: E402


class FakeClock:
    """Manually advanced monotonic clock."""

    def __init__(self, start: float = 1000.0):
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


class FakeWallClock:
    """``datetime.now`` replacement that ticks 1 ms per call (unique filenames)."""

    def __init__(self, start: datetime = datetime(2026, 12, 1, 10, 43, 12, 345000)):
        self.t = start

    def __call__(self) -> datetime:
        now = self.t
        self.t += timedelta(milliseconds=1)
        return now


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def wallclock() -> FakeWallClock:
    return FakeWallClock()


@pytest.fixture
def sim(clock) -> SimulatedZNB:
    """Simulator whose sweeps take 1 s of fake-clock time."""
    return SimulatedZNB(max_sweep_time_s=1.0, seed=0, clock=clock)


@pytest.fixture
def vna(sim) -> ZNB:
    return ZNB(sim)
