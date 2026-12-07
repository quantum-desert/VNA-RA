"""PNG files of UHF traces, drawn offscreen (the stand-alone app's "Plots during sweep").

Light background, amplitude above phase against frequency, forward solid and backward
dashed, with the original's header line as the title. Drawn with pyqtgraph on a widget
that is never shown, so it needs no extra package; use it from the GUI thread only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyqtgraph as pg
from pyqtgraph.exporters import ImageExporter

from ..zurich.engine import PowerTrace
from ..zurich.units import FREQ_UNITS

FORWARD_COLOR = "#1f77b4"
BACKWARD_COLOR = "#ff7f0e"
AMP_LABELS = {"Linear": "Amplitude (V)", "Log": "Amplitude (V)", "dB": "Amplitude (dB V)"}


def amp_values(amp, mode: str) -> np.ndarray:
    """Amplitude as plotted: linear, positive-only for a log axis, or 20·log10 for dB."""
    a = np.asarray(amp, dtype=float)
    if mode == "dB":
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(a > 0, 20 * np.log10(a), np.nan)
    if mode == "Log":
        return np.where(a > 0, a, np.nan)
    return a


class TracePngRenderer:
    """Reusable offscreen figure: :meth:`render` draws one trace and writes the PNG."""

    def __init__(self, width: int = 1400, height: int = 960):
        self.widget = pg.GraphicsLayoutWidget()
        self.width = width
        self.widget.resize(width, height)
        self.widget.setBackground("w")
        self.title = self.widget.addLabel("", row=0, col=0, color="#111111", size="11pt")
        self.amp = self.widget.addPlot(row=1, col=0)
        self.phase = self.widget.addPlot(row=2, col=0)
        self.phase.setXLink(self.amp)
        for plot in (self.amp, self.phase):
            plot.showGrid(x=True, y=True, alpha=0.3)
            for name in ("left", "bottom"):
                axis = plot.getAxis(name)
                axis.setPen(pg.mkPen("#333333"))
                axis.setTextPen(pg.mkPen("#111111"))
                axis.enableAutoSIPrefix(False)
        self.phase.setLabel("left", "Phase (deg)", color="#111111")
        self.legend = self.amp.addLegend(offset=(-10, 10), labelTextColor="#111111",
                                         brush=pg.mkBrush(255, 255, 255, 220),
                                         pen=pg.mkPen("#999999"))

    def render(self, path: Path | str, title: str, trace: PowerTrace, freq_unit: str = "MHz",
               amp_mode: str = "Linear") -> Path:
        path = Path(path)
        self.amp.clear()
        self.phase.clear()
        self.legend.clear()
        self.title.setText(title)
        scale = FREQ_UNITS.get(freq_unit, 1e6)
        self.amp.setLogMode(y=amp_mode == "Log")
        self.amp.setLabel("left", AMP_LABELS.get(amp_mode, "Amplitude (V)"), color="#111111")
        self.phase.setLabel("bottom", f"Frequency ({freq_unit})", color="#111111")
        x = np.asarray(trace.freq_hz, dtype=float) / scale
        for amp, phase, color, style, name in (
                (trace.fwd_amp, trace.fwd_phase, FORWARD_COLOR, pg.QtCore.Qt.SolidLine, "Forward"),
                (trace.bwd_amp, trace.bwd_phase, BACKWARD_COLOR, pg.QtCore.Qt.DashLine, "Backward")):
            if amp is None:
                continue
            pen = pg.mkPen(color, width=1.6, style=style)
            self.amp.plot(x, amp_values(amp, amp_mode), pen=pen, name=name, connect="finite")
            self.phase.plot(x, np.asarray(phase, dtype=float), pen=pen, connect="finite")
        for plot in (self.amp, self.phase):
            plot.enableAutoRange()
        path.parent.mkdir(parents=True, exist_ok=True)
        exporter = ImageExporter(self.widget.ci)
        exporter.parameters()["width"] = self.width  # never shown: size the image explicitly
        exporter.export(str(path))
        return path
