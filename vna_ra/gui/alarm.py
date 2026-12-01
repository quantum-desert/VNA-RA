"""Full-window flashing red warning shown when infinity mode is switched on."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from . import theme

#: How long the alarm flashes before it clears itself (ms). Clicking dismisses it early.
ALARM_DURATION_MS = 3500
#: Time between flashes (ms).
BLINK_MS = 220


class AlarmOverlay(QWidget):
    """A red, blinking overlay that covers its parent window for a few seconds."""

    def __init__(self, parent: QWidget, duration_ms: int = ALARM_DURATION_MS,
                 blink_ms: int = BLINK_MS):
        super().__init__(parent)
        self.duration_ms = duration_ms
        self.headline = ""
        self.details = ""
        self._bright = True
        self.setAttribute(Qt.WA_NoSystemBackground)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("Click to dismiss")
        self._blink = QTimer(self, interval=blink_ms, timeout=self._toggle)
        self._end = QTimer(self, singleShot=True, timeout=self.dismiss)
        parent.installEventFilter(self)
        self.hide()

    # ------------------------------------------------------------------ API
    def trigger(self, headline: str, details: str) -> None:
        self.headline, self.details = headline, details
        self._bright = True
        self.setGeometry(self.parentWidget().rect())
        self.raise_()
        self.show()
        self._blink.start()
        self._end.start(self.duration_ms)
        self.update()

    def dismiss(self) -> None:
        self._blink.stop()
        self._end.stop()
        self.hide()

    @property
    def active(self) -> bool:
        return self.isVisible()

    # ------------------------------------------------------------------ Qt
    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802
        if obj is self.parentWidget() and event.type() == QEvent.Resize:
            self.setGeometry(self.parentWidget().rect())
        return False

    def mousePressEvent(self, event) -> None:  # noqa: N802
        self.dismiss()

    def _toggle(self) -> None:
        self._bright = not self._bright
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = self.rect()
        bg = QColor("#d10000" if self._bright else "#3a0000")
        bg.setAlpha(235 if self._bright else 215)
        p.fillRect(r, bg)

        # Hazard stripes along the top and bottom edges.
        stripe = 34
        p.save()
        p.setPen(Qt.NoPen)
        for y in (0, r.height() - stripe):
            p.setClipRect(0, y, r.width(), stripe)
            p.fillRect(0, y, r.width(), stripe, QColor("#111111"))
            p.setBrush(QColor(theme.AMBER if self._bright else "#7a4a00"))
            for x in range(-stripe, r.width() + stripe, 2 * stripe):
                p.drawPolygon(QPolygonF([QPointF(x, y), QPointF(x + stripe, y),
                                         QPointF(x + 2 * stripe, y + stripe),
                                         QPointF(x + stripe, y + stripe)]))
        p.restore()

        fg = QColor("#ffffff" if self._bright else "#ff4d4d")
        body = r.adjusted(60, stripe + 30, -60, -stripe - 30)

        p.setPen(QPen(fg))
        f = QFont(self.font())
        f.setBold(True)
        f.setPointSize(max(28, min(64, r.width() // 22)))
        p.setFont(f)
        top = QRectF(body.x(), body.y(), body.width(), body.height() * 0.45)
        p.drawText(top, Qt.AlignHCenter | Qt.AlignBottom | Qt.TextWordWrap,
                   "⚠  " + self.headline + "  ⚠")

        f.setPointSize(max(13, min(22, r.width() // 70)))
        f.setBold(False)
        p.setFont(f)
        p.setPen(QPen(QColor("#ffffff")))
        rest = QRectF(body.x(), top.bottom() + 24, body.width(), body.bottom() - top.bottom() - 24)
        p.drawText(rest, Qt.AlignHCenter | Qt.AlignTop | Qt.TextWordWrap, self.details)
        p.end()
