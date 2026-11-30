"""The Tablet check panel (BUILD_PLAN_PAINT 0.2, P0.1): live pressure, tilt, speed, eraser end and keys, and a
plain-words diagnosis when pressure is not arriving. Draw in its test box or on the canvas; both feed it."""
from __future__ import annotations

import math
import sys
import time

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPointingDevice
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout, QWidget

from ...engine.paint.curves import calibrated, pressure_range
from ...engine.paint.tablet import PenStats, PressureWatch, diagnose, tilt_angle
from .. import theme as T

COL = {"ok": T.GREEN, "warn": T.AMBER, "bad": T.RED}


class _Pad(QWidget):
    """A small test area that draws what the pen does: line width follows pressure."""

    def __init__(self, owner):
        super().__init__()
        self.owner = owner
        self.setAttribute(Qt.WidgetAttribute.WA_TabletTracking, True)
        self.setMinimumHeight(170)
        self.trail: list = []

    def tabletEvent(self, e):
        e.accept()
        eraser = e.pointerType() == QPointingDevice.PointerType.Eraser
        info = {"kind": "tablet", "pressure": e.pressure(), "tilt_x": e.xTilt(), "tilt_y": e.yTilt(),
                "rotation": e.rotation(), "eraser": eraser, "t": e.timestamp() / 1000.0,
                "device": e.device().name() if e.device() else "", "x": e.position().x(), "y": e.position().y()}
        self.owner.seen(info)
        if e.type() == e.Type.TabletPress:
            self.trail.append([])
        if e.type() != e.Type.TabletRelease and e.pressure() > 0 and self.trail:
            self.trail[-1].append((e.position(), e.pressure()))
            self.trail = self.trail[-20:]
            self.update()

    def mousePressEvent(self, e):
        self.owner.seen({"kind": "mouse"})

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("#f4f1ea"))
        p.setPen(QColor("#9a9a9a"))
        if not self.trail:
            p.drawText(self.rect().adjusted(8, 8, -8, -8),             # wraps in a narrow panel (W1)
                       int(Qt.AlignmentFlag.AlignCenter) | int(Qt.TextFlag.TextWordWrap),
                       "Draw here with the pen: press lightly, then hard.\nTurn the pen over to test an eraser end.")
        for stroke in self.trail:
            for (a, pa), (b, pb) in zip(stroke, stroke[1:]):
                p.setPen(QPen(QColor(30, 40, 70), 1 + 14 * (pa + pb) / 2, Qt.PenStyle.SolidLine,
                              Qt.PenCapStyle.RoundCap))
                p.drawLine(a, b)
        p.end()


class _Graph(QWidget):
    """Pressure over the last few seconds."""

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(70)
        self.vals: list = []

    def add(self, t, p):
        self.vals = (self.vals + [(t, p)])[-600:]
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = self.rect()
        p.fillRect(r, QColor(T.PANEL))
        p.setPen(QColor(T.LINE))
        p.drawRect(r.adjusted(0, 0, -1, -1))
        if len(self.vals) > 1:
            t1 = self.vals[-1][0]
            path = QPainterPath()
            for i, (t, v) in enumerate(self.vals):
                x = r.width() - (t1 - t) / 5.0 * r.width()
                y = r.height() - 4 - v * (r.height() - 8)
                (path.moveTo if i == 0 else path.lineTo)(QPointF(x, y))
            p.setPen(QPen(QColor(T.CYAN), 1.5))
            p.drawPath(path)
        p.setPen(QColor(T.DIM))
        p.drawText(r.adjusted(6, 4, 0, 0), Qt.AlignmentFlag.AlignTop, "pressure, last 5 s")
        p.end()


class _Bar(QWidget):
    def __init__(self, colour):
        super().__init__()
        self.v, self.colour = 0.0, colour
        self.setFixedHeight(14)

    def set(self, v):
        self.v = max(0.0, min(1.0, v))
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        r = self.rect()
        p.fillRect(r, QColor(T.PANEL))
        p.fillRect(QRectF(0, 0, r.width() * self.v, r.height()), QColor(self.colour))
        p.end()


class PressureMeter(QWidget):
    """The pressure bar in the canvas's bottom-left corner: anyone painting can see at a glance that the pen's
    pressure is making the trip. Cyan bar and a percentage while pressure arrives (measured); amber when the pen
    is seen but every press carries the same value; grey for a mouse or before anything has arrived. A thin mark
    keeps the hardest press of the stroke. It sits on top of the canvas, lets every click and pen event through,
    and redraws itself at most 30 times a second, apart from the painting."""
    W, H = 250, 26

    def __init__(self, canvas: QWidget):
        super().__init__(canvas)
        self.watch = PressureWatch()
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self.setFixedSize(self.W, self.H)
        self._dirty = True
        self._timer = QTimer(self, interval=33, timeout=self._tick)
        self._timer.start()
        canvas.installEventFilter(self)
        self._place()
        self.raise_()

    def eventFilter(self, obj, ev):
        if obj is self.parent() and ev.type() == QEvent.Type.Resize:
            self._place()
        return False

    def _place(self):
        par = self.parent()
        if par is not None:
            self.move(10, max(0, par.height() - self.H - 10))

    def seen(self, info: dict):
        """Every sample from the canvas or the Tablet check's test box."""
        if info.get("kind") == "tablet":
            self.watch.tablet(info.get("pressure", 0.0))
        else:
            self.watch.mouse()
        self._dirty = True

    def reset(self):
        self.watch = PressureWatch()
        self._dirty = True

    def _tick(self):
        if self._dirty and self.isVisible():
            self._dirty = False
            self.update()

    def paintEvent(self, _):
        kind, v, text = self.watch.state()
        col = {"ok": T.CYAN, "flat": T.AMBER}.get(kind, T.DIM)
        p = QPainter(self)
        r = QRectF(self.rect())
        p.fillRect(r, QColor(T.PANEL))
        p.setPen(QColor(T.LINE))
        p.drawRect(r.adjusted(0, 0, -1, -1))
        inner = r.adjusted(2, 2, -2, -2)
        if kind in ("ok", "flat") and v > 0:
            fill = QColor(col)
            fill.setAlpha(150)
            p.fillRect(QRectF(inner.left(), inner.top(), inner.width() * v, inner.height()), fill)
        if kind == "ok" and self.watch.peak > 0:
            x = inner.left() + inner.width() * self.watch.peak
            p.setPen(QPen(QColor(T.TEXT), 2))
            p.drawLine(QPointF(x, inner.top()), QPointF(x, inner.bottom()))
        p.setPen(QColor(T.TEXT if kind in ("ok", "flat") else T.DIM))
        fm = p.fontMetrics()
        p.drawText(inner.adjusted(6, 0, -6, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                   fm.elidedText(text, Qt.TextElideMode.ElideRight, int(inner.width() - 12)))
        p.end()


class TabletCheck(QWidget):
    def __init__(self):
        super().__init__()
        self.stats = PenStats()
        self.meter = None                  # the canvas's PressureMeter, set by the Paint page
        self.canvas = None                 # the Paint canvas, set by the Paint page (its measured delay)
        from .widgets import PanelColumn
        v = PanelColumn(self)                      # scrolls rather than squeezes in a short panel (W1)
        v.setContentsMargins(8, 8, 8, 8)
        intro = QLabel("What your pen sends to Paint, live. Draw in the box (or on the canvas).")
        intro.setWordWrap(True)
        v.addWidget(intro)
        self.pad = _Pad(self)
        v.addWidget(self.pad)
        self.p_lbl = QLabel("Pressure: -")
        v.addWidget(self.p_lbl)
        self.p_bar = _Bar(T.CYAN)
        v.addWidget(self.p_bar)
        self.graph = _Graph()
        v.addWidget(self.graph)
        self.info = QLabel("")
        self.info.setWordWrap(True)
        self.info.setTextFormat(Qt.TextFormat.RichText)
        v.addWidget(self.info)
        self.lat_lbl = QLabel("")
        self.lat_lbl.setWordWrap(True)
        self.lat_lbl.setTextFormat(Qt.TextFormat.RichText)
        v.addWidget(self.lat_lbl)
        v.addWidget(QLabel("Diagnosis"))
        self.diag = QLabel("")
        self.diag.setWordWrap(True)
        self.diag.setTextFormat(Qt.TextFormat.RichText)
        v.addWidget(self.diag)
        from .widgets import FlowLayout
        row = FlowLayout()                         # wraps in a narrow panel (W1)
        reset = QPushButton("Start again")
        reset.clicked.connect(self.reset)
        row.addWidget(reset)
        self.setup_b = QPushButton("Pen setup…")
        self.setup_b.setToolTip("Fit Paint to your hand: measure your lightest and hardest press, set how "
                                "sensitive the pen feels, and watch your own strokes change")
        row.addWidget(self.setup_b)                # the Paint page connects it
        row.addStretch(1)
        v.addLayout(row)
        v.addStretch(1)
        self._last = None
        self._live = None
        self._timer = QTimer(self, interval=400, timeout=self._update_diag)
        self._timer.start()
        self._live_timer = QTimer(self, interval=50, timeout=self._show_live)
        self._live_timer.start()
        self._update_diag()

    def reset(self):
        self.stats = PenStats()
        if self.meter is not None:
            self.meter.reset()
        self.pad.trail.clear()
        self.pad.update()
        self.graph.vals.clear()
        self._update_diag()

    def seen(self, info: dict):
        if self.meter is not None:
            self.meter.seen(info)
        if info.get("kind") == "mouse":
            if not self.stats.tablet_events:
                self.stats.add_mouse()
            return
        st = self.stats
        st.add_tablet(info["pressure"], info["tilt_x"], info["tilt_y"], info["t"], info["eraser"],
                      info.get("device", ""), info.get("rotation", 0.0))
        speed = 0.0
        if self._last and info["t"] > self._last["t"]:
            speed = math.hypot(info["x"] - self._last["x"], info["y"] - self._last["y"]) / (info["t"] - self._last["t"])
        self._last = info
        self.graph.vals = (self.graph.vals + [(info["t"], info["pressure"])])[-600:]
        self._live = (info, speed)                 # shown by _show_live, at most 20 times a second and only
                                                   # while this tab is in view: never in the way of a stroke

    def _show_live(self, force: bool = False):
        if not (force or self.isVisible()):
            return
        self._show_latency()
        if self._live is None:
            return
        (info, speed), self._live = self._live, None
        st = self.stats
        self.p_lbl.setText(f"Pressure: {info['pressure']:.3f}")
        self.p_bar.set(info["pressure"])
        self.graph.update()
        lean, direction = tilt_angle(info["tilt_x"], info["tilt_y"])
        self.info.setText(
            f"Tilt: x {info['tilt_x']:.0f}°, y {info['tilt_y']:.0f}° (lean {lean:.0f}°)<br>"
            f"Speed: {speed:.0f} px/s &nbsp; Rotation: {info.get('rotation', 0):.0f}°<br>"
            f"End: <b>{'eraser' if info['eraser'] else 'pen tip'}</b><br>"
            f"Device: {st.device or 'not named by the system'}")

    def _show_latency(self):
        """Paint's own delay: from a pen sample arriving to its paint being on the screen (measured, so cyan).
        It does not include the tablet, the system or the monitor."""
        lat = list(getattr(self.canvas, "latency", ())) if self.canvas is not None else []
        if not lat:
            self.lat_lbl.setText("Paint's delay, pen to screen: draw on the canvas to measure it.")
            return
        recent = sorted(lat[-200:])
        typical, worst = recent[len(recent) // 2], recent[-1]
        peak = getattr(self.canvas, "queue_peak", 0)
        ok = worst <= 33
        self.lat_lbl.setText(
            f"<span style='color:{T.CYAN if ok else T.AMBER}'>Paint's delay, pen to screen: typical "
            f"{typical:.0f} ms, worst {worst:.0f} ms</span> (most pen reports painted in one frame: {peak}). "
            + ("" if ok else "Over 33 ms the stroke trails the pen: a smaller brush or canvas helps, and tell "
                             "us these numbers."))

    def key(self, name: str):
        self.stats.add_key(name)

    def _update_diag(self):
        plat = "linux" if sys.platform.startswith("linux") else ("windows" if sys.platform == "win32" else sys.platform)
        lines = diagnose(self.stats, plat)
        self._show_live(force=True)
        self.diag.setText("<br>".join(f"<span style='color:{COL[lv]}'>●</span> {txt}" for lv, txt in lines))


def now() -> float:
    return time.perf_counter()


class _SetupPad(QWidget):
    """The pen setup's test box. It keeps what the pen really sent, so every stroke already drawn is redrawn when
    the setting changes: the painter sees the difference on their own strokes."""

    def __init__(self, owner):
        super().__init__()
        self.owner = owner
        self.setAttribute(Qt.WidgetAttribute.WA_TabletTracking, True)
        self.setMinimumSize(420, 200)
        self.trail: list = []                      # strokes of (position, pressure as the pen sent it)

    def tabletEvent(self, e):
        e.accept()
        raw = float(e.pressure())
        if e.type() == e.Type.TabletPress:
            self.trail.append([])
            self.trail = self.trail[-30:]
        if e.type() == e.Type.TabletRelease:
            self.owner.pen(0.0)
            return
        if raw > 0 and self.trail:
            self.trail[-1].append((e.position(), raw))
        self.owner.pen(raw)
        self.update()

    def mousePressEvent(self, e):
        self.owner.mouse()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("#f4f1ea"))
        if not any(self.trail):
            p.setPen(QColor("#9a9a9a"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                       "Draw here with the pen: light strokes, then hard ones.\n"
                       "Then move Sensitivity and watch these strokes change.")
        curve = self.owner.curve()
        for stroke in self.trail:
            for (a, pa), (b, pb) in zip(stroke, stroke[1:]):
                v = float(curve((pa + pb) / 2))
                if v <= 0:
                    continue                       # under the lightest touch: no mark, as on the canvas
                p.setPen(QPen(QColor(30, 40, 70), 0.6 + 18 * v, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.drawLine(a, b)
        p.end()


class PenSetup(QDialog):
    """Pen setup (Bill, 2026-11-29): fit Paint to the painter's hand and show what each change does.

    Measure my hand reads a few light and a few hard strokes and sets the lightest touch and the hardest press
    (engine/paint/curves.pressure_range); Sensitivity bends what lies between (curves.calibrated). Two bars show
    what the pen sends and what Paint uses; the strokes in the box are redrawn with every change. The result is
    the pen's pressure curve for every brush (the same one as in the Brush tab), kept in the settings."""

    def __init__(self, page):
        super().__init__(page)
        from .widgets import CurveBox
        self.page = page
        self.setWindowTitle("Pen setup")
        cal = page.settings.get("paint_pen_cal") or {}
        self.lo, self.hi = float(cal.get("lo", 0.0)), float(cal.get("hi", 1.0))
        self.sens = float(cal.get("sens", 0.0))
        self.measuring = False
        self.samples: list = []
        v = QVBoxLayout(self)
        self.pad = _SetupPad(self)
        v.addWidget(self.pad, 1)
        bars = QHBoxLayout()
        col1, col2 = QVBoxLayout(), QVBoxLayout()
        self.raw_lbl, self.out_lbl = QLabel("The pen sends: -"), QLabel("Paint uses: -")
        self.raw_bar, self.out_bar = _Bar(T.DIM), _Bar(T.CYAN)
        col1.addWidget(self.raw_lbl)
        col1.addWidget(self.raw_bar)
        col2.addWidget(self.out_lbl)
        col2.addWidget(self.out_bar)
        bars.addLayout(col1)
        bars.addLayout(col2)
        v.addLayout(bars)
        mrow = QHBoxLayout()
        self.measure_b = QPushButton("Measure my hand")
        self.measure_b.setToolTip("Draw a few strokes as lightly as you can, then a few as hard as is comfortable, "
                                  "and press Done: Paint sets the lightest touch and the hardest press from them")
        self.measure_b.clicked.connect(self.toggle_measure)
        mrow.addWidget(self.measure_b)
        self.range_lbl = QLabel("")
        self.range_lbl.setWordWrap(True)
        mrow.addWidget(self.range_lbl, 1)
        v.addLayout(mrow)
        srow = QHBoxLayout()
        srow.addWidget(QLabel("Firmer"))
        self.sens_s = QSlider(Qt.Orientation.Horizontal)
        self.sens_s.setRange(-100, 100)
        self.sens_s.setValue(int(round(self.sens * 100)))
        self.sens_s.setToolTip("Sensitivity. Softer: a light press already gives a lot (light hands). Firmer: it "
                               "takes a firm press (heavy hands, fine control of thin lines)")
        self.sens_s.valueChanged.connect(self._sens_moved)
        srow.addWidget(self.sens_s, 1)
        srow.addWidget(QLabel("Softer"))
        v.addLayout(srow)
        self.curve_box = CurveBox(page.canvas.pen_curve)
        self.curve_box.setToolTip("The curve these settings make. Drag its points for a curve of your own.")
        self.curve_box.curve_changed.connect(self._hand_edited)
        v.addWidget(self.curve_box)
        brow = QHBoxLayout()
        clear = QPushButton("Clear the strokes")
        clear.clicked.connect(self.clear)
        back = QPushButton("Back to how the pen came")
        back.setToolTip("Straight through: what the pen sends is what Paint uses")
        back.clicked.connect(self.reset)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        for b in (clear, back):
            brow.addWidget(b)
        brow.addStretch(1)
        brow.addWidget(close)
        v.addLayout(brow)
        self._range_text()

    # ---- what the pad and the bars read
    def curve(self):
        return self.page.canvas.pen_curve

    def pen(self, raw: float):
        out = float(self.curve()(raw)) if raw > 0 else 0.0
        self.raw_lbl.setText(f"The pen sends: {raw * 100:.0f} %")
        self.out_lbl.setText(f"Paint uses: {out * 100:.0f} %")
        self.raw_bar.set(raw)
        self.out_bar.set(out)
        self.curve_box.live = raw if raw > 0 else None
        self.curve_box.update()
        if self.measuring and raw > 0:
            self.samples.append(raw)
        meter = getattr(self.page, "pressure_meter", None)
        if meter is not None:
            meter.seen({"kind": "tablet", "pressure": raw})

    def mouse(self):
        self.range_lbl.setText("That was a mouse (or the pen acting as one): no pressure arrives. The Tablet check "
                               "tab says what to do.")
        self.range_lbl.setStyleSheet(f"color:{T.AMBER}")

    # ---- settings
    def _range_text(self, note: str = ""):
        self.range_lbl.setStyleSheet(f"color:{T.CYAN}" if (self.lo > 0 or self.hi < 1) else f"color:{T.DIM}")
        self.range_lbl.setText(note or (f"Lightest touch {self.lo * 100:.0f} %, hardest press {self.hi * 100:.0f} % "
                                        "(measured from your strokes)" if (self.lo > 0 or self.hi < 1) else
                                        "Using the pen's whole range. Measure my hand fits it to yours."))

    def _apply(self):
        c = calibrated(self.lo, self.hi, self.sens)
        self.curve_box.set_curve(c)
        self.page.settings.set("paint_pen_cal", {"lo": self.lo, "hi": self.hi, "sens": self.sens})
        self.page.set_pen_curve(c)
        self.pad.update()

    def _sens_moved(self, val):
        self.sens = val / 100.0
        self._apply()

    def _hand_edited(self, curve):
        self.page.set_pen_curve(curve)                       # a curve of their own: kept as it is
        self.pad.update()

    def toggle_measure(self):
        if not self.measuring:
            self.measuring, self.samples = True, []
            self.measure_b.setText("Done")
            self._range_text("Measuring: draw a few strokes as lightly as you can, then a few as hard as is "
                             "comfortable. Then press Done.")
            return
        self.measuring = False
        self.measure_b.setText("Measure my hand")
        got = pressure_range(self.samples)
        if got is None:
            self._range_text("Not enough to go on: draw several light strokes and several hard ones, then press "
                             "Done. Nothing was changed.")
            self.range_lbl.setStyleSheet(f"color:{T.AMBER}")
            return
        self.lo, self.hi = got
        self._apply()
        self._range_text()

    def clear(self):
        self.pad.trail.clear()
        self.pad.update()

    def reset(self):
        self.lo, self.hi, self.sens = 0.0, 1.0, 0.0
        self.sens_s.blockSignals(True)
        self.sens_s.setValue(0)
        self.sens_s.blockSignals(False)
        self._apply()
        self._range_text()
