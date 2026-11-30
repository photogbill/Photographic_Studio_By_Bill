"""Paint's small widgets: the colour pickers (HSV wheel with a square, HSV triangle, wide-gamut OKLCH), the swatch
grid and the pressure-curve box. Every picker has ``set_rgb(rgb)``, ``rgb()`` and emits ``colour_changed((r, g, b))``.

Pickers, each with what it is best for and weak at (plan 23.1):
- Wheel and square: quick hue, then saturation across and value down. Weak at: even lightness steps.
- Triangle (as Krita and MyPaint): tints, shades and tones of one hue are straight lines to the white and black
  corners. Weak at: picking an exact saturation.
- Wide gamut (OKLCH): lightness, chroma and hue in even steps to the eye, with the edges of sRGB (what the canvas
  holds) and Display P3 drawn. Weak at: the canvas is sRGB, so colours past the sRGB edge are brought in at the same
  lightness and hue."""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QConicalGradient, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QLabel, QLayout, QMenu, QPushButton, QScrollArea,
                               QSizePolicy, QSlider, QToolButton, QVBoxLayout, QWidget)

import numpy as np

from ...engine.paint.colour import (hsv_to_rgb, in_gamut, linear_to_srgb, max_chroma, oklab_to_linear_srgb,
                                    oklch_to_oklab, oklch_to_srgb, rgb_to_hsv, srgb_to_oklch, sv_to_triangle,
                                    to_hex, triangle_corners, triangle_to_sv)
from ...engine.paint.curves import Curve
from .. import theme as T


class _Square:
    """Mixed into the pickers and the curve box: at least ``MIN`` px, as tall as wide up to ``CAP`` px, so the
    picker grows and shrinks with the panel's width and never with the labels under it (BUILD_PLAN_PAINT_WORKSPACE
    W1: a wheel that shrank when recent colours filled in must not come back)."""
    MIN, CAP = 150, 320

    def _square_policy(self):
        pol = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        pol.setHeightForWidth(True)
        self.setSizePolicy(pol)
        self.setMinimumSize(self.MIN, self.MIN)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, w):
        return max(self.MIN, min(int(w), self.CAP))

    def sizeHint(self):
        return QSize(self.CAP, self.CAP)

    def minimumSizeHint(self):
        return QSize(self.MIN, self.MIN)


class ColourWheel(_Square, QWidget):
    """Hue on the ring, saturation across and value down the square. Emits colour_changed((r, g, b))."""
    colour_changed = Signal(tuple)

    def __init__(self):
        super().__init__()
        self._square_policy()
        self.h, self.s, self.v = 0.6, 0.7, 0.4
        self._drag = None

    def set_rgb(self, rgb):
        h, s, v = rgb_to_hsv(*rgb[:3])
        if s > 0.001 and v > 0.001:
            self.h = h
        if v > 0.001:
            self.s = s
        self.v = v
        self.update()

    def rgb(self):
        return hsv_to_rgb(self.h, self.s, self.v)

    def _geo(self):
        side = min(self.width(), self.height())
        c = QPointF(self.width() / 2, self.height() / 2)
        ro = side / 2 - 2
        ri = ro * 0.82
        sq = ri * 1.3
        return c, ro, ri, QRectF(c.x() - sq / 2, c.y() - sq / 2, sq, sq)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        c, ro, ri, sq = self._geo()
        g = QConicalGradient(c, 0)
        for i in range(13):
            r, gg, b = hsv_to_rgb(i / 12, 1, 1)
            g.setColorAt(i / 12, QColor.fromRgbF(r, gg, b))
        ring = QPainterPath()
        ring.addEllipse(c, ro, ro)
        inner = QPainterPath()
        inner.addEllipse(c, ri, ri)
        p.fillPath(ring.subtracted(inner), g)
        r, gg, b = hsv_to_rgb(self.h, 1, 1)
        lg = QLinearGradient(sq.topLeft(), sq.topRight())
        lg.setColorAt(0, QColor(255, 255, 255))
        lg.setColorAt(1, QColor.fromRgbF(r, gg, b))
        p.fillRect(sq, lg)
        dg = QLinearGradient(sq.topLeft(), sq.bottomLeft())
        dg.setColorAt(0, QColor(0, 0, 0, 0))
        dg.setColorAt(1, QColor(0, 0, 0, 255))
        p.fillRect(sq, dg)
        a = math.radians(self.h * 360)
        rm = (ro + ri) / 2
        hp = QPointF(c.x() + rm * math.cos(a), c.y() - rm * math.sin(a))
        p.setPen(QPen(QColor("white"), 2))
        p.drawEllipse(hp, 5, 5)
        sp = QPointF(sq.left() + self.s * sq.width(), sq.top() + (1 - self.v) * sq.height())
        p.setPen(QPen(QColor("white" if self.v < 0.6 else "black"), 2))
        p.drawEllipse(sp, 5, 5)
        p.end()

    def mousePressEvent(self, e):
        c, ro, ri, sq = self._geo()
        pt = e.position()
        d = math.hypot(pt.x() - c.x(), pt.y() - c.y())
        self._drag = "ring" if ri - 4 <= d <= ro + 4 else ("square" if sq.adjusted(-6, -6, 6, 6).contains(pt) else None)
        self._move(pt)

    def mouseMoveEvent(self, e):
        self._move(e.position())

    def mouseReleaseEvent(self, e):
        self._drag = None

    def tabletEvent(self, e):
        e.ignore()                     # let the pen act as a mouse here

    def _move(self, pt):
        c, ro, ri, sq = self._geo()
        if self._drag == "ring":
            self.h = (math.degrees(math.atan2(c.y() - pt.y(), pt.x() - c.x())) % 360) / 360
        elif self._drag == "square":
            self.s = min(1, max(0, (pt.x() - sq.left()) / sq.width()))
            self.v = min(1, max(0, 1 - (pt.y() - sq.top()) / sq.height()))
        else:
            return
        self.update()
        self.colour_changed.emit(self.rgb())


class TrianglePicker(ColourWheel):
    """Hue on the ring, an HSV triangle inside: the pure hue, white and black at its corners."""

    def _tri(self):
        c, ro, ri, _ = self._geo()
        return triangle_corners(c.x(), c.y(), ri - 3, self.h)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        c, ro, ri, _ = self._geo()
        g = QConicalGradient(c, 0)
        for i in range(13):
            r, gg, b = hsv_to_rgb(i / 12, 1, 1)
            g.setColorAt(i / 12, QColor.fromRgbF(r, gg, b))
        ring = QPainterPath()
        ring.addEllipse(c, ro, ro)
        inner = QPainterPath()
        inner.addEllipse(c, ri, ri)
        p.fillPath(ring.subtracted(inner), g)
        (hx, hy), (wx, wy), (bx, by) = tri = self._tri()
        poly = QPolygonF([QPointF(hx, hy), QPointF(wx, wy), QPointF(bx, by)])
        path = QPainterPath()
        path.addPolygon(poly)
        path.closeSubpath()
        r, gg, b = hsv_to_rgb(self.h, 1, 1)
        g1 = QLinearGradient(QPointF(wx, wy), QPointF(hx, hy))     # white -> hue along the top edge
        g1.setColorAt(0, QColor(255, 255, 255))
        g1.setColorAt(1, QColor.fromRgbF(r, gg, b))
        p.fillPath(path, g1)
        mx, my = (hx + wx) / 2, (hy + wy) / 2                      # darken towards the black corner
        g2 = QLinearGradient(QPointF(mx, my), QPointF(bx, by))
        g2.setColorAt(0, QColor(0, 0, 0, 0))
        g2.setColorAt(1, QColor(0, 0, 0, 255))
        p.fillPath(path, g2)
        a = math.radians(self.h * 360)
        rm = (ro + ri) / 2
        p.setPen(QPen(QColor("white"), 2))
        p.drawEllipse(QPointF(c.x() + rm * math.cos(a), c.y() - rm * math.sin(a)), 5, 5)
        x, y = sv_to_triangle(self.s, self.v, tri)
        p.setPen(QPen(QColor("white" if self.v < 0.6 else "black"), 2))
        p.drawEllipse(QPointF(x, y), 5, 5)
        p.end()

    def mousePressEvent(self, e):
        c, ro, ri, _ = self._geo()
        pt = e.position()
        d = math.hypot(pt.x() - c.x(), pt.y() - c.y())
        self._drag = "ring" if ri - 4 <= d <= ro + 4 else ("tri" if d < ri - 2 else None)
        self._move(pt)

    def _move(self, pt):
        c, ro, ri, _ = self._geo()
        if self._drag == "ring":
            self.h = (math.degrees(math.atan2(c.y() - pt.y(), pt.x() - c.x())) % 360) / 360
        elif self._drag == "tri":
            self.s, self.v = triangle_to_sv(pt.x(), pt.y(), self._tri())
        else:
            return
        self.update()
        self.colour_changed.emit(self.rgb())


class GamutPicker(_Square, QWidget):
    """OKLCH: a hue strip at the bottom, lightness up and chroma across above it. The cyan line is the edge of sRGB
    (what the canvas holds), the violet one the edge of Display P3; past the cyan line the colour shown is brought
    in to sRGB at the same lightness and hue."""
    colour_changed = Signal(tuple)
    C_MAX = 0.37

    def __init__(self):
        super().__init__()
        self._square_policy()
        self.L, self.C, self.H = 0.6, 0.1, 250.0
        self._img = None
        self._img_key = None
        self._drag = None

    def set_rgb(self, rgb):
        L, C, H = srgb_to_oklch(np.asarray(rgb[:3], np.float32))
        self.L, self.C = float(L), float(C)
        if self.C > 0.005:
            self.H = float(H)
        self.update()

    def rgb(self):
        return oklch_to_srgb(self.L, self.C, self.H)

    def out_of_srgb(self) -> bool:
        return not bool(in_gamut(self.L, self.C, self.H, "srgb"))

    def _geo(self):
        w, h = self.width(), self.height()
        strip = 18
        return QRectF(4, 4, w - 8, h - strip - 14), QRectF(4, h - strip - 4, w - 8, strip)

    def _plane(self, plane):
        w, h = max(8, int(plane.width())), max(8, int(plane.height()))
        key = (round(self.H, 1), w, h)
        if self._img_key != key:
            L = np.linspace(1, 0, h)[:, None] * np.ones((1, w))
            C = np.linspace(0, self.C_MAX, w)[None, :] * np.ones((h, 1))
            lin = oklab_to_linear_srgb(oklch_to_oklab(L, C, self.H))
            ok = np.all((lin >= -1e-4) & (lin <= 1 + 1e-4), -1)
            Cm = np.minimum(C, max_chroma(L, self.H, "srgb", 12))
            rgb = np.clip(linear_to_srgb(oklab_to_linear_srgb(oklch_to_oklab(L, Cm, self.H))), 0, 1)
            rgb = np.where(ok[..., None], rgb, rgb * 0.55 + 0.12)      # outside sRGB: shown dimmed
            arr = np.ascontiguousarray((rgb * 255 + 0.5).astype(np.uint8))
            self._img = QImage(arr.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
            Ls = np.linspace(1, 0, h)
            self._edges = (max_chroma(Ls, self.H, "srgb", 14), max_chroma(Ls, self.H, "p3", 14))
            self._img_key = key
        return self._img

    def paintEvent(self, _):
        from .. import theme as T
        p = QPainter(self)
        plane, strip = self._geo()
        p.drawImage(plane, self._plane(plane))
        h = int(plane.height())
        Ls = np.linspace(1, 0, max(8, h))
        for edge, col in zip(self._edges, (T.CYAN, T.VIOLET)):
            pts = [QPointF(plane.left() + min(c, self.C_MAX) / self.C_MAX * plane.width(),
                           plane.top() + (1 - L) * plane.height()) for c, L in zip(edge, Ls)]
            p.setPen(QPen(QColor(col), 1.5))
            p.drawPolyline(QPolygonF(pts))
        g = QLinearGradient(strip.topLeft(), strip.topRight())
        for i in range(13):
            g.setColorAt(i / 12, QColor(to_hex(oklch_to_srgb(0.75, 0.12, i * 30))))
        p.fillRect(strip, g)
        p.setPen(QPen(QColor("white"), 2))
        x = strip.left() + self.H / 360 * strip.width()
        p.drawLine(QPointF(x, strip.top() - 2), QPointF(x, strip.bottom() + 2))
        cx = plane.left() + min(self.C, self.C_MAX) / self.C_MAX * plane.width()
        cy = plane.top() + (1 - self.L) * plane.height()
        p.setPen(QPen(QColor("white" if self.L < 0.6 else "black"), 2))
        p.drawEllipse(QPointF(cx, cy), 5, 5)
        p.end()

    def mousePressEvent(self, e):
        plane, strip = self._geo()
        pt = e.position()
        self._drag = "strip" if strip.adjusted(0, -6, 0, 6).contains(pt) else (
            "plane" if plane.adjusted(-6, -6, 6, 6).contains(pt) else None)
        self._move(pt)

    def mouseMoveEvent(self, e):
        self._move(e.position())

    def mouseReleaseEvent(self, e):
        self._drag = None

    def tabletEvent(self, e):
        e.ignore()

    def _move(self, pt):
        plane, strip = self._geo()
        if self._drag == "strip":
            self.H = min(360.0, max(0.0, (pt.x() - strip.left()) / strip.width() * 360)) % 360
        elif self._drag == "plane":
            self.C = min(self.C_MAX, max(0.0, (pt.x() - plane.left()) / plane.width() * self.C_MAX))
            self.L = min(1.0, max(0.0, 1 - (pt.y() - plane.top()) / plane.height()))
        else:
            return
        self.update()
        self.colour_changed.emit(self.rgb())


class SwatchGrid(QWidget):
    """A swatch set as a grid of squares. Click: use the colour. Right-click: remove it from the set."""
    picked = Signal(tuple)
    remove_requested = Signal(int)
    CELL = 22

    def __init__(self):
        super().__init__()
        self.colours: list = []
        self.names: list = []
        self.setMinimumHeight(self.CELL + 4)

    def set_colours(self, colours, names=None):
        self.colours = list(colours)
        self.names = list(names or [])
        self.updateGeometry()
        self._fit()
        self.update()

    def _cols(self):
        return max(1, (self.width() - 4) // self.CELL)

    def _fit(self):
        rows = max(1, (len(self.colours) + self._cols() - 1) // self._cols())
        self.setMinimumHeight(rows * self.CELL + 4)

    def resizeEvent(self, e):
        self._fit()
        super().resizeEvent(e)

    def _at(self, pt):
        c, r = int((pt.x() - 2) // self.CELL), int((pt.y() - 2) // self.CELL)
        i = r * self._cols() + c
        return i if 0 <= c < self._cols() and 0 <= i < len(self.colours) else None

    def paintEvent(self, _):
        p = QPainter(self)
        n = self._cols()
        for i, rgb in enumerate(self.colours):
            x, y = 2 + (i % n) * self.CELL, 2 + (i // n) * self.CELL
            p.fillRect(QRectF(x + 1, y + 1, self.CELL - 2, self.CELL - 2), QColor(to_hex(rgb)))
        p.end()

    def event(self, e):
        if e.type() == e.Type.ToolTip:
            i = self._at(QPointF(e.pos()))
            if i is not None:
                from PySide6.QtWidgets import QToolTip
                name = self.names[i] if i < len(self.names) and self.names[i] else ""
                QToolTip.showText(e.globalPos(), f"{name}  {to_hex(self.colours[i])}".strip(), self)
            return True
        return super().event(e)

    def mousePressEvent(self, e):
        i = self._at(e.position())
        if i is None:
            return
        if e.button() == Qt.MouseButton.RightButton:
            self.remove_requested.emit(i)
        else:
            self.picked.emit(tuple(self.colours[i]))

    def tabletEvent(self, e):
        e.ignore()


class CurveBox(_Square, QWidget):
    """The pressure curve: drag the points, double-click to add one, right-click a point to remove it."""
    curve_changed = Signal(object)

    def __init__(self, curve: Curve | None = None):
        super().__init__()
        self.CAP = 260
        self._square_policy()
        self.curve = curve or Curve()
        self._drag = None
        self.live = None              # the current pen pressure, shown as a marker

    def set_curve(self, c: Curve):
        self.curve = c
        self.update()

    def _r(self):
        return QRectF(8, 8, self.width() - 16, self.height() - 16)

    def _to(self, x, y):
        r = self._r()
        return QPointF(r.left() + x * r.width(), r.bottom() - y * r.height())

    def _from(self, pt):
        r = self._r()
        return min(1, max(0, (pt.x() - r.left()) / r.width())), min(1, max(0, (r.bottom() - pt.y()) / r.height()))

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = self._r()
        p.fillRect(self.rect(), QColor(T.PANEL))
        p.setPen(QPen(QColor(T.LINE), 1))
        for i in range(1, 4):
            p.drawLine(self._to(i / 4, 0), self._to(i / 4, 1))
            p.drawLine(self._to(0, i / 4), self._to(1, i / 4))
        p.drawRect(r)
        path = QPainterPath()
        for i in range(101):
            x = i / 100
            pt = self._to(x, self.curve(x))
            (path.moveTo if i == 0 else path.lineTo)(pt)
        p.setPen(QPen(QColor(T.CYAN), 2))
        p.drawPath(path)
        p.setBrush(QColor(T.TEXT))
        for x, y in self.curve.points:
            p.drawEllipse(self._to(x, y), 4, 4)
        if self.live is not None:
            p.setPen(QPen(QColor(T.AMBER), 1))
            p.drawLine(self._to(self.live, 0), self._to(self.live, 1))
        p.setPen(QColor(T.DIM))
        p.drawText(r.adjusted(4, 2, 0, 0), Qt.AlignmentFlag.AlignTop, "output")
        p.drawText(r.adjusted(0, 0, -4, -2), Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignRight, "pen pressure")
        p.end()

    def _nearest(self, pt):
        best, bd = None, 12.0
        for i, (x, y) in enumerate(self.curve.points):
            q = self._to(x, y)
            d = math.hypot(q.x() - pt.x(), q.y() - pt.y())
            if d < bd:
                best, bd = i, d
        return best

    def mousePressEvent(self, e):
        i = self._nearest(e.position())
        if e.button() == Qt.MouseButton.RightButton:
            if i is not None and 0 < i < len(self.curve.points) - 1:
                pts = list(self.curve.points)
                del pts[i]
                self._set(pts)
            return
        self._drag = i

    def mouseDoubleClickEvent(self, e):
        x, y = self._from(e.position())
        self._set(list(self.curve.points) + [(x, y)])

    def mouseMoveEvent(self, e):
        if self._drag is None:
            return
        x, y = self._from(e.position())
        pts = list(self.curve.points)
        i = self._drag
        if i == 0:
            x = 0.0
        elif i == len(pts) - 1:
            x = 1.0
        else:
            x = min(max(x, pts[i - 1][0] + 0.01), pts[i + 1][0] - 0.01)
        pts[i] = (x, y)
        self._set(pts, keep_order=True)

    def mouseReleaseEvent(self, e):
        self._drag = None

    def _set(self, pts, keep_order=False):
        self.curve = Curve(pts)
        self.update()
        self.curve_changed.emit(self.curve)


class ToolRow(QWidget):
    """Paint's tool bar. It never sets the window's minimum width: the controls are placed by hand, left to right,
    and those there is no room for go into a "⋯" menu (the last ones first). On Linux a maximized or full-screen
    window whose minimum width grows past the screen is dropped back to a normal window; a plain row of buttons
    did exactly that on a 1920-pixel screen (a painter's report, 2026-11-29). ``add_right`` pins a fixed-width
    widget (a label) to the right end, so changing text never changes the bar's width either."""
    SPACING, MARGIN = 6, 8

    def __init__(self):
        super().__init__()
        self.items: list = []                      # (widget, gap before it)
        self.right: list = []
        self.hidden: list = []
        self.more = QToolButton(self)
        self.more.setText("⋯")
        self.more.setToolTip("More: the controls there is no room for")
        self.more.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self._menu = QMenu(self.more)
        self._menu.aboutToShow.connect(self._fill)
        self.more.setMenu(self._menu)
        self.more.hide()

    def add(self, w, gap: int = 0):
        w.setParent(self)
        self.items.append((w, gap))
        return w

    def add_right(self, w, width: int):
        w.setParent(self)
        w.setFixedWidth(width)
        self.right.append(w)
        return w

    def _row_height(self) -> int:
        hs = [w.sizeHint().height() for w, _ in self.items] + [w.sizeHint().height() for w in self.right]
        return (max(hs) if hs else 24) + 12

    def sizeHint(self):
        full = 2 * self.MARGIN + sum(w.sizeHint().width() + g + self.SPACING for w, g in self.items) + \
            sum(w.width() + self.SPACING for w in self.right)
        return QSize(full, self._row_height())

    def minimumSizeHint(self):
        return QSize(200, self._row_height())      # the same whatever the buttons and labels say

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.arrange()

    def showEvent(self, e):
        super().showEvent(e)
        self.arrange()

    def arrange(self):
        h = self.height()
        x_right = self.width() - self.MARGIN
        for w in reversed(self.right):
            x_right -= w.width()
            w.setGeometry(x_right, (h - w.sizeHint().height()) // 2, w.width(), w.sizeHint().height())
            x_right -= self.SPACING
        more_w = self.more.sizeHint().width()
        widths = [w.sizeHint().width() for w, _ in self.items]
        need = sum(wd + g + self.SPACING for wd, (_, g) in zip(widths, self.items))
        avail = x_right - self.MARGIN
        room = avail if need <= avail else avail - more_w - self.SPACING
        x, self.hidden, full = self.MARGIN, [], False
        for (w, gap), wd in zip(self.items, widths):
            if not full and x + gap + wd - self.MARGIN <= room:
                x += gap
                hh = w.sizeHint().height()
                w.setGeometry(x, (h - hh) // 2, wd, hh)
                w.show()
                x += wd + self.SPACING
            else:
                full = True                        # everything after the first that does not fit folds away
                w.hide()
                self.hidden.append(w)
        if self.hidden:
            hh = self.more.sizeHint().height()
            self.more.setGeometry(x, (h - hh) // 2, more_w, hh)
            self.more.show()
        else:
            self.more.hide()

    def _fill(self):
        m = self._menu
        m.clear()
        for w in self.hidden:
            if isinstance(w, QComboBox):
                sub = m.addMenu(w.toolTip().split(" (")[0][:40] or "Choose")
                for i in range(w.count()):
                    a = sub.addAction(w.itemText(i))
                    a.setCheckable(True)
                    a.setChecked(i == w.currentIndex())
                    a.triggered.connect(lambda _=False, w=w, i=i: w.setCurrentIndex(i))
            elif isinstance(w, QCheckBox):
                a = m.addAction(w.text())
                a.setCheckable(True)
                a.setChecked(w.isChecked())
                a.triggered.connect(lambda on=False, w=w: w.setChecked(bool(on)))
            elif isinstance(w, QToolButton):
                a = m.addAction(w.property("long") or w.text())
                if w.isCheckable():
                    a.setCheckable(True)
                    a.setChecked(w.isChecked())
                a.triggered.connect(lambda _=False, w=w: w.click())


class PenSlider(QSlider):
    """A slider for a pen: press anywhere on it and it jumps there and follows, with a thick bar and a large
    handle. The stock slider needs its 14-pixel handle found and caught first, which is tiring with a pen (a
    painter's report, 2026-11-29)."""
    HANDLE = 22
    QSS = ("QSlider::groove:horizontal { height: 10px; border-radius: 5px; }"
           "QSlider::sub-page:horizontal { border-radius: 5px; }"
           "QSlider::handle:horizontal { width: 20px; height: 20px; margin: -6px 0; border-radius: 11px; }")

    def __init__(self):
        super().__init__(Qt.Orientation.Horizontal)
        self.setMinimumHeight(28)
        self.setStyleSheet(self.QSS)

    def value_at(self, x: float) -> int:
        span = max(1.0, self.width() - self.HANDLE)
        t = min(1.0, max(0.0, (x - self.HANDLE / 2) / span))
        return int(round(self.minimum() + t * (self.maximum() - self.minimum())))

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            self.setSliderDown(True)
            self.setValue(self.value_at(e.position().x()))
            e.accept()
        else:
            super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self.isSliderDown():
            self.setValue(self.value_at(e.position().x()))
            e.accept()
        else:
            super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if self.isSliderDown():
            self.setSliderDown(False)
            e.accept()
        else:
            super().mouseReleaseEvent(e)


# ---------------------------------------------------------------------- panels that never cut their contents (W1)
class FlowLayout(QLayout):
    """A row that wraps: children left to right, onto the next line when the panel is too narrow (as words in a
    paragraph). Its minimum width is the widest single child, so a row of buttons never holds a panel wide.
    Takes ``addWidget(w, stretch)`` like a QHBoxLayout: on each line, children with a stretch (or that like to
    grow, such as sliders and text boxes) share what is left. ``addStretch`` and ``addSpacing`` do nothing
    (a wrapping row has nothing to push apart)."""

    def __init__(self, parent=None, spacing: int = 6):
        super().__init__(parent)
        self._items: list = []
        self._stretch: list = []
        self.setContentsMargins(0, 0, 0, 0)
        self.setSpacing(spacing)

    # the QLayout interface
    def addItem(self, item):
        self._items.append(item)
        self._stretch.append(0)

    def addWidget(self, w, stretch: int = 0, *_):
        super().addWidget(w)
        if stretch and self._items:
            self._stretch[-1] = int(stretch)

    def addStretch(self, *_):
        pass

    def addSpacing(self, *_):
        pass

    def count(self):
        return len(self._items)

    def itemAt(self, i):
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i):
        if 0 <= i < len(self._items):
            self._stretch.pop(i)
            return self._items.pop(i)
        return None

    def expandingDirections(self):
        return Qt.Orientation(0)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, w):
        return self._place(QRect(0, 0, int(w), 0), test=True)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._place(rect, test=False)

    def sizeHint(self):
        m = self.contentsMargins()
        live = [it for it in self._items if not it.isEmpty()]
        w = sum(it.sizeHint().width() for it in live) + self.spacing() * max(0, len(live) - 1)
        h = max((it.sizeHint().height() for it in live), default=0)
        return QSize(w + m.left() + m.right(), h + m.top() + m.bottom())

    def minimumSize(self):
        m = self.contentsMargins()
        live = [it for it in self._items if not it.isEmpty()]
        w = max((it.minimumSize().width() for it in live), default=0)
        h = max((it.minimumSize().height() for it in live), default=0)
        return QSize(w + m.left() + m.right(), h + m.top() + m.bottom())

    def _place(self, rect, test: bool) -> int:
        m = self.contentsMargins()
        r = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        avail, sp = max(1, r.width()), max(0, self.spacing())
        lines, cur, cur_w = [], [], 0
        for it, st in zip(self._items, self._stretch):
            if it.isEmpty():                       # hidden children take no room
                continue
            w = max(it.minimumSize().width(), min(it.sizeHint().width(), avail))
            need = w if not cur else cur_w + sp + w
            if cur and need > avail:
                lines.append((cur, cur_w))
                cur, need = [], w
            if not st and it.expandingDirections() & Qt.Orientation.Horizontal:
                st = -1                            # likes to grow: shares what is left when nothing asked to
            cur.append((it, st, w))
            cur_w = need
        if cur:
            lines.append((cur, cur_w))
        y = r.y()
        for line, line_w in lines:
            h = max(it.sizeHint().height() for it, _, _ in line)
            extra = max(0, avail - line_w)
            asked = sum(st for _, st, _ in line if st > 0)
            growers = [it for it, st, _ in line if st < 0]
            x = r.x()
            for it, st, w in line:
                if asked:
                    w += extra * max(st, 0) // asked
                elif growers and st < 0:
                    w += extra // len(growers)
                ih = min(h, it.sizeHint().height())
                if not test:
                    it.setGeometry(QRect(x, y + (h - ih) // 2, w, ih))
                x += w + sp
            y += h + sp
        if lines:
            y -= sp
        return y - rect.y() + m.bottom()


def _elide_class(base, name: str):
    """A button or tick box whose text shortens with "…" when the panel is narrow; the full text is its tooltip
    then (unless it has a tooltip of its own) and ``text()`` always gives the full text."""

    class Elided(base):
        def __init__(self, text: str = "", parent=None):
            super().__init__(parent)
            self._full = ""
            self._oh = 0                           # the width it needs besides its text (box, padding)
            self._auto_tip = False
            pol = self.sizePolicy()                # may be narrower than its full text (stock: never)
            pol.setHorizontalPolicy(QSizePolicy.Policy.Preferred)
            self.setSizePolicy(pol)
            self.setText(text)

        def text(self):
            return self._full

        def setText(self, text):
            # measured here, once, with the full text in place: never asked of Qt from inside a resize
            # (a size query there crashed PySide during a form's re-layout)
            self._full = text or ""
            base.setText(self, self._full)
            self._oh = base.sizeHint(self).width() - self.fontMetrics().horizontalAdvance(self._full)
            self._show()
            self.updateGeometry()

        def sizeHint(self):
            s = base.sizeHint(self)
            return QSize(self._oh + self.fontMetrics().horizontalAdvance(self._full), s.height())

        def minimumSizeHint(self):
            short = self._oh + self.fontMetrics().horizontalAdvance(self._full[:5] + "\u2026")
            return QSize(min(self.sizeHint().width(), short), base.minimumSizeHint(self).height())

        def resizeEvent(self, e):
            base.resizeEvent(self, e)
            self._show()

        def _show(self):
            fm = self.fontMetrics()
            full = self._full
            avail = self.width() - self._oh
            shown = full if fm.horizontalAdvance(full) <= avail else \
                fm.elidedText(full, Qt.TextElideMode.ElideRight, max(0, avail))
            if shown != base.text(self):
                base.setText(self, shown)
            if shown != full and not self.toolTip():
                base.setToolTip(self, full)
                self._auto_tip = True
            elif shown == full and self._auto_tip:
                base.setToolTip(self, "")
                self._auto_tip = False

        def setToolTip(self, tip):
            self._auto_tip = False
            base.setToolTip(self, tip)

    Elided.__name__ = Elided.__qualname__ = name
    return Elided


ElideButton = _elide_class(QPushButton, "ElideButton")
ElideCheckBox = _elide_class(QCheckBox, "ElideCheckBox")


def _combo_tips(cb):
    """Each item's full text as its tooltip, unless it has one already (the box itself may be shortened)."""
    for i in range(cb.count()):
        if not cb.itemData(i, Qt.ItemDataRole.ToolTipRole):
            cb.setItemData(i, cb.itemText(i), Qt.ItemDataRole.ToolTipRole)


class PanelColumn(QVBoxLayout):
    """A panel's column. Its minimum height is what its contents need at its present width (wrapped rows,
    square pickers), so the panel's scroll area scrolls instead of squeezing what is in it. Qt's scroll area
    sizes a panel from its plain minimum, which knows nothing of wrapping: when recent colours filled in, the
    colour wheel was squeezed flat (W1)."""

    def minimumSize(self):
        m = super().minimumSize()
        pw = self.parentWidget()
        if pw is not None and pw.width() > 0 and self.hasHeightForWidth():
            m.setHeight(max(m.height(), self.heightForWidth(pw.contentsRect().width())))
        return m

    def setGeometry(self, rect):
        super().setGeometry(rect)
        if getattr(self, "_fitting", False) or not self.hasHeightForWidth():
            return
        need = self.totalHeightForWidth(rect.width())
        if need <= rect.height():
            return
        # laid out shorter than its contents need (they grew): Qt's scroll area re-reads a panel's height only
        # when the scroll area itself is resized, so the panel takes its new height here, before it is drawn
        pw = self.parentWidget()
        vp = pw.parentWidget() if pw is not None else None
        sa = vp.parentWidget() if vp is not None else None
        if isinstance(sa, QScrollArea) and sa.widget() is pw and sa.widgetResizable():
            self._fitting = True
            try:
                pw.resize(pw.width(), need)
            finally:
                self._fitting = False


def fit_narrow(root):
    """Make one panel narrow-proof (W1): forms put a long label above its field, drop-downs shorten to their
    current text, labels wrap. Labels marked ``keep_line`` (a slider's name and number) stay on one line."""
    for f in root.findChildren(QFormLayout):
        f.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        f.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    for cb in root.findChildren(QComboBox):
        cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        cb.setMinimumContentsLength(6)
        _combo_tips(cb)
        cb.model().rowsInserted.connect(lambda *_, cb=cb: _combo_tips(cb))
    for lb in root.findChildren(QLabel):
        if lb.property("keep_line") or (lb.pixmap() is not None and not lb.pixmap().isNull()) or \
                type(lb) is not QLabel:
            continue
        lb.setWordWrap(True)
