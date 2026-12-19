"""The Figure section (BUILD_PLAN_FIGURE 1.4): touching up a rigged 3-D figure by hand.

    Title  [chips]                                      [Open figure...] [Export] [?]
    +-----------------------------------------------------------+------------------------------+
    |                                                           |  Brush: Grab Smooth Inflate  |
    |   the figure, turned with the right button, moved with    |   Deflate Soften Heal Clone  |
    |   the middle (or Shift + right), the wheel to zoom;       |   size, strength, soft edge  |
    |   the left button works with the tool                     |   [x] Symmetry  best / weak  |
    |                                                           |  Along a bone: region ...    |
    |   [Front] [Side] [3/4] [Back] [Frame]   [Hold: before]    |  Blend the line ...          |
    |                                                           |  Measurements (cyan/amber)   |
    |                                                           |  Edits: the list, Undo, Redo |
    +-----------------------------------------------------------+------------------------------+
    |  progress: text . bar . Cancel                                                             |

Nothing here works on the figure itself: every stroke and button is one step of the engine (engine/figure: the same
functions the command line and the MCP connector call), applied to the state and written to the edit list beside
the figure as it is made (who: hand). The view draws with OpenGL through Qt (no other package); when the PC gives no
OpenGL it draws the engine's own still instead (slower, the same picture).
"""
from __future__ import annotations

import math
import os
import time

import numpy as np
from PySide6.QtCore import QPointF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QMatrix4x4, QPainter, QPen
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
                               QListWidget, QListWidgetItem, QMessageBox, QPushButton, QScrollArea, QSizePolicy,
                               QVBoxLayout, QWidget)

from .. import log as slog
from . import theme as T
from .common import Settings, card, hbox, label, report_problem
from .stackui import PANEL_W, JobBar, _widgets, honest_card

log = slog.get("app.figure")

WHAT = ("Touch up a rigged 3-D figure (a .glb with its skeleton): a neck a little too long, shoulders too wide, a "
        "lump, a visible line in the skin. Points only move, so the skeleton, the face shapes and the pictures keep "
        "working and the figure goes straight back to the tool that made it.")
HOW = ("Open figure..., then paint with the left button (Grab pulls the surface along; Smooth, Inflate and the skin "
       "tools paint). Turn the figure with the right button, move it with the middle button or Shift + right, zoom "
       "with the wheel. Hold 'Before' to see the original. Every stroke is kept in a list beside the figure (the "
       "original file is never changed); Export writes NAME_Studio.glb.")
HONEST = ("A brush moves everything within its reach, other limbs included when they touch. Lengthening and "
          "narrowing follow the bone's line, evenly. The skin tools change the colour picture only (not the "
          "normal or roughness pictures). Measurements of the chin and the pit of the neck are estimated from the "
          "front profile (amber); widths and heights are measured (cyan).")
BRUSHES = (("grab", "Grab"), ("smooth", "Smooth"), ("inflate", "Inflate"), ("deflate", "Deflate"),
           ("soften", "Soften"), ("heal", "Heal"), ("clone", "Clone"))
SKIN = ("soften", "heal", "clone")
WHO_COLOUR = {"hand": T.TEXT, "command": T.AMBER, "claude": T.VIOLET}

VS = """#version 120
attribute vec3 pos;
attribute vec3 nrm;
attribute vec2 uv;
attribute float tint;
uniform mat4 mvp;
varying vec3 vN;
varying vec3 vP;
varying vec2 vUV;
varying float vT;
void main() {
    vN = nrm; vP = pos; vUV = uv; vT = tint;
    gl_Position = mvp * vec4(pos, 1.0);
}
"""
FS = """#version 120
uniform sampler2D tex;
uniform float hasTex;
uniform vec4 base;
uniform float mode;      // 0 opaque, 1 mask, 2 blend
uniform float cutoff;
uniform vec3 eye;
uniform vec3 keyL;
uniform vec3 fillL;
uniform float tintOn;
varying vec3 vN;
varying vec3 vP;
varying vec2 vUV;
varying float vT;
void main() {
    vec4 a = base;
    if (hasTex > 0.5) a = a * texture2D(tex, vUV);
    if (mode > 0.5 && mode < 1.5 && a.a < cutoff) discard;
    vec3 lin = pow(a.rgb, vec3(2.2));
    vec3 n = normalize(vN);
    vec3 v = normalize(eye - vP);
    if (dot(n, v) < 0.0) n = -n;
    vec3 lit = vec3(0.22) + 0.85 * max(dot(n, keyL), 0.0) * vec3(1.0, 0.96, 0.9)
             + 0.25 * max(dot(n, fillL), 0.0) * vec3(0.85, 0.9, 1.0);
    float rim = pow(1.0 - abs(dot(n, v)), 3.0) * 0.18;
    vec3 c = lin * lit + vec3(rim);
    c = mix(c, vec3(0.016, 0.651, 0.855), clamp(vT * tintOn, 0.0, 1.0) * 0.6);
    gl_FragColor = vec4(pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2)), mode > 1.5 ? a.a : 1.0);
}
"""


# ============================================================================================ camera
class Camera:
    """An orbit camera round a target: yaw and pitch in degrees, distance in metres, 30 degree field of view."""

    def __init__(self):
        self.target = np.zeros(3)
        self.yaw, self.pitch, self.dist, self.fov = 0.0, 5.0, 3.0, 30.0
        self.front = 1

    def frame(self, lo, hi, yaw=None):
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        self.target = 0.5 * (lo + hi)
        r = 0.5 * float(np.linalg.norm(hi - lo)) or 1.0
        self.dist = r / math.tan(math.radians(self.fov / 2)) * 1.05
        if yaw is not None:
            self.yaw = yaw

    def eye(self) -> np.ndarray:
        y, p = math.radians(self.yaw), math.radians(self.pitch)
        d = np.array([math.cos(p) * math.sin(y) * self.front, math.sin(p), math.cos(p) * math.cos(y) * self.front])
        return self.target + d * self.dist

    def basis(self):
        e = self.eye()
        f = self.target - e
        f /= np.linalg.norm(f)
        r = np.cross(f, [0.0, 1.0, 0.0])
        r /= max(np.linalg.norm(r), 1e-9)
        u = np.cross(r, f)
        return e, f, r, u

    def matrices(self, w: int, h: int):
        e, f, r, u = self.basis()
        V = np.eye(4)
        V[0, :3], V[1, :3], V[2, :3] = r, u, -f
        V[:3, 3] = -V[:3, :3] @ e
        near, far = max(self.dist * 0.02, 0.005), self.dist * 20 + 10
        a = w / max(h, 1)
        t = 1.0 / math.tan(math.radians(self.fov / 2))
        P = np.zeros((4, 4))
        P[0, 0], P[1, 1] = t / a, t
        P[2, 2], P[2, 3] = (far + near) / (near - far), 2 * far * near / (near - far)
        P[3, 2] = -1.0
        return P @ V

    def ray(self, x: float, y: float, w: int, h: int):
        e, f, r, u = self.basis()
        t = math.tan(math.radians(self.fov / 2))
        nx, ny = (2 * x / max(w, 1) - 1) * t * w / max(h, 1), (1 - 2 * y / max(h, 1)) * t
        d = f + nx * r + ny * u
        return e, d / np.linalg.norm(d)

    def project(self, P, w: int, h: int):
        M = self.matrices(w, h)
        q = np.c_[np.atleast_2d(P), np.ones(len(np.atleast_2d(P)))] @ M.T
        q = q[:, :3] / q[:, 3:4]
        return np.c_[(q[:, 0] + 1) * 0.5 * w, (1 - q[:, 1]) * 0.5 * h]

    def world_per_pixel(self, at, h: int) -> float:
        e = self.eye()
        d = float(np.linalg.norm(np.asarray(at) - e))
        return 2 * d * math.tan(math.radians(self.fov / 2)) / max(h, 1)


# ============================================================================================ the view
class FigureView(QOpenGLWidget):
    """Draws the figure; turns, moves and zooms the camera; hands left-button strokes to the page."""
    stroke = Signal(str, object)              # ("press" | "move" | "release", {"x", "y", "pick"})
    hover = Signal(object)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(320, 320)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.cam = Camera()
        self.gl_ok = None                     # None: not tried yet; False: no OpenGL (the still is drawn instead)
        self.data = None                      # (X, N, UV, tint) to upload
        self.groups = []                      # [(material, start, count, mode)]
        self.T = None
        self.fig = None
        self.images = {}                      # image index -> uint8 array to draw with
        self._dirty_geo = self._dirty_idx = False
        self._dirty_img: set = set()
        self._tex: dict = {}
        self.cursor = None                    # (point, radius, colour)
        self.tint_on = False
        self._drag = None
        self._fallback = None
        self.frame_ms: list = []
        self.keep_mask = None

    # ------------------------------------------------------------------------------ data
    def set_figure(self, fig, X, N, images):
        from ..engine.figure.stills import _opaque_triangles
        self.fig = fig
        mats = fig.materials()
        keep = np.ones(len(fig.T), bool)
        modes = []
        for m in mats:
            mode = m.get("alphaMode", "OPAQUE")
            modes.append(2 if mode == "BLEND" else 1 if mode == "MASK" else 0)
        tm = np.where(fig.tri_material < 0, len(mats), fig.tri_material)
        mode_of = np.array(modes + [0])[tm]
        order = np.lexsort((tm, mode_of))
        T = fig.T[order][keep[order]]
        tmo, mo = tm[order], mode_of[order]
        self.groups = []
        start = 0
        for k in range(1, len(T) + 1):
            if k == len(T) or tmo[k] != tmo[start] or mo[k] != mo[start]:
                self.groups.append((int(tmo[start]) if tmo[start] < len(mats) else -1, start, k - start,
                                    int(mo[start])))
                start = k
        self.T = T
        self.keep_mask = _opaque_triangles(fig)
        self.images = dict(images or {})
        self._tex_all = True
        self.set_geometry(X, N)
        self._dirty_idx = True
        self.update()

    def set_geometry(self, X, N, tint=None):
        fig = self.fig
        if fig is None:
            return
        t = np.zeros(len(X), np.float32) if tint is None else np.asarray(tint, np.float32)
        self.data = np.ascontiguousarray(np.c_[X, N, fig.UV, t].astype(np.float32))
        self.X = X
        self._dirty_geo = True
        self._fallback = None
        self.update()

    def update_rows(self, rows, X, N):
        """Only these points changed (a brush stroke): patch them into what is drawn."""
        if self.data is None or not len(rows):
            return
        self.data[rows, 0:3] = X[rows]
        self.data[rows, 3:6] = N[rows]
        self.X = X
        self._dirty_geo = True
        self._fallback = None
        self.update()

    def set_image(self, image: int, arr):
        self.images[image] = arr
        self._dirty_img.add(image)
        self._fallback = None
        self.update()

    # ------------------------------------------------------------------------------ OpenGL
    def initializeGL(self):
        try:
            from PySide6.QtOpenGL import (QOpenGLBuffer, QOpenGLShader, QOpenGLShaderProgram,
                                          QOpenGLVertexArrayObject)
            self.prog = QOpenGLShaderProgram(self)
            ok = (self.prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, VS)
                  and self.prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, FS)
                  and self.prog.link())
            if not ok:
                log.warning("figure view: no OpenGL shaders (%s); drawing stills instead", self.prog.log())
                self.gl_ok = False
                return
            self.loc = {n: self.prog.uniformLocation(n) for n in
                        ("mvp", "eye", "keyL", "fillL", "tintOn", "tex", "hasTex", "base", "mode", "cutoff")}
            self.vao = QOpenGLVertexArrayObject(self)
            self.vao.create()
            self.vb = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
            self.vb.create()
            self.vb.setUsagePattern(QOpenGLBuffer.UsagePattern.DynamicDraw)
            self.ib = QOpenGLBuffer(QOpenGLBuffer.Type.IndexBuffer)
            self.ib.create()
            self._vb_size = 0
            self.gl_ok = True
            f = self.context().functions()
            log.info("figure view: OpenGL %s, %s", f.glGetString(0x1F02), f.glGetString(0x1F01))
        except Exception as e:                            # noqa: BLE001  (no OpenGL here: the stills are drawn)
            log.warning("figure view: OpenGL not available (%s); drawing stills instead", e)
            self.gl_ok = False

    def _upload(self):
        from PySide6.QtOpenGL import QOpenGLTexture
        self.vao.bind()
        if self._dirty_geo and self.data is not None:
            self.vb.bind()
            b = self.data.tobytes()
            if len(b) != self._vb_size:
                self.vb.allocate(b, len(b))
                self._vb_size = len(b)
            else:
                self.vb.write(0, b, len(b))
            self.prog.bind()
            for name, off, n in (("pos", 0, 3), ("nrm", 12, 3), ("uv", 24, 2), ("tint", 32, 1)):
                self.prog.enableAttributeArray(name)
                self.prog.setAttributeBuffer(name, 0x1406, off, n, 36)
            self._dirty_geo = False
        if self._dirty_idx and self.T is not None:
            self.ib.bind()
            I = np.ascontiguousarray(self.T.astype(np.uint32).ravel())
            self.ib.allocate(I.tobytes(), I.nbytes)
            self._dirty_idx = False
        self.vao.release()
        fig = self.fig
        if fig is not None:
            want = set()
            for mi, _, _, _ in self.groups:
                im = fig.base_colour_image(mi) if mi >= 0 else None
                if im is not None:
                    want.add(im)
            todo = [i for i in want if i not in self._tex or i in self._dirty_img or getattr(self, "_tex_all", False)]
            self._tex_all = False
            for im in todo:
                arr = self.images.get(im)
                if arr is None:
                    try:
                        arr = fig.image_array(im)
                    except Exception as e:                # noqa: BLE001  (a picture that will not open: drawn plain)
                        log.warning("figure view: picture %s not shown (%s)", im, e)
                        continue
                a = np.ascontiguousarray(arr if arr.shape[2] == 4 else np.dstack([arr, np.full(arr.shape[:2], 255,
                                                                                               np.uint8)]))
                q = QImage(a.data, a.shape[1], a.shape[0], 4 * a.shape[1], QImage.Format.Format_RGBA8888).copy()
                old = self._tex.pop(im, None)
                if old is not None:
                    old.destroy()
                t = QOpenGLTexture(q, QOpenGLTexture.MipMapGeneration.GenerateMipMaps)
                t.setMinificationFilter(QOpenGLTexture.Filter.LinearMipMapLinear)
                t.setMagnificationFilter(QOpenGLTexture.Filter.Linear)
                t.setWrapMode(QOpenGLTexture.WrapMode.Repeat)
                self._tex[im] = t
            self._dirty_img.clear()

    def paintGL(self):
        t0 = time.perf_counter()
        if not self.gl_ok:
            self._paint_still()
            return
        import shiboken6
        f = self.context().functions()
        r = self.devicePixelRatioF()
        w, h = int(self.width() * r), int(self.height() * r)
        f.glViewport(0, 0, w, h)
        f.glClearColor(0.07, 0.078, 0.09, 1.0)
        f.glClear(0x4000 | 0x100)
        if self.fig is None or self.data is None:
            self._overlay()
            return
        self._upload()
        f.glEnable(0x0B71)                                # depth test
        M = self.cam.matrices(w, h)
        e, fw, rt, up = self.cam.basis()
        key = 0.55 * fw * -1 + 0.45 * rt * -1 + 0.6 * np.array([0, 1.0, 0])
        key /= np.linalg.norm(key)
        fill = -0.7 * fw + 0.6 * rt + 0.1 * np.array([0, 1.0, 0])
        fill /= np.linalg.norm(fill)
        p = self.prog
        p.bind()
        p.setUniformValue(self.loc["mvp"], QMatrix4x4(*[float(x) for x in M.ravel()]))
        p.setUniformValue(self.loc["eye"], *[float(x) for x in e])
        p.setUniformValue(self.loc["keyL"], *[float(x) for x in key])
        p.setUniformValue(self.loc["fillL"], *[float(x) for x in fill])
        p.setUniformValue1f(self.loc["tintOn"], 1.0 if self.tint_on else 0.0)
        p.setUniformValue1i(self.loc["tex"], 0)
        self.vao.bind()
        mats = self.fig.materials()
        for pass_ in (0, 1, 2):
            if pass_ == 2:
                f.glEnable(0x0BE2)                        # blend
                f.glBlendFunc(0x0302, 0x0303)
                f.glDepthMask(False)
            for mi, start, count, mode in self.groups:
                if mode != pass_:
                    continue
                m = mats[mi] if mi >= 0 else {}
                pbr = m.get("pbrMetallicRoughness") or {}
                base = list(pbr.get("baseColorFactor") or [1, 1, 1, 1])
                im = self.fig.base_colour_image(mi) if mi >= 0 else None
                tex = self._tex.get(im) if im is not None else None
                if tex is not None:
                    tex.bind(0)
                if tex is None and not pbr.get("baseColorFactor"):
                    base = [0.75, 0.73, 0.71, 1.0]
                p.setUniformValue1f(self.loc["hasTex"], 1.0 if tex is not None else 0.0)
                p.setUniformValue(self.loc["base"], *[float(x) for x in base])
                p.setUniformValue1f(self.loc["mode"], float(mode))
                p.setUniformValue1f(self.loc["cutoff"], float(m.get("alphaCutoff", 0.5)))
                if m.get("doubleSided"):
                    f.glDisable(0x0B44)
                else:
                    f.glDisable(0x0B44)                   # cull nothing: figures are often open at the seams
                f.glDrawElements(0x0004, int(count * 3), 0x1405, shiboken6.VoidPtr(int(start * 12)))
            if pass_ == 2:
                f.glDepthMask(True)
                f.glDisable(0x0BE2)
        self.vao.release()
        p.release()
        f.glDisable(0x0B71)
        self._overlay()
        self.frame_ms.append(1000 * (time.perf_counter() - t0))
        self.frame_ms = self.frame_ms[-120:]

    def _paint_still(self):
        """No OpenGL: the engine's own still of the current view (smaller while dragging)."""
        from ..engine.figure import stills as SS
        pnt = QPainter(self)
        pnt.fillRect(self.rect(), QColor(18, 20, 23))
        if self.fig is not None and self.data is not None:
            if self._fallback is None:
                size = 360 if self._drag else 720
                X = self.data[:, :3].astype(np.float64)
                eye = self.cam.eye()
                img = _still_from_camera(self.fig, X, self.cam, size, self.images)
                q = QImage(img.data, img.shape[1], img.shape[0], 3 * img.shape[1], QImage.Format.Format_RGB888).copy()
                self._fallback = q
                del eye
            s = min(self.width(), self.height())
            pnt.drawImage(self.rect().adjusted((self.width() - s) // 2, (self.height() - s) // 2,
                                               -(self.width() - s) // 2, -(self.height() - s) // 2),
                          self._fallback)
        pnt.end()
        self._overlay()

    def _overlay(self):
        pnt = QPainter(self)
        pnt.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.fig is None:
            pnt.setPen(QColor(T.DIM))
            pnt.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Open a figure (.glb) or drop one here")
        if self.cursor is not None:
            pt, rad, col = self.cursor
            w, h = self.width(), self.height()
            c = self.cam.project(np.asarray(pt)[None], w, h)[0]
            rr = rad / max(self.cam.world_per_pixel(pt, h), 1e-9)
            pen = QPen(QColor(col))
            pen.setWidthF(1.6)
            pnt.setPen(pen)
            pnt.drawEllipse(QPointF(*c), rr, rr)
            pnt.drawEllipse(QPointF(*c), 1.5, 1.5)
        if self.gl_ok is False and self.fig is not None:
            pnt.setPen(QColor(T.AMBER))
            pnt.drawText(10, self.height() - 10, "This PC gave no OpenGL: the view is drawn by the Studio itself "
                                                 "(slower)")
        pnt.end()

    # ------------------------------------------------------------------------------ mouse
    def pick(self, x, y):
        if self.fig is None or self.data is None:
            return None
        from ..engine.figure.stills import pick
        o, d = self.cam.ray(x, y, self.width(), self.height())
        X = self.data[:, :3].astype(np.float64)
        T = self.fig.T[self.keep_mask] if self.keep_mask is not None else self.fig.T
        return pick(X, T, o, d)

    def mousePressEvent(self, e):
        b = e.button()
        x, y = e.position().x(), e.position().y()
        shift = bool(e.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        alt = bool(e.modifiers() & Qt.KeyboardModifier.AltModifier)
        if b == Qt.MouseButton.MiddleButton or (b == Qt.MouseButton.RightButton and shift):
            self._drag = ("pan", x, y)
        elif b == Qt.MouseButton.RightButton:
            self._drag = ("orbit", x, y)
        elif b == Qt.MouseButton.LeftButton:
            self._drag = ("tool", x, y)
            self.stroke.emit("press", {"x": x, "y": y, "alt": alt, "pick": self.pick(x, y)})

    def mouseMoveEvent(self, e):
        x, y = e.position().x(), e.position().y()
        if self._drag is None:
            self.hover.emit({"x": x, "y": y})
            return
        kind, x0, y0 = self._drag
        dx, dy = x - x0, y - y0
        if kind == "orbit":
            self.cam.yaw -= 0.4 * dx
            self.cam.pitch = max(-85.0, min(85.0, self.cam.pitch + 0.4 * dy))
            self._drag = (kind, x, y)
            self._fallback = None
            self.update()
        elif kind == "pan":
            k = self.cam.world_per_pixel(self.cam.target, self.height())
            _, _, r, u = self.cam.basis()
            self.cam.target = self.cam.target - r * dx * k + u * dy * k
            self._drag = (kind, x, y)
            self._fallback = None
            self.update()
        else:
            self.stroke.emit("move", {"x": x, "y": y, "dx": dx, "dy": dy})

    def mouseReleaseEvent(self, e):
        if self._drag and self._drag[0] == "tool":
            self.stroke.emit("release", {"x": e.position().x(), "y": e.position().y()})
        self._drag = None
        self._fallback = None
        self.update()

    def wheelEvent(self, e):
        k = 0.9 if e.angleDelta().y() > 0 else 1.0 / 0.9
        self.cam.dist = max(0.05, self.cam.dist * k)
        self._fallback = None
        self.update()


def _still_from_camera(fig, X, cam: Camera, size: int, images) -> np.ndarray:
    """The engine's still, seen from the view's own camera (for a PC without OpenGL)."""
    from ..engine.figure import stills as SS
    from ..engine.scan import raster as RA
    e, f, r, u = cam.basis()
    R = np.stack([r, -u, f])
    t = -R @ e
    fl = size / (2 * math.tan(math.radians(cam.fov / 2)))
    keep = SS._opaque_triangles(fig)
    Tm = fig.T[keep]
    P, z = RA.project(X, R, t, fl, (size - 1) / 2, (size - 1) / 2)
    face, bary, _ = RA.rasterize(P, z, Tm, size, size)
    img = np.full((size, size, 3), 18, np.uint8)
    m = face >= 0
    if m.any():
        N = SS._normals(fig, X)
        tri = Tm[face[m]]
        w = bary[m].astype(np.float64)
        n = (N[tri] * w[..., None]).sum(1)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        shade = 0.25 + 0.75 * np.abs(n @ (-f))
        img[m] = (np.clip(shade, 0, 1)[:, None] * np.array([205, 196, 188])).astype(np.uint8)
    return img


# ============================================================================================ the page
class FigurePage(QWidget):
    status = Signal(str)

    def __init__(self, settings: Settings | None = None):
        super().__init__()
        self.settings = settings or Settings()
        self.setAcceptDrops(True)
        self.fig = None
        self.st = None
        self.edits = None
        self.tool = "grab"
        self._stroke = None
        self._before = False
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.setSpacing(0)
        top = QFrame()
        top.setObjectName("topbar")
        th = QHBoxLayout(top)
        th.setContentsMargins(16, 10, 16, 10)
        self.title = label("Figure", "h2")
        th.addWidget(self.title)
        th.addStretch(1)
        self.open_b = QPushButton("Open figure...")
        self.open_b.setObjectName("primary")
        self.open_b.clicked.connect(self.choose)
        self.export_b = QPushButton("Export")
        self.export_b.setToolTip("Write the touched-up figure as NAME_Studio.glb beside the original (the original "
                                 "is never changed).")
        self.export_b.clicked.connect(self.export)
        help_b = QPushButton("?")
        help_b.setFixedWidth(34)
        help_b.setToolTip(f"{WHAT}\n\n{HOW}")
        help_b.clicked.connect(lambda: QMessageBox.information(self, "Figure", f"{WHAT}\n\n{HOW}\n\n{HONEST}"))
        for b in (self.open_b, self.export_b, help_b):
            th.addWidget(b)
        lv.addWidget(top)
        self.view = FigureView()
        self.view.stroke.connect(self._on_stroke)
        self.view.hover.connect(self._on_hover)
        lv.addWidget(self.view, 1)
        bar = QFrame()
        bar.setObjectName("topbar")
        bh = QHBoxLayout(bar)
        bh.setContentsMargins(12, 6, 12, 6)
        for name, yaw in (("Front", 0.0), ("Side", 90.0), ("3/4", 40.0), ("Back", 180.0)):
            b = QPushButton(name)
            b.clicked.connect(lambda _=False, y=yaw: self.look(y))
            bh.addWidget(b)
        fb = QPushButton("Frame")
        fb.setToolTip("Fit the whole figure in the view (F)")
        fb.clicked.connect(lambda: self.look(None))
        bh.addWidget(fb)
        bh.addStretch(1)
        self.before_b = QPushButton("Hold: before")
        self.before_b.setToolTip("Hold to see the figure as it was (before every edit). B on the keyboard does the "
                                 "same.")
        self.before_b.pressed.connect(lambda: self.show_before(True))
        self.before_b.released.connect(lambda: self.show_before(False))
        bh.addWidget(self.before_b)
        self.speed = label("", "dim")
        bh.addWidget(self.speed)
        lv.addWidget(bar)
        self.jobbar = JobBar()
        lv.addWidget(self.jobbar)
        outer.addWidget(left, 1)
        panel = QFrame()
        panel.setObjectName("panel")
        panel.setFixedWidth(PANEL_W)
        pv = QVBoxLayout(panel)
        pv.setContentsMargins(14, 12, 14, 12)
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setFrameShape(QFrame.Shape.NoFrame)
        sc.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget()
        self.panel = QVBoxLayout(body)
        self.panel.setContentsMargins(0, 0, 6, 0)
        self.panel.setSpacing(8)
        sc.setWidget(body)
        pv.addWidget(sc, 1)
        outer.addWidget(panel)
        self._build_panel()
        self._enable(False)
        self._tick = QTimer(self, interval=1000, timeout=self._show_speed)
        self._tick.start()

    # ------------------------------------------------------------------------------ panel
    def _build_panel(self):
        ValueSlider, Group = _widgets()
        g = Group("Brush", "Left button paints on the figure. Right button turns it, middle (or Shift + right) "
                           "moves it, the wheel zooms.")
        grid = QGridLayout()
        grid.setSpacing(4)
        self.tool_group = QButtonGroup(self)
        self.tool_group.setExclusive(True)
        for i, (key, name) in enumerate(BRUSHES):
            b = QPushButton(name)
            b.setCheckable(True)
            b.setProperty("tool", key)
            if key == "grab":
                b.setChecked(True)
            self.tool_group.addButton(b)
            b.setMinimumWidth(0)
            b.setStyleSheet("padding: 5px 2px;")
            b.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            grid.addWidget(b, i // 4, i % 4)
        self.tool_group.buttonClicked.connect(lambda b: self.set_tool(b.property("tool")))
        w = QWidget()
        w.setLayout(grid)
        g.add(w)
        self.size_s = g.add(ValueSlider("Size", 0.5, 20.0, 4.0, 0.5, "{:.1f} cm",
                                        "How far the brush reaches, in centimetres on the figure."))
        self.strength_s = g.add(ValueSlider("Strength", 0.05, 1.0, 0.6, 0.05, "{:.2f}",
                                            "How much each dab does (Grab: how closely the surface follows)."))
        self.soft_s = g.add(ValueSlider("Soft edge", 0.05, 1.0, 0.8, 0.05, "{:.2f}",
                                        "1: the brush eases out from its centre; low: a hard brush with a thin "
                                        "soft rim."))
        self.sym = g.add(QCheckBox("Symmetry (the same on the other side)"))
        self.sym.setChecked(True)
        self.tool_note = g.add(label("", "dim", wrap=True))
        self.clone_note = g.add(label("Heal and Clone: Alt + click where the skin is taken from, then paint.",
                                      "dim", wrap=True))
        self.panel.addWidget(g)
        # along a bone
        g = Group("Along a bone", "Proportion by named region: the joints and every animation move with a length "
                                  "change.")
        self.region = QComboBox()
        self.region.currentIndexChanged.connect(self._region_changed)
        g.add(self.region)
        self.show_region = g.add(QCheckBox("Show the region (cyan, as strong as the rig holds it)"))
        self.show_region.toggled.connect(self._region_changed)
        self.amount_s = g.add(ValueSlider("Amount", 1.0, 30.0, 5.0, 1.0, "{:.0f} %",
                                          "How much each press changes the region."))
        row = QWidget()
        rl = QGridLayout(row)
        rl.setContentsMargins(0, 0, 0, 0)
        for i, (txt, tool, sign) in enumerate((("Shorter", "length", -1), ("Longer", "length", 1),
                                               ("Narrower", "width", -1), ("Wider", "width", 1))):
            b = QPushButton(txt)
            b.clicked.connect(lambda _=False, t=tool, s=sign: self.region_step(t, s))
            rl.addWidget(b, i // 2, i % 2)
        g.add(row)
        self.which = QComboBox()
        for txt, key in (("Narrow / widen all round", "all"), ("Left-right only", "side"),
                         ("Front-back only", "front")):
            self.which.addItem(txt, key)
        g.add(self.which)
        from ..engine.figure.tools import METHODS
        g.add(label("Length: " + METHODS["length"][0] + " Weak at: " + METHODS["length"][1], "dim", wrap=True))
        g.add(label("Width: " + METHODS["width"][0] + " Weak at: " + METHODS["width"][1], "dim", wrap=True))
        self.panel.addWidget(g)
        # proportions by target
        from ..engine.figure.proportion import METHODS as PRM
        g = Group("Proportions", "Set a measure to a number; the change that gets there is worked out and "
                                 "measured (the neck by its length, height by the legs or torso).")
        self.prop_m = QComboBox()
        for txt, key in (("Neck length, in heads", "neck"), ("Height, in heads", "heads_tall"),
                         ("Shoulder width, in heads", "shoulders"), ("Head width / height", "head_ratio"),
                         ("Neck width / jaw width", "neck_to_jaw")):
            self.prop_m.addItem(txt, key)
        self.prop_m.currentIndexChanged.connect(self._prop_now)
        g.add(self.prop_m)
        self.prop_to = QDoubleSpinBox()
        self.prop_to.setDecimals(2)
        self.prop_to.setRange(0.05, 12.0)
        self.prop_to.setSingleStep(0.05)
        self.prop_how = QComboBox()
        self.prop_how.addItem("by the legs", "legs")
        self.prop_how.addItem("by the torso", "torso")
        b = QPushButton("Set")
        b.clicked.connect(self.proportion_step)
        g.add(hbox(label("To"), self.prop_to, self.prop_how, b))
        self.prop_note = g.add(label("", "dim", wrap=True))
        g.add(label("Best for: " + PRM["proportion"][0] + " Weak at: " + PRM["proportion"][1], "dim", wrap=True))
        self.panel.addWidget(g)
        # eyes
        from ..engine.figure.eyes import COLOURS, METHODS as EYM
        g = Group("Eyes", "Centre both eyes in their openings, looking straight ahead and level; change the "
                          "colour of the iris.")
        b1, b2 = QPushButton("Check"), QPushButton("Centre and align")
        b1.clicked.connect(self.eyes_check)
        b2.clicked.connect(lambda: self._step({"tool": "eyes", "place": {}, "numbers": {}}, "Aligning the eyes..."))
        g.add(hbox(b1, b2))
        self.eye_col = QComboBox()
        for k in COLOURS:
            self.eye_col.addItem(k.capitalize(), k)
        self.eye_amt = ValueSlider("Amount", 10.0, 100.0, 85.0, 5.0, "{:.0f} %", "How far the iris moves to the "
                                   "new colour (the pattern of the iris is kept).")
        bc = QPushButton("Colour the iris")
        bc.clicked.connect(lambda: self._step({"tool": "eye_colour", "place": {}, "numbers": {
            "preset": self.eye_col.currentData(), "amount": round(self.eye_amt.value() / 100.0, 2)}},
            "Colouring the iris...", images=True))
        g.add(hbox(self.eye_col, bc))
        g.add(self.eye_amt)
        g.add(label("Align: " + EYM["eyes"][0] + " Weak at: " + EYM["eyes"][1], "dim", wrap=True))
        g.add(label("Colour: " + EYM["eye_colour"][0] + " Weak at: " + EYM["eye_colour"][1], "dim", wrap=True))
        self.panel.addWidget(g)
        # skin through clothes
        from ..engine.figure.cloth import METHODS as CLM
        g = Group("Skin through clothes", "Finds where the body pokes out through a garment and smooths it back "
                                          "under.")
        self.cover_which = QComboBox()
        self.cover_which.addItem("Lift the cloth", "cloth")
        self.cover_which.addItem("Press the skin in", "skin")
        b1, b2 = QPushButton("Find"), QPushButton("Fix all")
        b1.clicked.connect(self.cloth_find)
        b2.clicked.connect(lambda: self._step({"tool": "cover", "place": {}, "numbers": {
            "which": self.cover_which.currentData()}}, "Covering the skin..."))
        g.add(hbox(b1, b2, self.cover_which))
        g.add(label("Best for: " + CLM["cover"][0] + " Weak at: " + CLM["cover"][1], "dim", wrap=True))
        self.panel.addWidget(g)
        self._build_mend(Group, ValueSlider)
        # the line between two parts
        g = Group("Blend the line", "Evens the skin's colour where two parts meet (the head's mesh meeting the "
                                    "body's at the neck).")
        self.part_a, self.part_b = QComboBox(), QComboBox()
        g.add(hbox(self.part_a, label("and"), self.part_b))
        self.line_w = g.add(ValueSlider("Width", 0.5, 10.0, 4.0, 0.5, "{:.1f} cm",
                                        "How far each side of the line is blended."))
        b = QPushButton("Blend the line")
        b.clicked.connect(self.blend_line)
        g.add(b)
        from ..engine.figure.skin import METHODS as SKM
        g.add(label("Best for: " + SKM["blend_line"][0] + " Weak at: " + SKM["blend_line"][1], "dim", wrap=True))
        self.panel.addWidget(g)
        # measurements
        g = Group("Measurements", "Cyan measured, amber estimated. Against the figure-drawing guide.")
        self.meas = g.add(label("", None, wrap=True))
        self.meas.setTextFormat(Qt.TextFormat.RichText)
        self.panel.addWidget(g)
        # edits
        g = Group("Edits", "Every stroke and press, in order (kept beside the figure). White: by hand, amber: "
                           "command line, violet: Claude.")
        self.steps = QListWidget()
        self.steps.setMinimumHeight(140)
        g.add(self.steps)
        ub, rb = QPushButton("Undo"), QPushButton("Redo")
        ub.setToolTip("Undo the last step (Ctrl+Z)")
        rb.setToolTip("Redo the step undone last (Ctrl+Y)")
        ub.clicked.connect(lambda: self.undo_redo("undo"))
        rb.clicked.connect(lambda: self.undo_redo("redo"))
        g.add(hbox(ub, rb))
        self.panel.addWidget(g)
        self.panel.addWidget(honest_card(HONEST))
        self.panel.addStretch(1)
        self.set_tool("grab")

    # ------------------------------------------------------------------------------ mend (BUILD_PLAN_MEND.md)
    def _build_mend(self, Group, ValueSlider):
        from ..engine.figure import mend as MD
        M = MD.methods()
        self._mend_methods = M
        g = Group("Mend", "Check the figure: each fault found names the step that fixes it. Mend the ticked tries "
                          "each once and keeps it only when its fault reads better and nothing else reads worse.")
        b1, b2 = QPushButton("Check"), QPushButton("Mend the ticked")
        b1.clicked.connect(self.mend_check)
        b2.clicked.connect(self.mend_run)
        g.add(hbox(b1, b2))
        self.findings = QListWidget()
        self.findings.setMinimumHeight(120)
        self.findings.setWordWrap(True)
        self.findings.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        g.add(self.findings)
        self._found = []
        # one press each
        self.mend_note = label("", "dim", wrap=True)
        grid = QGridLayout()
        grid.setSpacing(4)
        presses = (("Even skin seams", "even_seams", {}, {}, True),
                   ("Heal spots", "heal_auto", {}, {}, True),
                   ("Match skin to face", "skin_match", {}, {}, True),
                   ("Take out green cast", "decast", {}, {"key": "green"}, True),
                   ("Close seam (region)", "close_seam", "region", {}, False),
                   ("Relax (region)", "relax", "region", {"strength": 0.6}, False),
                   ("Even both sides", "symmetry", "region_or_all", {"amount": 1.0}, False))
        for i, (txt, tool, place, nums, pics) in enumerate(presses):
            b = QPushButton(txt)
            best, weak = M.get(tool, ("", ""))
            b.setToolTip(f"Best for: {best}\nWeak at: {weak}")
            b.setMinimumWidth(0)
            b.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            b.clicked.connect(lambda _=False, t=tool, pl=place, n=nums, im=pics: self.mend_press(t, pl, n, im))
            grid.addWidget(b, i // 2, i % 2)
        w = QWidget()
        w.setLayout(grid)
        g.add(w)
        # turn a limb (the region chosen under Along a bone)
        self.turn_f, self.turn_a, self.turn_t = (self._deg_box(), self._deg_box(), self._deg_box())
        self.turn_garment = QCheckBox("Garment only")
        bt = QPushButton("Turn")
        bt.setToolTip("Best for: " + M["turn"][0] + "\nWeak at: " + M["turn"][1])
        bt.clicked.connect(self.turn_press)
        g.add(hbox(label("Forward"), self.turn_f, label("Apart"), self.turn_a))
        g.add(hbox(label("Twist"), self.turn_t, self.turn_garment, bt))
        self.pose_deg = self._deg_box(0.0, 120.0)
        self.pose_deg.setValue(45.0)
        bp = QPushButton("Set arms")
        bp.setToolTip("Best for: " + M["pose_match"][0] + "\nWeak at: " + M["pose_match"][1])
        bp.clicked.connect(lambda: self.mend_press("pose_match", {}, {"apart_deg": round(self.pose_deg.value(), 1)},
                                                   False))
        g.add(hbox(label("Arms from the body"), self.pose_deg, bp))
        self.mass_cm = QDoubleSpinBox()
        self.mass_cm.setRange(-10.0, 10.0)
        self.mass_cm.setSingleStep(0.5)
        self.mass_cm.setDecimals(1)
        self.mass_cm.setSuffix(" cm")
        bm = QPushButton("Mass (region)")
        bm.setToolTip("Best for: " + M["mass"][0] + "\nWeak at: " + M["mass"][1])
        bm.clicked.connect(lambda: self.mend_press("mass", "region", {"cm": round(self.mass_cm.value(), 2)}, False))
        bf = QPushButton("Fit to a picture...")
        bf.setToolTip("Best for: " + M["fit_outline"][0] + "\nWeak at: " + M["fit_outline"][1])
        bf.clicked.connect(self.fit_press)
        g.add(hbox(self.mass_cm, bm, bf))
        g.add(self.mend_note)
        self.panel.addWidget(g)

    @staticmethod
    def _deg_box(lo: float = -90.0, hi: float = 90.0):
        b = QDoubleSpinBox()
        b.setRange(lo, hi)
        b.setDecimals(1)
        b.setSingleStep(1.0)
        b.setSuffix(" °")
        return b

    def _note_method(self, tool):
        best, weak = self._mend_methods.get(tool, ("", ""))
        if best:
            self.mend_note.setText(f"{tool}: best for: {best} Weak at: {weak}")

    def mend_press(self, tool, place, numbers, pictures):
        if self.fig is None:
            return
        pl = {}
        if place in ("region", "region_or_all"):
            r = self.region.currentData()
            if r:
                pl["region"] = r
            elif place == "region":
                self.jobbar.say("Choose a region under Along a bone first.", T.AMBER)
                return
        n = dict(numbers)
        if tool in ("mass",) and self.sym.isChecked():
            n["symmetry"] = True
        self._note_method(tool)
        self._step({"tool": tool, "place": pl, "numbers": n}, f"{tool}...", images=pictures)

    def turn_press(self):
        r = self.region.currentData()
        if self.fig is None or not r:
            self.jobbar.say("Choose a limb under Along a bone first.", T.AMBER)
            return
        n = {k: round(b.value(), 1) for k, b in (("forward", self.turn_f), ("apart", self.turn_a),
                                                 ("twist", self.turn_t)) if b.value()}
        if not n:
            self.jobbar.say("Give a turn in degrees (forward, apart or twist).", T.AMBER)
            return
        if self.sym.isChecked():
            n["symmetry"] = True
        place = {"region": r}
        if self.turn_garment.isChecked():
            from ..engine.figure import seams as SE
            gp = SE.garment_parts(self.fig)
            if not gp:
                self.jobbar.say("No garment part is named as one (costume, dress ...).", T.AMBER)
                return
            place["parts"] = sorted({self.fig.parts[k].mesh_name for k in gp})
        self._note_method("turn")
        self._step({"tool": "turn", "place": place, "numbers": n}, "Turning...")

    def fit_press(self):
        if self.fig is None:
            return
        path, _ = QFileDialog.getOpenFileName(self, "The character's front picture", os.path.dirname(self.fig.path),
                                              "Pictures (*.png *.jpg *.jpeg *.tif *.tiff)")
        if not path:
            return
        self._note_method("fit_outline")
        self._step({"tool": "fit_outline", "place": {"picture": path}, "numbers": {}}, "Fitting to the picture...")

    def mend_check(self):
        if self.fig is None:
            return
        from ..engine.figure import mend as MD
        st = self.st

        def work(progress, cancel):
            progress(0.1, "Checking the figure (skin pictures, seams, clothes, sleeves, eyes, tone)...")
            return MD.check(st, tone=True)

        def ok(data):
            self._show_findings(data["findings"])
            n = sum(1 for f in data["findings"] if f.get("mend"))
            self.jobbar.say(f"{len(data['findings'])} finding(s), {n} with a mend (ticked).",
                            T.CYAN if not data["findings"] else T.AMBER)

        def fail(err, cancelled):
            self.jobbar.say(f"Check: {err}", T.AMBER)
        self.jobbar.start(work, ok, fail, text="Checking...")

    def _show_findings(self, found):
        self._found = list(found)
        self.findings.clear()
        for f in self._found:
            m = f.get("mend")
            it = QListWidgetItem((f"{m['tool']}: " if m else "look: ") + f["what"])
            it.setToolTip(f["what"] + (f"\nMend: {m['tool']}" if m else "\nNo mend: a person looks")
                          + (f"\nOr the command: {f['command']}" if f.get("command") else ""))
            it.setForeground(QColor(T.RED if f.get("verdict") == "redo" else T.AMBER))
            if m:
                it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                it.setCheckState(Qt.CheckState.Checked)
            self.findings.addItem(it)

    def mend_run(self):
        if self.fig is None:
            return
        chosen = [f for i, f in enumerate(self._found) if f.get("mend")
                  and self.findings.item(i).checkState() == Qt.CheckState.Checked]
        if not chosen:
            self.jobbar.say("Nothing ticked: press Check first.", T.AMBER)
            return
        from ..engine.figure import mend as MD
        st = self.st

        def work(progress, cancel):
            progress(0.05, f"Trying {len(chosen)} mend(s), each checked again...")
            return MD.run(st, chosen)

        def ok(rep):
            for step in rep["kept"]:
                self._commit(step)
            self._redraw(all_images=True)
            back = [t for t in rep["tried"] if not t.get("kept")]
            self.jobbar.say(f"Kept {len(rep['kept'])} step(s)" + (f"; taken back {len(back)}: " + "; ".join(
                f"{t['finding']} ({t.get('why')})" for t in back[:3]) if back else "."),
                T.CYAN if not back else T.AMBER)
            fixed = {t["finding"] for t in rep["tried"] if t.get("kept")}
            self._show_findings([f for f in self._found if f["finding"] not in fixed])

        def fail(err, cancelled):
            self.jobbar.say(f"Mend: {err}", T.AMBER)
        self.jobbar.start(work, ok, fail, text="Mending...")

    def _enable(self, on: bool):
        for w in (self.export_b, self.before_b):
            w.setEnabled(on)

    def set_tool(self, key: str):
        from ..engine.figure.skin import METHODS as SKM
        from ..engine.figure.tools import METHODS
        self.tool = key
        k = "inflate" if key == "deflate" else key
        best, weak = (METHODS.get(k) or SKM.get(k) or ("", ""))
        self.tool_note.setText(f"Best for: {best}\nWeak at: {weak}")
        self.clone_note.setVisible(key in ("heal", "clone"))
        self.sym.setEnabled(key not in SKIN)

    # ------------------------------------------------------------------------------ opening
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() and any(u.toLocalFile().lower().endswith(".glb") for u in e.mimeData().urls()):
            e.acceptProposedAction()

    def dropEvent(self, e):
        for u in e.mimeData().urls():
            p = u.toLocalFile()
            if p.lower().endswith(".glb"):
                self.open(p)
                break

    def choose(self):
        start = self.settings.get("figure_folder") or ""
        p, _ = QFileDialog.getOpenFileName(self, "Open a figure", start, "Figures (*.glb)")
        if p:
            self.open(p)

    def open(self, path: str):
        from ..engine.figure import editlist as EL, glb as FG

        def work(progress, cancel):
            progress(0.05, "Reading the figure...")
            fig = FG.Figure(path)
            edits = EL.EditList(path, fig)
            edits.check_layout(fig)
            done = edits.done()
            progress(0.2, f"Working out {len(done)} edit(s)..." if done else "Finding the regions...")
            st, _ = EL.replay(fig, done, lambda f, m: progress(0.2 + 0.7 * f, m))
            st.regions()
            return fig, edits, st

        def ok(r):
            self.fig, self.edits, self.st = r
            self.settings.set("figure_folder", os.path.dirname(path))
            self.title.setText(f"Figure · {os.path.basename(path)}")
            self._fill_regions()
            self._fill_parts()
            self._redraw(all_images=True, new=True)
            self.look(0.0)
            self._fill_steps()
            self._measure()
            self._enable(True)
            self._prop_now()
            said = (f"{self.fig.N:,} points in {len(self.fig.parts)} parts, {len(self.fig.joints)} joints, "
                    f"{len(self.edits.done())} edit(s) so far.")
            try:                                          # every figure should start with its eyes centred
                from ..engine.figure import eyes as EY
                er = EY.report(self.st)
                off = [e for e in er["eyes"] if abs(e["turned_in_deg"]) > 1.0 or abs(e["up_deg"]) > 1.0] or \
                    abs(er.get("height_difference_m") or 0) > 0.0005
            except ValueError:
                off = False                               # no eyes found: nothing to say
            except Exception as e:                        # noqa: BLE001
                report_problem("Figure: checking the eyes on open", e)
                off = False
            if off:
                self.jobbar.say(said + " The eyes are not centred: Eyes > Centre and align.", T.AMBER)
            else:
                self.jobbar.say(said, T.CYAN)

        def fail(err, cancelled):
            self.jobbar.say("Stopped." if cancelled else f"Could not open the figure: {err}", T.RED)
        self.jobbar.start(work, ok, fail, text="Opening the figure...")

    def _fill_regions(self):
        from ..engine.figure import regions as RG
        regs = self.st.regions()
        self.region.blockSignals(True)
        self.region.clear()
        for r in regs.names:
            if r in regs.axes or r.startswith("mark:"):
                self.region.addItem(RG.NAMES_PLAIN.get(r, r.replace("mark:", "mark ")), r)
        i = self.region.findData("neck")
        self.region.setCurrentIndex(max(i, 0))
        self.region.blockSignals(False)

    def _fill_parts(self):
        names = []
        for p in self.fig.parts:
            if p.mesh_name not in names:
                names.append(p.mesh_name)
        for cb, want in ((self.part_a, "head"), (self.part_b, "body")):
            cb.clear()
            for n in names:
                cb.addItem(n)
            hit = [i for i, n in enumerate(names) if want in n.lower()]
            if hit:
                cb.setCurrentIndex(hit[0])

    # ------------------------------------------------------------------------------ drawing
    def _normals(self, X):
        """The figure's own normals turned by the change of shape (as the export writes them)."""
        from ..engine.figure.glb import _rotation_between, smooth_normals
        fig = self.fig
        if X is fig.X or np.array_equal(X, fig.X):
            return fig.normals0
        N0 = getattr(self, "_N0", None)
        if N0 is None:
            N0 = self._N0 = smooth_normals(fig.X, fig.weld, fig.U, fig.TU)
        N1 = smooth_normals(X, fig.weld, fig.U, fig.TU)
        R = _rotation_between(N0, N1)
        n = np.einsum("nij,nj->ni", R[fig.weld], fig.normals0)
        bad = ~np.any(fig.normals0 != 0, axis=1)
        n[bad] = N1[fig.weld][bad]
        return n

    def _local(self, X, moved: np.ndarray):
        """Normals made again only round the points that moved (and the view patched there)."""
        from ..engine.figure.glb import _rotation_between, smooth_normals
        from ..engine.figure.tools import local_normals
        fig = self.fig
        rows = np.nonzero(moved)[0]
        if not len(rows):
            return
        ids = np.unique(fig.weld[rows])
        on = np.zeros(fig.U, bool)
        on[ids] = True
        ring = np.unique(fig.TU[on[fig.TU].any(1)].ravel())
        N0 = getattr(self, "_N0", None)
        if N0 is None:
            N0 = self._N0 = smooth_normals(fig.X, fig.weld, fig.U, fig.TU)
        Pu = np.zeros((fig.U, 3))
        Pu[fig.weld] = X
        N1 = local_normals(fig, Pu, ring)
        Rr = _rotation_between(N0[ring], N1)
        Rfull = np.zeros((fig.U, 3, 3))
        Rfull[ring] = Rr
        on[:] = False
        on[ring] = True
        pts = np.nonzero(on[fig.weld])[0]
        n = np.einsum("nij,nj->ni", Rfull[fig.weld[pts]], fig.normals0[pts])
        if getattr(self, "_disp_N", None) is None or len(self._disp_N) != len(X):
            self._disp_N = self._normals(X)
        self._disp_N[pts] = n
        self.view.update_rows(np.union1d(rows, pts), X, self._disp_N)

    def _redraw(self, all_images=False, new=False):
        if self.fig is None:
            return
        X = self.fig.X if self._before else self.st.X
        images = {} if self._before else dict(self.st.images)
        N = self._normals(X)
        if not self._before:
            self._disp_N = N.copy()
        self.view.tint_on = self._tint() is not None
        if new:
            self.view.set_figure(self.fig, X, N, images)
            return
        self.view.set_geometry(X, N, self._tint())
        shown = getattr(self, "_shown_images", set())
        for im in set(images) | shown:
            self.view.set_image(im, images.get(im) if im in images else self.fig.image_array(im))
        self._shown_images = set(images)

    def _tint(self):
        """The chosen region, tinted cyan by how much each point belongs to it, when asked."""
        if self.fig is None or not self.show_region.isChecked() or self._before:
            return None
        r = self.region.currentData()
        regs = self.st.regions()
        return regs.weight(r) if r in regs.names else None

    def show_before(self, on: bool):
        if self.fig is None or self._before == on:
            return
        self._before = on
        self._redraw()
        self.before_b.setText("Showing: before" if on else "Hold: before")

    def keyPressEvent(self, e):
        if e.key() == Qt.Key.Key_B and not e.isAutoRepeat():
            self.show_before(True)
        elif e.key() == Qt.Key.Key_F:
            self.look(None)
        elif e.key() == Qt.Key.Key_Z and e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.undo_redo("undo")
        elif e.key() == Qt.Key.Key_Y and e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.undo_redo("redo")
        else:
            super().keyPressEvent(e)

    def keyReleaseEvent(self, e):
        if e.key() == Qt.Key.Key_B and not e.isAutoRepeat():
            self.show_before(False)
        else:
            super().keyReleaseEvent(e)

    def look(self, yaw):
        if self.fig is None:
            return
        X = self.st.X
        self.view.cam.front = self.st.regions().front
        self.view.cam.frame(X.min(0), X.max(0), yaw)
        if yaw is not None:
            self.view.cam.pitch = 5.0
        self.view._fallback = None
        self.view.update()

    def _show_speed(self):
        ms = self.view.frame_ms[-30:]
        if ms and self.fig is not None:
            self.speed.setText(f"{np.median(ms):.0f} ms a frame")

    # ------------------------------------------------------------------------------ the brush
    def _radius(self) -> float:
        return float(self.size_s.value()) / 100.0

    def _numbers(self) -> dict:
        n = {"radius": round(self._radius(), 5), "strength": round(float(self.strength_s.value()), 3),
             "soft": round(float(self.soft_s.value()), 3)}
        if self.tool not in SKIN and self.sym.isChecked():
            n["symmetry"] = True
        if self.tool == "deflate":
            n["strength"] = -n["strength"]
        return n

    def _on_hover(self, d):
        """The brush outline under the pointer, looked up at most every 40 ms (picking is done on the CPU)."""
        if self.fig is None:
            return
        self._hover_at = d
        if not hasattr(self, "_htimer"):
            self._htimer = QTimer(self, singleShot=True, interval=40, timeout=self._hover_now)
        if not self._htimer.isActive():
            self._htimer.start()

    def _hover_now(self):
        d = getattr(self, "_hover_at", None)
        if d is None or self.fig is None:
            return
        hit = self.view.pick(d["x"], d["y"])
        self.view.cursor = (hit[1], self._radius(), T.AMBER if self.tool in SKIN else T.CYAN) if hit else None
        self.view.update()

    def _on_stroke(self, kind, d):
        if self.fig is None or self._before:
            return
        try:
            if kind == "press":
                self._press(d)
            elif kind == "move" and self._stroke is not None:
                self._move(d)
            elif kind == "release" and self._stroke is not None:
                self._release()
        except Exception as e:                            # noqa: BLE001  (a fault of ours: reported, the stroke dropped)
            self._stroke = None
            msg = report_problem("Figure: a brush stroke", e)
            self.jobbar.say(f"That stroke could not be made ({e}). " + (f"Error report: {msg}" if msg else ""),
                            T.RED)

    def _press(self, d):
        hit = d.get("pick")
        if hit is None:
            return
        p = np.asarray(hit[1], float)
        if self.tool in ("heal", "clone") and d.get("alt"):
            self._source = p
            self.jobbar.say("Source set: now paint where the skin should go.", T.AMBER)
            return
        if self.tool in ("heal", "clone") and getattr(self, "_source", None) is None:
            self.jobbar.say("Alt + click first where the skin is taken from.", T.AMBER)
            return
        from ..engine.figure import tools as TL
        if self.tool == "grab":
            st = self.st
            c = st.X[TL._nearest(st, p)]
            R = self._radius()
            n = self._numbers()
            centres = [(c, np.array([1.0, 1.0, 1.0]))]
            if n.get("symmetry"):
                m = TL._mirror_x(st, c)
                if abs(m[0] - c[0]) > 0.25 * R:
                    centres.append((m, np.array([-1.0, 1.0, 1.0])))
            idx = np.unique(np.concatenate([TL._within(st.X, cc, R) for cc, _ in centres]))
            ws = [(TL.falloff(np.linalg.norm(st.X[idx] - cc, axis=1) / R, n["soft"]), flip) for cc, flip in centres]
            self._stroke = {"tool": "grab", "c": c, "X0": st.X.copy(), "idx": idx, "ws": ws, "move": np.zeros(3),
                            "n": n, "start": (d["x"], d["y"])}
        else:
            self._stroke = {"tool": self.tool, "path": [p], "n": self._numbers(),
                            "off": (self._source - p) if self.tool in ("heal", "clone") else None}
            self._dab(p)

    def _move(self, d):
        s = self._stroke
        if s["tool"] == "grab":
            from ..engine.figure import tools as TL
            k = self.view.cam.world_per_pixel(s["c"], self.view.height())
            _, _, r, u = self.view.cam.basis()
            mv = (r * d["dx"] - u * d["dy"]) * k * s["n"]["strength"]
            R, soft = s["n"]["radius"], s["n"]["soft"]
            cap = 0.6 * R * max(soft, 0.25)
            m = float(np.linalg.norm(mv))
            if m > cap:
                mv *= cap / m
            s["move"] = mv / max(s["n"]["strength"], 1e-9)
            X = self.st.X
            idx = s["idx"]
            X[idx] = s["X0"][idx]
            for f, flip in s["ws"]:
                X[idx] += f[:, None] * (mv * flip)[None]
            # a small reach gets its shading made again while dragging; a big one on release
            if len(idx) < 15000:
                moved = np.zeros(len(X), bool)
                moved[idx] = True
                self._local(X, moved)
            else:
                self.view.update_rows(idx, X, self._disp_N)
            self.view.cursor = (X[idx[int(np.argmax(s["ws"][0][0]))]] if len(idx) else s["c"], R, T.CYAN)
            return
        hit = self.view.pick(d["x"], d["y"])
        if hit is None:
            return
        p = np.asarray(hit[1], float)
        if np.linalg.norm(p - s["path"][-1]) < 0.35 * s["n"]["radius"]:
            return
        s["path"].append(p)
        self._dab(p)

    def _dab(self, p):
        """One dab of a painting stroke, at once (the whole stroke is kept as one step on release)."""
        from ..engine.figure import editlist as EL, skin as SK, tools as TL
        s = self._stroke
        tool = "inflate" if s["tool"] == "deflate" else s["tool"]
        place = {"path": [list(map(float, p))]}
        if s.get("off") is not None:
            place["source"] = list(map(float, p + s["off"]))
        step = {"tool": tool, "place": place, "numbers": s["n"]}
        before = self.st.X.copy() if tool not in SKIN else None
        (TL.HANDLERS.get(tool) or SK.HANDLERS[tool])(self.st, step)
        if tool in SKIN:
            for im, arr in self.st.images.items():
                self.view.set_image(im, arr)
        else:
            self._local(self.st.X, np.any(self.st.X != before, axis=1))
        del EL

    def _release(self):
        s, self._stroke = self._stroke, None
        if s["tool"] == "grab":
            if np.linalg.norm(s["move"]) < 1e-7:
                self.st.X = s["X0"]
                return
            self.st.X = s["X0"]                           # the real step, from where it started
            step = {"tool": "grab", "place": {"at": [float(x) for x in s["c"]]},
                    "numbers": dict(s["n"], move=[round(float(x), 6) for x in s["move"]])}
            from ..engine.figure import editlist as EL
            EL.apply_step(self.st, step)
            self._commit(step)
            self._local(self.st.X, np.any(self.st.X != s["X0"], axis=1))
            return
        tool = "inflate" if s["tool"] == "deflate" else s["tool"]
        place = {"path": [[round(float(x), 6) for x in p] for p in s["path"]]}
        if s.get("off") is not None:
            place["source"] = [round(float(x), 6) for x in (s["path"][0] + s["off"])]
        self.st.steps += 1
        self.st.invalidate()
        self._commit({"tool": tool, "place": place, "numbers": s["n"]})

    def _commit(self, step):
        """A step made by hand: into the list beside the figure, at once."""
        self.edits.add(step["tool"], step["place"], step["numbers"], "hand")
        try:
            self.edits.save()
        except OSError as e:
            self.jobbar.say(f"The edit list could not be saved beside the figure ({e}). The edit stays on screen; "
                            f"save by exporting.", T.AMBER)
        self._fill_steps()
        self._measure_later()

    # ------------------------------------------------------------------------------ region and line tools
    def _region_changed(self, *_):
        if self.fig is None:
            return
        t = self._tint()
        self.view.tint_on = t is not None
        if getattr(self, "_disp_N", None) is not None:
            self.view.set_geometry(self.st.X, self._disp_N, t)

    def region_step(self, tool: str, sign: int):
        if self.fig is None:
            return
        from ..engine.figure import editlist as EL
        r = self.region.currentData()
        n = {"amount": round(sign * float(self.amount_s.value()) / 100.0, 4)}
        if self.sym.isChecked():
            n["symmetry"] = True
        if tool == "width":
            n["which"] = self.which.currentData()
        step = {"tool": tool, "place": {"region": r}, "numbers": n}
        try:
            EL.apply_step(self.st, step)
        except ValueError as e:
            self.jobbar.say(str(e), T.AMBER)
            return
        self._commit(step)
        self._redraw()

    def blend_line(self):
        if self.fig is None:
            return
        from ..engine.figure import editlist as EL
        a, b = self.part_a.currentText(), self.part_b.currentText()
        if a == b:
            self.jobbar.say("Choose two different parts.", T.AMBER)
            return
        step = {"tool": "blend_line", "place": {"parts": [a, b]},
                "numbers": {"width": round(float(self.line_w.value()) / 100.0, 4), "strength": 1.0}}
        st = self.st

        def work(progress, cancel):
            progress(0.1, f"Blending the line between {a} and {b}...")
            return EL.apply_step(st, step)

        def ok(r):
            self._commit(step)
            self._redraw()
            self.jobbar.say(f"Blended {r['texels']:,} texels along {r['line_points']} points of the line.", T.CYAN)

        def fail(err, cancelled):
            self.jobbar.say(f"Blend the line: {err}", T.AMBER)
        self.jobbar.start(work, ok, fail, text="Blending the line...")

    def _step(self, step, text, images=False, after=None):
        """A press that runs a whole step (eyes, clothes, proportions) as a job, then lists it."""
        if self.fig is None:
            return
        from ..engine.figure import editlist as EL
        st = self.st

        def work(progress, cancel):
            progress(0.1, text)
            return EL.apply_step(st, step)

        def ok(r):
            self._commit(step)
            self._redraw(all_images=images)
            self.jobbar.say(self._said(step["tool"], r), T.CYAN)
            if after:
                after(r)

        def fail(err, cancelled):
            self.jobbar.say(f"{step['tool']}: {err}", T.AMBER)
        self.jobbar.start(work, ok, fail, text=text)

    @staticmethod
    def _said(tool, r) -> str:
        if tool == "eyes":
            return " ".join(r.get("after", {}).get("notes", [])) or "The eyes are aligned."
        if tool == "eye_colour":
            return f"The iris is now {r.get('preset', 'changed')}. " + " ".join(r.get("notes", []))
        if tool == "cover":
            left = len(r.get("spots_left", []))
            return (f"Moved {r['moved_points']:,} points over {r['poke_points_found']} that came through. "
                    + ("None left." if not left else f"{left} spot(s) still close: try Press the skin in."))
        if tool == "proportion":
            return (f"{r['measure']}: {r['before']} → {r['after']} (wanted {r['target']}). " + r.get("note", ""))
        if tool == "even_seams" and isinstance(r.get("after"), dict):
            def mm(x):
                return x["longest_edge_mm"] if isinstance(x, dict) else x
            return ("Longest hard edge: " + "; ".join(f"{k} {mm(v)} → {mm(r['after'][k])} mm"
                                                      for k, v in r["before"].items()) + ". " + r.get("note", ""))
        if tool == "heal_auto":
            return f"Healed {sum(1 for x in r['spots'] if 'source' in x)} of {len(r['spots'])} spot(s)."
        if tool == "close_seam":
            return r.get("note") or f"The seam's gap {r['gap_before_mm']} → {r['gap_after_mm']} mm."
        if tool == "turn":
            return f"Turned {', '.join(r['regions'])}; {r['moved_points']:,} points moved."
        if tool == "pose_match":
            return "Arms: " + ", ".join(f"{k} {r['before_deg'][k]} → {r['after_deg'][k]}°" for k in r["after_deg"])
        if tool == "skin_match":
            return f"Skin tone: {r['verdict_before']} → {r['verdict_after']}."
        if tool == "decast":
            ps = r.get("pictures") or []
            return ("No dark cloth to take a cast out of." if not ps else "Cast toward the key: " + ", ".join(
                f"{p['tinted_share_before']:.0%} → {p['tinted_share_after']:.0%}" for p in ps))
        if tool in ("relax", "symmetry", "mass", "fit_outline"):
            return f"{tool}: done" + (f", at most {r['most_mm']} mm" if "most_mm" in r else "") + "."
        return "Done."

    def _prop_now(self, *_):
        if self.fig is None:
            return
        from ..engine.figure import proportion as PR
        key = self.prop_m.currentData()
        self.prop_how.setVisible(key == "heads_tall")
        try:
            v = PR.value(self.st, key)
        except Exception as e:                            # noqa: BLE001
            report_problem("Figure: reading a proportion", e)
            v = None
        if v is None:
            self.prop_note.setText("This measure cannot be read on this figure.")
            return
        self.prop_to.setValue(v)
        self.prop_note.setText(f"Now {v:.2f}.")

    def proportion_step(self):
        n = {"to": round(float(self.prop_to.value()), 3)}
        if self.prop_m.currentData() == "heads_tall":
            n["how"] = self.prop_how.currentData()
        self._step({"tool": "proportion", "place": {"measure": self.prop_m.currentData()}, "numbers": n},
                   "Working out the change...", after=lambda r: self._prop_now())

    def eyes_check(self):
        if self.fig is None:
            return
        from ..engine.figure import eyes as EY
        try:
            r = EY.report(self.st)
        except ValueError as e:
            self.jobbar.say(str(e), T.AMBER)
            return
        except Exception as e:                            # noqa: BLE001
            report_problem("Figure: checking the eyes", e)
            self.jobbar.say(f"The eyes could not be checked ({e}).", T.AMBER)
            return
        self.jobbar.say(" ".join(r["notes"]), T.AMBER if len(r["notes"]) > 1 or "same way" not in r["notes"][0]
                        else T.CYAN)

    def cloth_find(self):
        if self.fig is None:
            return
        from ..engine.figure import cloth as CL
        try:
            sp = CL.pokes(self.st, None)["spots"]
        except ValueError as e:
            self.jobbar.say(str(e), T.AMBER)
            return
        except Exception as e:                            # noqa: BLE001
            report_problem("Figure: finding skin through clothes", e)
            self.jobbar.say(f"The clothes could not be checked ({e}).", T.AMBER)
            return
        if not sp:
            self.jobbar.say("No skin comes through the clothes.", T.CYAN)
            return
        w = sp[0]
        self.jobbar.say(f"{len(sp)} spot(s) of skin through the clothes; the worst {1000 * w['through_m']:.1f} mm "
                        f"on {', '.join(w['parts'])}. Fix all smooths them under.", T.AMBER)

    # ------------------------------------------------------------------------------ edits
    def _fill_steps(self):
        self.steps.clear()
        for s in self.edits.steps:
            place = s.get("place") or {}
            where = place.get("region") or (",".join(place["parts"]) if place.get("parts") else "")
            nums = s.get("numbers") or {}
            amt = f" {100 * nums['amount']:+.0f}%" if "amount" in nums else ""
            it = QListWidgetItem(f"{s['n']}. {s['tool']} {where}{amt}  ({s.get('who', '')})")
            done = s.get("state", "done") == "done"
            it.setForeground(QColor(WHO_COLOUR.get(s.get("who"), T.TEXT) if done else T.DIM))
            if not done:
                f = it.font()
                f.setStrikeOut(True)
                it.setFont(f)
            self.steps.addItem(it)
        self.steps.scrollToBottom()

    def undo_redo(self, which: str):
        if self.fig is None:
            return
        from ..engine.figure import editlist as EL
        did = self.edits.undo() if which == "undo" else self.edits.redo()
        if not did:
            self.jobbar.say(f"Nothing to {which}.")
            return
        self.edits.save()
        fig, steps = self.fig, self.edits.done()

        def work(progress, cancel):
            st, _ = EL.replay(fig, steps, lambda f, m: progress(f, m))
            st.regions()
            return st

        def ok(st):
            self.st = st
            self._fill_steps()
            self._redraw()
            self._measure()

        self.jobbar.start(work, ok, None, text=f"{which.capitalize()}: working out the edits again...")

    # ------------------------------------------------------------------------------ measurements
    def _measure_later(self):
        if not hasattr(self, "_mtimer"):
            self._mtimer = QTimer(self, singleShot=True, interval=400, timeout=self._measure)
        self._mtimer.start()

    def _measure(self):
        if self.fig is None:
            return
        from ..engine.figure import measure as MS
        try:
            m = MS.measure(self.fig, self.st.X, self.st.regions(), self.st.joint_pos())
        except Exception as e:                            # noqa: BLE001
            report_problem("Figure: measuring", e)
            self.meas.setText("")
            return
        rows = []
        for it in m["items"]:
            col = {"cyan": T.CYAN, "amber": T.AMBER, "violet": T.VIOLET}[it["colour"]]
            v = it.get("value_m")
            val = (f"{100 * v:.1f} cm" if v is not None else "") + (
                f" ({it['share']:.2f})" if it.get("share") is not None and v is not None else
                f"{it['share']:.2f}" if it.get("share") is not None else "")
            rows.append(f"<span style='color:{col}'>{it['label']}: <b>{val}</b></span>")
        rows += [f"<span style='color:{T.TEXT}'>{v}</span>" for v in m["verdicts"]]
        self.meas.setText("<br>".join(rows))

    # ------------------------------------------------------------------------------ export
    def export(self):
        if self.fig is None:
            return
        from ..engine.figure import editlist as EL, glb as FG
        from ..engine.io.export import free_target
        fig, st = self.fig, self.st
        base = os.path.splitext(fig.path)[0]
        target = free_target(base + "_Studio.glb", fig.path)

        def work(progress, cancel):
            progress(0.2, "Writing the figure...")
            return FG.write(fig, EL.changes(st), target, {"edit_list": os.path.basename(self.edits.path)})

        def ok(rep):
            self.jobbar.say(f"Exported {os.path.basename(target)}: {rep['points_moved']:,} points moved, "
                            f"{rep['shapes_changed']} face shape(s), {rep['joints_moved']} joint(s), "
                            f"{rep['pictures_changed']} picture(s).", T.CYAN)
            self.status.emit(f"Exported {target}")

        def fail(err, cancelled):
            self.jobbar.say(f"Export failed: {err}", T.RED)
        self.jobbar.start(work, ok, fail, keep=True, text="Exporting...")
