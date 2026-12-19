"""Cut out the person: the Studio's window for a cut-out that decides (BUILD_PLAN_PORTRAIT.md section P.8).

Masks > Person > "Cut out..." opens it. The work is engine.person_cutout (local/cutout.py); this is only the window:
which model decides the edge (each with what it is best for and weak at, plan 23.1), how the edge is solved, the
result over a checkerboard or as the trimap (sure person cyan: measured; the edge band amber: estimated; the
background left as the photo, dimmed), the report (how sure the Studio was, and any warning), then:

* Save cut-out...: a full-size RGBA PNG named NAME_Cutout_Studio.png (rule 5: never the photo's own name);
* Use as the mask: the photo's Person mask becomes this decided cut-out (an adjustment Person mask is otherwise
  unchanged: a soft probability, as before).

Not built yet (P.8): the band-width slider and the + / - brushes that re-solve the band where painted.
"""
from __future__ import annotations

import os

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QDialog, QFileDialog, QHBoxLayout, QLabel, QPushButton,
                               QRadioButton, QVBoxLayout)

from .. import log as slog
from . import theme as T
from .common import label, report_problem, run_bg, to_qimage

log = slog.get("app.cutout")

PREVIEW = 900                                            # the preview's long edge, pixels


def model_choices() -> list:
    """(key, label, best for, weak at) for the models this PC has, best first: Tiny is the default (Bill, 2026-12-11:
    four times faster than Large and nearly the same on a portrait)."""
    from ..engine.local import cutout as cx
    from ..engine.local import sam
    have = sam.installed()
    out = []
    for key in ("tiny", "large"):
        if key in have:
            _, best, weak = cx.METHODS[f"sam-{key}"]
            out.append((key, f"SAM 2.1 {key.capitalize()}", best, weak))
    _, best, weak = cx.METHODS["classic"]
    out.append(("classic", "Classic (no model)", best, weak))
    return out


def checker(h: int, w: int, step: int = 12) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    c = ((yy // step + xx // step) % 2).astype(np.float32)
    return (0.32 + 0.1 * c)[..., None].repeat(3, 2)


def to_display(rgb_pp: np.ndarray) -> np.ndarray:
    """Display-referred linear ProPhoto -> sRGB 0..1 for the preview."""
    from ..engine.io.export import ExportSpec, to_output
    return to_output(np.ascontiguousarray(rgb_pp, np.float32), ExportSpec(format="png", bits=8)).astype(np.float32) / 255.0


def composite(rgb01: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """The cut-out over a checkerboard, uint8."""
    a = np.clip(alpha, 0.0, 1.0)[..., None]
    out = rgb01 * a + checker(*alpha.shape) * (1.0 - a)
    return (np.clip(out, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def trimap_view(rgb01: np.ndarray, maps: dict) -> np.ndarray:
    """Sure person cyan (measured), the band amber (estimated), sure background the photo dimmed, uint8."""
    h, w = rgb01.shape[:2]

    def fit(m):
        m = np.asarray(m, np.float32)
        if m.shape == (h, w):
            return m > 0.5
        from ..engine.imgops import resize_linear
        return resize_linear(m, w, h) > 0.5
    fg, band = fit(maps["fg"]), fit(maps["band"])
    out = rgb01 * 0.35
    cyan = np.array([0x22, 0xD3, 0xEE], np.float32) / 255.0
    amber = np.array([0xF5, 0x9E, 0x0B], np.float32) / 255.0
    out[fg] = rgb01[fg] * 0.55 + cyan * 0.45
    out[band] = rgb01[band] * 0.5 + amber * 0.5
    return (np.clip(out, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def describe(rep: dict | None) -> tuple[str, list]:
    """The report in plain words: (one line, the warnings)."""
    if not rep:
        return "No report.", []
    from ..engine.local import cutout as cx
    m = rep.get("method", "classic")
    name = cx.METHODS.get(m.split("+")[0], (m,))[0]
    line = (f"{name}; edge: {rep.get('edge', '')}. Kept {rep.get('coverage', 0):.0%} of the picture; the uncertain "
            f"edge is {rep.get('band_share', 0):.0%} of the person (smaller is surer).")
    return line, list(rep.get("warnings") or []) + list(rep.get("notes") or [])


class CutoutDialog(QDialog):
    """Masks > Person > Cut out... (the photo, its current settings and its path)."""
    use_as_mask = Signal(dict)                           # the decided Person shape, for the photo's mask

    def __init__(self, image, edit, path: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Cut out the person")
        self.resize(980, 860)
        self.image, self.edit, self.path = image, edit, path
        self.result = None
        self._token = 0
        v = QVBoxLayout(self)
        top = QHBoxLayout()
        self.model = QComboBox()
        for key, text, best, weak in model_choices():
            self.model.addItem(text, key)
            self.model.setItemData(self.model.count() - 1, f"Best for: {best}.\nWeak at: {weak}.", Qt.ItemDataRole.ToolTipRole)
        self.model.currentIndexChanged.connect(self._explain)
        self.edge = QComboBox()
        from ..engine.local import cutout as cx
        for key in ("guided", "closed-form"):
            _, best, weak = cx.METHODS[key]
            self.edge.addItem({"guided": "Guided (fast)", "closed-form": "Closed-form matting"}[key], key)
            self.edge.setItemData(self.edge.count() - 1, f"Best for: {best}.\nWeak at: {weak}.", Qt.ItemDataRole.ToolTipRole)
        self.edge.currentIndexChanged.connect(self._explain)
        self.go = QPushButton("Cut out")
        self.go.setToolTip("Find the person, draw their body's outline from the pose, decide the background and "
                           "solve the edge from the photo's own colours")
        self.go.clicked.connect(self.run)
        top.addWidget(label("Decided by"))
        top.addWidget(self.model)
        top.addWidget(label("Edge"))
        top.addWidget(self.edge)
        top.addStretch(1)
        top.addWidget(self.go)
        v.addLayout(top)
        self.about = label("", "dim", wrap=True)
        v.addWidget(self.about)
        views = QHBoxLayout()
        self.view_group = QButtonGroup(self)
        for i, text in enumerate(("Cut-out", "Trimap")):
            b = QRadioButton(text)
            b.setChecked(i == 0)
            self.view_group.addButton(b, i)
            views.addWidget(b)
        self.view_group.idToggled.connect(lambda *_: self._show())
        legend = QLabel(f"<span style='color:{T.CYAN}'>&#9632; sure person (measured)</span> &nbsp; "
                        f"<span style='color:{T.AMBER}'>&#9632; edge band (estimated)</span> &nbsp; "
                        f"<span style='color:{T.DIM}'>&#9632; background</span>")
        views.addStretch(1)
        views.addWidget(legend)
        v.addLayout(views)
        self.pic = QLabel("Press Cut out.")
        self.pic.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.pic.setMinimumSize(640, 560)
        v.addWidget(self.pic, 1)
        self.line = label("", wrap=True)
        v.addWidget(self.line)
        self.warn = QLabel("")
        self.warn.setWordWrap(True)
        self.warn.setStyleSheet(f"color: {T.AMBER};")
        v.addWidget(self.warn)
        bottom = QHBoxLayout()
        self.save = QPushButton("Save cut-out...")
        self.save.setToolTip("A full-size PNG with transparency, named after the photo with _Cutout_Studio")
        self.save.clicked.connect(self.save_full)
        self.use = QPushButton("Use as the mask")
        self.use.setToolTip("The photo's Person mask becomes this cut-out (sure person and background, a solved "
                            "edge) instead of the soft person probability")
        self.use.clicked.connect(self._use)
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        for b in (self.save, self.use):
            b.setEnabled(False)
        bottom.addStretch(1)
        bottom.addWidget(self.save)
        bottom.addWidget(self.use)
        bottom.addWidget(close)
        v.addLayout(bottom)
        self._explain()

    # -------------------------------------------------------------------------------------------- choices
    def _explain(self, *_):
        from ..engine.local import cutout as cx
        key = self.model.currentData()
        m = cx.METHODS["classic" if key == "classic" else f"sam-{key}"]
        e = cx.METHODS[self.edge.currentData()]
        self.about.setText(f"{self.model.currentText()}: best for {m[1]}; weak at {m[2]}.   "
                           f"Edge: best for {e[1]}; weak at {e[2]}.")

    # -------------------------------------------------------------------------------------------- work
    def run(self):
        from .. import engine as E
        self._token += 1
        tok = self._token
        model = self.model.currentData()
        model = None if model == "classic" else model
        edge = self.edge.currentData()
        img, e = self.image, self.edit
        long_edge = float(max(E.output_size(img, e)))
        scale = min(1.0, PREVIEW / long_edge)
        self.go.setEnabled(False)
        self.save.setEnabled(False)
        self.use.setEnabled(False)
        wait = "SAM is looking at the photo (Tiny about 15-30 s, Large about 2 minutes), then " if model else ""
        self.pic.setText(f"Working: {wait}the body outline, the decision and the edge...")

        def work():
            return E.person_cutout(img, e, model=model, edge=edge, scale=scale)

        def done(t, res):
            if t != tok:
                return
            self.go.setEnabled(True)
            if res is None:
                self.pic.setText("Nobody was found in this photo.")
                return
            self.result = dict(res, rgb01=to_display(res["rgb"]), model=model, edge=edge)
            self.save.setEnabled(True)
            self.use.setEnabled(True)
            line, warns = describe(res.get("report"))
            self.line.setText(line)
            self.warn.setText("\n".join(warns))
            self._show()

        def fail(t, msg):
            if t != tok:
                return
            self.go.setEnabled(True)
            self.pic.setText(f"The cut-out did not work: {msg}")
        run_bg(work, tok, done, fail)

    def _show(self):
        r = self.result
        if not r:
            return
        if self.view_group.checkedId() == 1 and r.get("maps"):
            arr = trimap_view(r["rgb01"], r["maps"])
        else:
            arr = composite(r["rgb01"], r["alpha"])
        pm = QPixmap.fromImage(to_qimage(arr))
        self.pic.setPixmap(pm.scaled(self.pic.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, ev):                          # noqa: N802 (Qt's name)
        super().resizeEvent(ev)
        self._show()

    # -------------------------------------------------------------------------------------------- results
    def _use(self):
        if self.result:
            self.use_as_mask.emit(dict(self.result["shape"]))
            self.accept()

    def save_full(self):
        if not self.result:
            return
        from ..engine.io.export import ExportSpec, export_name, free_target
        spec = ExportSpec(format="png", bits=8, space="srgb")
        start = os.path.join(os.path.dirname(self.path), export_name(self.path, spec, "Cutout"))
        dest, _ = QFileDialog.getSaveFileName(self, "Save the cut-out", start, "PNG with transparency (*.png)")
        if not dest:
            return
        if not dest.lower().endswith(".png"):
            dest += ".png"
        dest = free_target(dest, self.path)
        shape, img, e, src = dict(self.result["shape"]), self.image, self.edit, self.path
        self.save.setEnabled(False)
        self.line.setText("Saving the full-size cut-out...")

        def work():
            from .. import engine as E
            from ..cli_tools import write_rgba
            res = E.person_cutout(img, e, shape=shape, scale=1.0)
            write_rgba(dest, res["rgb"], res["alpha"], spec, E.export_metadata(img, e))
            return dest

        def done(_, p):
            self.save.setEnabled(True)
            self.line.setText(f"Saved: {p}")
            log.info("cut-out saved: %s", p)

        def fail(_, msg):
            self.save.setEnabled(True)
            self.line.setText(f"Saving did not work: {msg}")
        run_bg(work, None, done, fail, keep=True)


def open_for(window, image, edit, path, on_use) -> CutoutDialog | None:
    """Open the window for the photo; ``on_use(shape)`` when the person chooses "Use as the mask"."""
    try:
        d = CutoutDialog(image, edit, path, window)
        d.use_as_mask.connect(on_use)
        d.show()
        return d
    except Exception as exc:                             # noqa: BLE001 (a fault of the Studio: report it)
        report_problem("opening Cut out the person", exc)
        return None
