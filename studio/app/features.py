"""Optional features: the window with an Install button for each model the Studio can use but does not ship.

Bill, 2026-12-11: "make sure studio has a button for anything like that, that can be installed as a feature. Users
won't use the bat files." The work is engine/features.py (download, the converter's tools, convert and check); this
is only the window. Installing runs in the background (keep=True: closing the Studio asks first), one feature at a
time, with progress and every line the converter says. Closing this window does not stop an install; opening it
again shows where it is.
"""
from __future__ import annotations

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (QDialog, QFrame, QHBoxLayout, QLabel, QPlainTextEdit, QProgressBar, QPushButton,
                               QVBoxLayout)

from .. import log as slog
from ..engine import features as fx
from . import theme as T
from .common import label, run_bg

log = slog.get("app.features")

COLOURS = {"installed": T.GREEN, "downloaded": T.AMBER, "partly downloaded": T.AMBER, "not installed": T.DIM}
WORDS = {"installed": "Installed", "downloaded": "Downloaded, not set up yet",
         "partly downloaded": "Part downloaded", "not installed": "Not installed"}


class _Relay(QObject):
    line = Signal(str)
    progress = Signal(int, int)


class FeaturesDialog(QDialog):
    """Help > Optional features (the sidebar's "Optional features" button)."""
    changed = Signal()                                    # a feature was installed: menus that list models refresh

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Optional features")
        self.resize(760, 640)
        self.busy = None
        self.cancel_asked = False
        self.relay = _Relay()
        self.relay.line.connect(self._say)
        self.relay.progress.connect(self._progress)
        v = QVBoxLayout(self)
        v.addWidget(label("Models the Studio can use but are too big to ship. Each is downloaded from its maker's "
                          "page, set up for the Studio on this PC and checked. Photos never leave the PC; nothing is "
                          "written outside the Studio's folder.", None, wrap=True))
        self.rows = {}
        for f in fx.FEATURES:
            card = QFrame()
            card.setObjectName("card")
            cv = QVBoxLayout(card)
            cv.setContentsMargins(12, 8, 12, 8)
            top = QHBoxLayout()
            name = QLabel(f"<b>{f['name']}</b>")
            st = QLabel("")
            btn = QPushButton("Install")
            btn.clicked.connect(lambda _=False, fid=f["id"]: self.install(fid))
            top.addWidget(name, 1)
            top.addWidget(st)
            top.addWidget(btn)
            cv.addLayout(top)
            cv.addWidget(label(f"<b>Best for:</b> {f['best_for']}<br><b>Weak at:</b> {f['weak_at']}<br>"
                               f"About {f['download_mb']} MB to download; about {f['install_minutes']} minutes to "
                               f"set up. {f['licence']}.", "dim", wrap=True))
            v.addWidget(card)
            self.rows[f["id"]] = (st, btn)
        self.bar = QProgressBar()
        self.bar.hide()
        v.addWidget(self.bar)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(400)
        v.addWidget(self.log, 1)
        bottom = QHBoxLayout()
        self.stop_b = QPushButton("Stop")
        self.stop_b.setToolTip("Stop the install. What was downloaded is kept; Install carries on from there.")
        self.stop_b.clicked.connect(self._stop)
        self.stop_b.setEnabled(False)
        close = QPushButton("Close")
        close.setToolTip("Close this window. An install keeps going; open the window again to see it.")
        close.clicked.connect(self.hide)
        bottom.addStretch(1)
        bottom.addWidget(self.stop_b)
        bottom.addWidget(close)
        v.addLayout(bottom)
        self.refresh()

    # ---------------------------------------------------------------------------------------------- state
    def refresh(self):
        for f in fx.FEATURES:
            st, btn = self.rows[f["id"]]
            s = fx.status(f)
            st.setText(WORDS[s])
            st.setStyleSheet(f"color:{COLOURS[s]};")
            btn.setText({"installed": "Installed", "downloaded": "Set up", "partly downloaded": "Carry on"}
                        .get(s, "Install"))
            btn.setEnabled(s != "installed" and self.busy is None)

    def _say(self, text):
        self.log.appendPlainText(text)

    def _progress(self, done, total):
        self.bar.show()
        if total > 0:
            self.bar.setRange(0, 1000)
            self.bar.setValue(int(1000 * done / total))
            self.bar.setFormat(f"Downloading: {done / 1e6:.0f} of {total / 1e6:.0f} MB")
        else:
            self.bar.setRange(0, 0)

    # ---------------------------------------------------------------------------------------------- install
    def install(self, fid):
        if self.busy is not None:
            return
        f = fx.get(fid)
        self.busy, self.cancel_asked = fid, False
        self.log.clear()
        self._say(f"Installing {f['name']}...")
        self.stop_b.setEnabled(True)
        self.refresh()
        relay = self.relay

        def work():
            def prog(done, total):
                relay.progress.emit(int(done), int(total))
            try:                                           # expected problems are answers, not faults (rule 6)
                return "ok", fx.install(fid, say=relay.line.emit, progress=prog, cancelled=lambda: self.cancel_asked)
            except fx.Cancelled:
                return "stopped", ""
            except fx.FeatureError as e:
                return "not done", str(e)

        run_bg(work, fid, self._done, self._failed, keep=True)

    def _stop(self):
        self.cancel_asked = True
        self._say("Stopping...")

    def _finish(self):
        self.busy = None
        self.stop_b.setEnabled(False)
        self.bar.hide()
        self.refresh()

    def _done(self, fid, result):
        how, text = result
        if how == "ok":
            self._say(f"Done: {fx.get(fid)['name']} is installed and checked. It is ready to choose where it is "
                      "used.")
            self.changed.emit()
        elif how == "stopped":
            self._say("Stopped. What was downloaded is kept: Install carries on from there.")
        else:
            self._say(f"It did not finish: {text}")
        self._finish()

    def _failed(self, fid, message):
        # a fault of the Studio: the background runner has already written the error report (rule 6)
        self._say(f"Something went wrong: {message}. An error report was saved in the error_reports folder.")
        self._finish()
