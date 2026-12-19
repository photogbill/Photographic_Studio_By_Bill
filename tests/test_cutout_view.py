"""The Studio's Cut out the person window (app/cutout_view.py, BUILD_PLAN_PORTRAIT.md P.8), offscreen, on the P.0
portrait when it is on this PC (tests/data), and its drawing helpers on synthetic data."""
from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from studio.app import cutout_view as cv  # noqa: E402

P0 = os.path.join(os.path.dirname(__file__), "data", "cutout_p0_madam_448.png")


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_views_colour_the_zones():
    rgb = np.full((20, 30, 3), 0.5, np.float32)
    fg = np.zeros((20, 30), bool)
    fg[5:15, 10:20] = True
    band = np.zeros_like(fg)
    band[5:15, 8:10] = True
    t = cv.trimap_view(rgb, {"fg": fg, "band": band})
    assert t[10, 15, 2] > t[10, 15, 0]                    # sure person: cyan
    assert t[10, 9, 0] > t[10, 9, 2]                      # the band: amber
    assert t[0, 0].max() < 60                             # background: the photo dimmed
    c = cv.composite(rgb, fg.astype(np.float32))
    assert c.dtype == np.uint8 and abs(int(c[10, 15, 0]) - 128) < 3
    line, warns = cv.describe({"method": "sam-tiny", "edge": "guided", "coverage": 0.6, "band_share": 0.3,
                               "warnings": ["w"], "notes": ["n"]})
    assert "SAM 2.1 Tiny" in line and warns == ["w", "n"]


def test_model_choices_end_with_classic():
    ch = cv.model_choices()
    assert ch[-1][0] == "classic" and all(len(c) == 4 for c in ch)


@pytest.mark.skipif(not os.path.isfile(P0), reason="the P.0 portrait is not on this PC (tests/data)")
def test_window_shows_a_cut_out_of_the_portrait(app):
    from studio import engine as E
    from studio.engine.local import people as pp
    if not pp.available():
        pytest.skip("the people models are not on this PC")
    img = E.open(P0)
    edit = E.Edit()
    d = cv.CutoutDialog(img, edit, P0)
    res = E.person_cutout(img, edit, model=None, edge="guided", scale=1.0)
    assert res is not None and res["shape"]["decide"] and res["report"]["method"].startswith("classic")
    assert res["alpha"].shape == res["rgb"].shape[:2]
    d.result = dict(res, rgb01=cv.to_display(res["rgb"]), model=None, edge="guided")
    d._show()
    assert d.pic.pixmap() is not None and not d.pic.pixmap().isNull()
    d.view_group.button(1).setChecked(True)               # the trimap view
    assert not d.pic.pixmap().isNull()
    got = []
    d.use_as_mask.connect(got.append)
    d._use()
    assert got and got[0]["decide"] is True and got[0]["type"] == "person"
