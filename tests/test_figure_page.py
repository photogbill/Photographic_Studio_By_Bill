"""The Figure section's page (studio/app/figure.py): offscreen, on the made-up figure (figure_synth.py).

Offscreen there is no OpenGL, so the view draws the engine's still instead: the same page, the slower drawing."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(__file__))
import figure_synth as FS  # noqa: E402


@pytest.fixture()
def page(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication
    from studio.app import main as M  # noqa: F401  (the shared widgets live there)
    from studio.app.common import Settings
    from studio.app.figure import FigurePage
    from studio.engine.figure import editlist as EL, glb as FG
    monkeypatch.setattr(Settings, "set", lambda self, k, v: self.d.__setitem__(k, v))
    app = QApplication.instance() or QApplication([])
    p = str(tmp_path / "fig.glb")
    FS.build(p)
    pg = FigurePage()
    pg.resize(1200, 800)
    pg.show()
    app.processEvents()
    fig = FG.Figure(p)
    edits = EL.EditList(p, fig)
    st, _ = EL.replay(fig, [])
    pg.fig, pg.edits, pg.st = fig, edits, st
    pg._fill_regions()
    pg._fill_parts()
    pg._redraw(new=True)
    pg.look(0.0)
    pg._fill_steps()
    pg._measure()
    pg._enable(True)
    app.processEvents()
    yield pg, app, p
    pg.close()


def test_page_regions_parts_and_measurements(page):
    pg, app, _ = page
    names = [pg.region.itemData(i) for i in range(pg.region.count())]
    assert "neck" in names and "shoulder_l" in names
    assert pg.region.currentData() == "neck"
    assert pg.part_a.currentText() == "Head" and pg.part_b.currentText() == "Body"
    assert "Neck length" in pg.meas.text() and "neck is long" in pg.meas.text()


def test_page_region_step_undo_and_list(page):
    pg, app, path = page
    pg.region.setCurrentIndex(pg.region.findData("neck"))
    pg.amount_s.set_value(20)
    pg.region_step("length", -1)
    assert [s["tool"] for s in pg.edits.done()] == ["length"]
    assert pg.edits.done()[0]["who"] == "hand" and pg.edits.done()[0]["numbers"]["amount"] == -0.2
    assert os.path.isfile(path + ".figure.jsonl")
    assert pg.steps.count() == 1
    hp = pg.fig.parts[2]
    assert np.allclose(pg.st.X[hp.start:hp.stop, 1] - pg.fig.X[hp.start:hp.stop, 1], -0.026, atol=1e-9)
    pg.show_before(True)
    assert np.allclose(pg.view.data[:, :3], pg.fig.X.astype(np.float32))
    pg.show_before(False)
    pg.edits.undo()
    assert pg.edits.done() == []


def test_page_grab_stroke_is_one_step(page):
    pg, app, _ = page
    pg.set_tool("grab")
    pg.size_s.set_value(6.0)
    pg.sym.setChecked(False)
    p = np.array([0.0, 1.2, 0.084])
    pg._press({"x": 0, "y": 0, "pick": (0, p)})
    pg._stroke["n"]["strength"] = 1.0
    k = pg.view.cam.world_per_pixel(pg._stroke["c"], pg.view.height())
    pg._move({"x": 0, "y": 0, "dx": 0, "dy": -0.01 / k})        # 1 cm up on the screen
    pg._release()
    step = pg.edits.done()[-1]
    assert step["tool"] == "grab" and step["who"] == "hand"
    assert abs(step["numbers"]["move"][1] - 0.01) < 2e-3
    moved = np.linalg.norm(pg.st.X - pg.fig.X, axis=1).max()
    assert 0.005 < moved < 0.02


def test_page_paint_stroke_matches_its_replay(page):
    """A stroke painted dab by dab gives the same figure as its step replayed from the list."""
    from studio.engine.figure import editlist as EL
    pg, app, _ = page
    pg.set_tool("smooth")
    pg.size_s.set_value(5.0)
    pg.sym.setChecked(True)
    pts = [np.array([0.12, 1.2, 0.05]), np.array([0.12, 1.15, 0.05])]
    pg._press({"x": 0, "y": 0, "pick": (0, pts[0])})
    pg._stroke["path"].append(pts[1])
    pg._dab(pts[1])
    pg._release()
    st, _ = EL.replay(pg.fig, pg.edits.done())
    assert np.allclose(st.X, pg.st.X, atol=1e-12)


def test_app_has_the_figure_section():
    from studio.app import main as M
    assert "Figure" in M.ROW and M.NAV[M.ROW["Figure"]][1] == "Figure"


def test_page_proportion_eyes_and_clothes(page, tmp_path):
    pg, app, _ = page
    from studio.engine.figure import editlist as EL, eyes as EY, glb as FG
    p = str(tmp_path / "extras.glb")
    FS.build(p, extras=True)
    fig = FG.Figure(p)
    pg.fig, pg.edits = fig, EL.EditList(p, fig)
    pg.st, _ = EL.replay(fig, [])
    pg._fill_regions()
    pg._redraw(new=True)
    pg._prop_now()
    pg.jobbar.start = lambda work, ok, fail, text="": ok(work(lambda *a: None, None))   # run the job here
    pg.prop_m.setCurrentIndex(pg.prop_m.findData("heads_tall"))
    pg.prop_to.setValue(7.5)
    pg.proportion_step()
    assert abs(pg.prop_to.value() - 7.5) < 0.05                    # read back after the change
    pg.eyes_check()
    pg._step({"tool": "eyes", "place": {}, "numbers": {}}, "Aligning")
    assert all(abs(e["turned_in_deg"]) < 0.5 for e in EY.report(pg.st)["eyes"])
    pg.cloth_find()
    pg._step({"tool": "cover", "place": {}, "numbers": {"which": "cloth"}}, "Covering")
    assert [s["tool"] for s in pg.edits.done()] == ["proportion", "eyes", "cover"]
    assert pg.steps.count() == 3
    del pg.jobbar.start


def test_page_mend_check_mend_and_presses(page, tmp_path):
    """The Mend group: Check lists each finding with its mend (ticked), Mend the ticked keeps what helps, and the
    one-press tools and Turn go into the edit list as steps."""
    pg, app, _ = page
    from studio.engine.figure import cloth as CL, editlist as EL, glb as FG
    p = str(tmp_path / "extras.glb")
    FS.build(p, extras=True)
    fig = FG.Figure(p)
    pg.fig, pg.edits = fig, EL.EditList(p, fig)
    pg.st, _ = EL.replay(fig, [])
    pg._fill_regions()
    pg._redraw(new=True)
    pg.jobbar.start = lambda work, ok, fail, text="": ok(work(lambda *a: None, None))   # run the job here
    pg.mend_check()
    texts = [pg.findings.item(i).text() for i in range(pg.findings.count())]
    assert any(t.startswith("cover:") for t in texts) and any(t.startswith("skin_match:") for t in texts)
    # untick everything but the skin through the clothes, then mend
    for i, f in enumerate(pg._found):
        if f.get("mend") and f["finding"] != "skin_through_cloth":
            pg.findings.item(i).setCheckState(Qt.CheckState.Unchecked)
    pg.mend_run()
    assert [s["tool"] for s in pg.edits.done()] == ["cover"]
    assert not CL.pokes(pg.st, None)["spots"]
    assert all(f["finding"] != "skin_through_cloth" for f in pg._found)
    # a turn of the left forearm, and a one-press tool
    pg.sym.setChecked(False)
    pg.region.setCurrentIndex(pg.region.findData("lower_arm_l"))
    pg.turn_f.setValue(10.0)
    pg.turn_press()
    pg.mend_press("skin_match", {}, {}, True)
    assert [s["tool"] for s in pg.edits.done()] == ["cover", "turn", "skin_match"]
    assert pg.edits.done()[1]["numbers"] == {"forward": 10.0}
    assert "best for" in pg.mend_note.text()
    del pg.jobbar.start


from PySide6.QtCore import Qt  # noqa: E402
