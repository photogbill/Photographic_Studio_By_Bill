"""The Paint page on synthetic pen strokes (BUILD_PLAN_PAINT P0/P1): a quick check that the window parts work."""
from __future__ import annotations

import os

import math

import numpy as np

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture()
def page(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_SETTINGS_DIR", str(tmp_path / "settings"))
    monkeypatch.setenv("STUDIO_PAINT_DIR", str(tmp_path / "paint"))
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from studio.app.paint import PaintPage
    from studio.engine.paint.tiles import Document
    p = PaintPage()
    p.resize(1200, 800)
    p.canvas.set_document(Document(600, 400))
    p._set_doc(p.canvas.doc)
    yield p
    p.deleteLater()
    app.processEvents()


def _line(y=200):
    from studio.engine.paint.smoothing import Sample
    return [Sample(50 + i * 2.5, y, 0.3 + 0.7 * i / 199, i / 233) for i in range(200)]


def test_a_stroke_paints_shows_and_undoes(page):
    c = page.canvas
    page.set_colour((1, 0, 0))
    c.stroke_from(_line())
    assert c.doc.layer.tiles and c.doc.dirty
    assert c._img[200, 300, 0] > 200 and c._img[200, 300, 1] < 60       # the display copy shows red
    page.undo()
    assert not c.doc.layer.tiles and c._img[200, 300, 1] > 250           # back to white paper
    page.redo()
    assert c.doc.layer.tiles


def test_layers_eraser_and_view(page):
    c = page.canvas
    page.add_layer()
    assert len(c.doc.layers) == 2 and page.layer_list.topLevelItemCount() == 2
    c.stroke_from(_line())
    page.set_eraser(True)
    c.stroke_from(_line())
    assert c.doc.layer.read(300, 200, 1, 1)[0, 0, 3] < 0.05
    page.undo(), page.undo(), page.undo()
    assert len(c.doc.layers) == 1
    c.rotate_by(15), c.toggle_mirror(), c.set_zoom(2.0)
    p = c.to_doc(c.transform().map(c.to_doc(c.rect().center())))       # the view maps both ways
    q = c.to_doc(c.rect().center())
    assert abs(p.x() - q.x()) < 1e-6 and abs(p.y() - q.y()) < 1e-6


def test_tablet_check_reads_samples(page):
    for i in range(50):
        page._sample({"kind": "tablet", "pressure": i / 50, "tilt_x": 0, "tilt_y": 0, "rotation": 0,
                      "eraser": False, "t": i / 233, "device": "HUION Huion Tablet_HS64 Pen", "x": i, "y": 0})
    page.tablet._update_diag()
    assert "Pressure arrives" in page.tablet.diag.text()
    assert "HS64" in page.tablet.info.text()


def test_save_open_and_autosave(page, tmp_path):
    c = page.canvas
    c.stroke_from(_line())
    p = str(tmp_path / "mine.ora")
    assert page._write(p) and not c.doc.dirty
    from studio.engine.paint import ora
    assert ora.load(p).layers[0].tiles
    page.saver.changed()
    page.saver.last = 0
    page._autosave()
    from studio.engine.paint import autosave
    assert autosave.recoverable()


def test_fill_and_gradient_tools(page):
    from studio.engine.paint.smoothing import Sample
    c = page.canvas
    page.set_tool("fill")
    page.set_colour((0, 0, 1))
    c.stroke_from([Sample(300, 200, 1, 0)])
    assert c.doc.layer.read(10, 10, 1, 1)[0, 0, 2] > 0.99      # the empty canvas filled blue
    page.add_layer()
    page.set_tool("gradient")
    c.stroke_from([Sample(0, 200, 1, 0), Sample(600, 200, 1, 0.1)])
    assert c.doc.layer.read(5, 200, 1, 1)[0, 0, 3] > 0.99
    page.undo()
    assert not c.doc.layer.tiles


def test_layer_groups_in_the_panel(page):
    c = page.canvas
    page.add_layer()
    page.group_layer()                                     # the new layer goes into a group
    doc = c.doc
    assert doc.layer.is_group and page.layer_list.topLevelItemCount() == 2
    top = page.layer_list.topLevelItem(0)
    assert top.childCount() == 1 and top.isExpanded()
    assert page.l_blend.currentData() == "pass"
    page.move_layer(-1)                                    # the group (closed or not) moves below Layer 1
    assert doc.layers[-1].name == "Layer 1"
    page.undo()
    assert doc.layers[-1].is_group
    page.ungroup_layer()
    assert not any(l.is_group for l in doc.layers) and len(doc.layers) == 2


def test_pickers_and_swatches(page):
    page.picker_cb.setCurrentIndex(1)                       # triangle
    page.set_colour((0.8, 0.3, 0.2))
    assert np.allclose(page.pickers[1].rgb(), (0.8, 0.3, 0.2), atol=0.01)
    page.picker_cb.setCurrentIndex(2)                       # wide gamut
    assert np.allclose(page.pickers[2].rgb(), (0.8, 0.3, 0.2), atol=0.01)
    page.pickers[2].update()
    page.pickers[2].grab()                                  # paints the OKLCH plane
    n = len(page._swatch_sets)
    page._swatch_sets.append(__import__("studio.engine.paint.swatches", fromlist=["x"]).SwatchSet("Mine"))
    page._swatch_i = n
    page._swatch_add()
    page._swatch_save()
    assert page._swatch_sets[n].path and page._swatch_sets[n].path.endswith("Mine.gpl")
    page.sw_grid.picked.emit((0.1, 0.2, 0.3))
    assert page.canvas.colour == (0.1, 0.2, 0.3)


def test_tablet_key_mapping(page):
    page.set_key("undo", "F13")                              # as if a tablet key sent F13
    assert page.keys["undo"] == ["Ctrl+Z", "F13"] and page._key_btns["undo"].text() == "Ctrl+Z,  F13"
    page.canvas.doc.add_layer()
    page.canvas.undo.layers_changing("x")
    page.canvas.undo.layers_changed()
    n = page.canvas.undo.current
    sc = [sc for sc in page._shortcuts if sc.key().toString() == "F13"]
    assert len(sc) == 1
    sc[0].activated.emit()
    assert page.canvas.undo.current is not n                  # F13 undid the step
    page._reset_keys()
    assert page.keys["undo"] == ["Ctrl+Z"]


def test_export_webp_from_the_page(page, tmp_path):
    page.canvas.doc.path = str(tmp_path / "Lake.ora")
    t = page.export({"fmt": "webp", "space": "displayp3", "bits": 8, "quality": 90, "lossless": False})
    assert t and t.endswith("Lake_Studio.webp") and os.path.isfile(t)
    t2 = page.export({"fmt": "webp", "space": "srgb", "bits": 8, "quality": 90, "lossless": False})
    assert t2 == t                                          # our own earlier export is replaced, nothing else


def test_side_by_side_branches(page):
    from studio.engine.paint.brush import paint_stroke
    c = page.canvas
    u = c.undo
    paint_stroke(c.doc.layer, page.brushes[0], _line(100), colour=(1, 0, 0), undo=u)     # idea A: red
    u.undo()
    paint_stroke(c.doc.layer, page.brushes[0], _line(300), colour=(0, 0, 1), undo=u)     # idea B: blue
    here = u.current
    before = {k: t.copy() for k, t in c.doc.layer.tiles.items()}
    dlg = page.compare_steps(None, show=False)
    left, right = dlg._images
    assert u.current is here                                   # the painting was not changed
    assert set(before) == set(c.doc.layer.tiles)
    assert all(np.array_equal(before[k], c.doc.layer.tiles[k]) for k in before)
    sy, sx = left.shape[0] / 400, left.shape[1] // 2
    assert left[int(300 * sy), sx, 2] > 0.5 > left[int(300 * sy), sx, 0]        # where I am: blue
    assert right[int(100 * sy), sx, 0] > 0.5 > right[int(100 * sy), sx, 2]      # the other branch: red


def test_smudge_brush_in_the_window(page):
    c = page.canvas
    page.set_colour((1, 0, 0))
    c.stroke_from(_line(200))                                # a red stroke
    i = next(k for k, b in enumerate(page.brushes) if b.mode == "smudge" and b.smudge_kind == "smear")
    page.select_brush(i)
    assert not page.smudge_box.isHidden() and page.sm_kind.currentData() == "smear"
    page.sm_all.setChecked(True)
    assert page.brushes[i].smudge_all
    from studio.engine.paint.smoothing import Sample
    down = [Sample(300, 190 + k * 0.5, 1.0, k / 200) for k in range(80)]   # drag across the red line
    c.stroke_from(down)
    assert c.doc.layer.read(300, 225, 1, 1)[0, 0, 3] > 0.05                # red pulled below the line
    page.select_brush(0)
    assert page.smudge_box.isHidden()


def test_mypaint_brush_loads_and_paints(page, tmp_path):
    import math
    from studio.engine.paint.mypaint import MyPaintBrush
    b = MyPaintBrush("x")
    b.base.update(radius_logarithmic=math.log(6), opaque=1.0, hardness=0.8, dabs_per_actual_radius=3.0)
    b.comment = "a test charcoal"
    p = tmp_path / "Charcoal_test.myb"
    p.write_text(b.to_myb(), encoding="utf-8")
    bad = tmp_path / "Old.myb"
    bad.write_text("version 2\nradius_logarithmic 2.0", encoding="utf-8")
    assert page.load_mypaint([str(p), str(bad)]) == 1
    br = page.brushes[page.brush_i]
    assert br.mode == "mypaint" and br.name == "Charcoal test" and page.smudge_box.isHidden()
    page.set_colour((0, 0, 1))
    page.canvas.stroke_from(_line(200))
    c = page.canvas.doc.layer.read(300, 200, 1, 1)[0, 0]
    assert c[3] > 0.5 and c[2] > c[0]
    assert page._saved_mypaint()                               # kept beside the app for next time


def test_brush_editor_live_preview_texture_and_saving(page):
    i = next(k for k, b in enumerate(page.brushes) if b.name == "Round brush")
    page.select_brush(i)
    ed = page.open_brush_editor(show=False)
    before = ed.render_preview().copy()
    ed.grain_cb.setCurrentIndex(ed.grain_cb.findData("rough"))
    ed._grain_chosen(ed.grain_cb.currentIndex())             # a grain with no strength is given some
    assert page.brushes[i].grain == "rough" and page.brushes[i].grain_strength > 0
    after = ed.render_preview()
    assert np.abs(after.astype(int) - before.astype(int)).max() > 30       # the preview shows the grain
    ed.sliders["size"][0].setValue(60)
    assert page.brushes[i].size == 60 and page.s_size.value() == 60        # the Brush tab follows
    ed.dyn_boxes[("opacity", "tilt")].setChecked(True)
    assert "tilt" in page.brushes[i].dynamics["opacity"]
    ed.save_as_new("Rough round")
    assert page.brushes[-1].name == "Rough round" and page.brushes[i].grain == ""   # the original is untouched
    from studio.engine.paint import brushfile
    assert "Rough round" in [b.name for b in brushfile.saved()]
    ed.sliders["size"][0].setValue(5)
    ed.revert()
    assert page.brushes[-1].size == 60
    page2 = type(page)()                                     # a new start brings the saved brush back
    assert any(b.name == "Rough round" and b.grain == "rough" for b in page2.brushes)
    page2.deleteLater()


def test_brush_list_filter_search_and_import(page, tmp_path):
    import struct
    assert len(page.brushes) >= 100
    page.brush_cat.setCurrentIndex(page.brush_cat.findData("Ink and pens"))
    shown = [page.brushes[i].name for i in range(len(page.brushes)) if not page.brush_list.item(i).isHidden()]
    assert "Dip pen (G nib)" in shown and "Mop" not in shown
    page.brush_cat.setCurrentIndex(0)
    page.brush_find.setText("charcoal")
    shown = [page.brushes[i].name for i in range(len(page.brushes)) if not page.brush_list.item(i).isHidden()]
    assert "Vine charcoal" in shown and "Highlighter" not in shown
    page.brush_find.setText("")
    tip = (np.ones((16, 16)) * 255).astype(np.uint8)
    nb = b"Square\0"
    gbr = struct.pack(">IIIII", 28 + len(nb), 2, 16, 16, 1) + b"GIMP" + struct.pack(">I", 15) + nb + tip.tobytes()
    (tmp_path / "sq.gbr").write_bytes(gbr)
    (tmp_path / "bad.abr").write_bytes(b"\0\x09")
    n = len(page.brushes)
    assert page.import_brushes([str(tmp_path / "sq.gbr"), str(tmp_path / "bad.abr")]) == 1
    assert page.brushes[-1].name == "Square" and len(page.brushes) == n + 1 and page.brush_i == n
    page.canvas.stroke_from(_line(200))
    assert page.canvas.doc.layer.tiles


def test_watercolour_dries_in_the_window_and_relief_light(page):
    c = page.canvas
    page.add_layer()
    i = next(k for k, b in enumerate(page.brushes) if b.name == "Wet round (flows and dries)")
    page.select_brush(i)
    page.set_colour((0.2, 0.3, 0.7))
    c.stroke_from(_line(200))
    lay = c.doc.layer
    assert lay.medium == "watercolour" and lay.wet is not None
    for _ in range(400):
        if lay.wet is None:
            break
        c.dry_tick()
    assert lay.wet is None and c._img[200, 300, 2] > c._img[200, 300, 0] + 30     # dried, blue on screen
    page.undo()
    assert not any(t[..., 3].any() for t in lay.tiles.values())
    page.redo()
    j = next(k for k, b in enumerate(page.brushes) if b.name == "Impasto round")
    page.select_brush(page.brushes.index(page.brushes[j]))
    page.canvas.doc.active = 0                                # back to the ordinary layer for thick paint
    c.stroke_from(_line(120))
    before = c._img[110, 300].copy()
    page.relief_cb.setChecked(True)
    assert c.light is not None and np.abs(c._img[110, 300].astype(int) - before.astype(int)).max() > 3
    ed = page.open_brush_editor(show=False)
    assert "impasto" in ed.sliders and "water" in ed.sliders


def test_select_edit_transform_mask_adjust_in_the_window(page):
    from studio.engine.paint.smoothing import Sample
    c = page.canvas
    page.set_colour((1, 0, 0))
    page.fill_sel()                                           # nothing selected: fills the whole layer
    assert c.doc.layer.read(10, 10, 1, 1)[0, 0, 3] > 0.99
    page.set_tool("rect")
    c.stroke_from([Sample(100, 100, 1, 0), Sample(200, 150, 1, 0.1), Sample(300, 200, 1, 0.2)])
    assert c.doc.selection is not None and c.doc.selection[150, 200] == 1 and c.doc.selection[50, 50] == 0
    assert "Selected" in page.sel_note.text()
    page.copy_sel()
    page.paste()
    assert len(c.doc.layers) == 2 and c.doc.layer.read(150, 150, 1, 1)[0, 0, 3] > 0.99
    page.select_none()
    page.tf["tx"].setValue(50)                               # move the pasted piece 50 px right
    page.transform_apply()
    assert c.doc.layer.read(320, 150, 1, 1)[0, 0, 3] > 0.99 and c.doc.layer.read(120, 150, 1, 1)[0, 0, 3] == 0
    page.undo()
    assert c.doc.layer.read(120, 150, 1, 1)[0, 0, 3] > 0.99
    page.add_mask()
    page.mask_cb.setChecked(True)
    page.set_tool("brush")
    page.set_colour((0, 0, 0))                               # black on the mask hides
    c.stroke_from([Sample(150 + k, 150, 1, k / 100) for k in range(60)])
    assert c.doc.layer.mask_values(170, 150, 1, 1)[0, 0] < 0.3
    page.mask_cb.setChecked(False)
    page.adj_cb.setCurrentIndex(page.adj_cb.findData("invert"))
    page.add_adjustment()
    assert c.doc.layer.is_adjust and c.doc.composite()[10, 10, 1] > 0.99   # red inverted to cyan
    page.set_tool("wand")
    c.doc.active = 0
    c.stroke_from([Sample(10, 10, 1, 0)])
    assert c.doc.selection is not None


def test_save_and_open_psd(page, tmp_path):
    page.set_colour((0, 0.5, 0))
    page.canvas.stroke_from(_line(200))
    page.add_layer()
    p = str(tmp_path / "work.psd")
    assert page._write(p)
    assert page.open_path(p)
    assert len(page.canvas.doc.layers) == 2 and page.canvas.doc.layers[0].tiles and page.canvas.doc.path == p


def test_transform_handles_special_layers_and_working_space(page, tmp_path):
    from studio.engine.paint.smoothing import Sample
    c = page.canvas
    page.set_colour((1, 0, 0))
    page.select_all()
    page.fill_sel()
    page.select_none()
    from studio.engine.paint import select
    c.set_selection(select.rect(600, 400, 100, 100, 200, 200))
    page.copy_sel()
    page.paste()
    page.select_none()
    page.start_transform("free")
    assert c.tool == "transform" and len(c._tf_handles()) == 4
    c.stroke_from([Sample(150, 150, 1, 0), Sample(200, 150, 1, 0.1), Sample(250, 150, 1, 0.2)])  # drag inside: move
    page.transform_apply()
    assert c.doc.layer.read(280, 150, 1, 1)[0, 0, 3] > 0.99 and c.doc.layer.read(120, 150, 1, 1)[0, 0, 3] == 0
    page.start_transform("perspective")
    x0, y0 = c._tf_handles()[0]
    c.stroke_from([Sample(x0, y0, 1, 0), Sample(x0 - 30, y0 - 30, 1, 0.1)])  # pull one corner out
    page.transform_apply()
    page.undo()
    page.start_transform("cage")
    for x, y in ((190, 90), (310, 90), (310, 210), (190, 210)):
        c.stroke_from([Sample(x, y, 1, 0)])
    assert len(c.tf_src) == 4
    page.transform_cancel()
    page.add_fill_layer()
    assert c.doc.layer.kind == "fill"
    page.add_filter_layer()
    assert c.doc.layer.kind == "filter"
    page.convert_space("displayp3")
    assert c.doc.space == "displayp3" and "Display P3" in page.space_lbl.text()
    page.set_colour((1, 0, 0))
    assert c.colour[0] < 0.95                                  # sRGB red in P3 numbers
    page.undo()
    assert c.doc.space == "srgb" and "sRGB" in page.space_lbl.text()   # undo brings the space back too
    c.doc.path = str(tmp_path / "w.ora")
    t = page.export({"fmt": "exr", "space": "srgb", "bits": 8, "quality": 90, "lossless": False})
    assert t and t.endswith("w_Studio.exr")
    assert page.open_path(t) and c.doc.space == "linear"


def test_drawing_aids_on_the_page(page, tmp_path):
    """P6: a ruler straightens a wobbly stroke, mirror symmetry paints both sides in one undo step, wrap-around
    comes in at the other edge, references pick colours, a mask moves a colour, the vision view changes the screen."""
    from studio.engine.paint.smoothing import Sample
    c = page.canvas
    page.set_colour((0, 0, 0))
    page.assist_cb.setCurrentIndex(list(page.assist_cb.itemData(i) for i in range(page.assist_cb.count()))
                                   .index("ruler"))
    page.set_tool("assistant")
    c.stroke_from([Sample(20, 100)])
    c.stroke_from([Sample(580, 100)])
    assert len(c.assistants) == 1
    page.set_tool("brush")
    c.stroke_from([Sample(60 + i * 2, 100 + 12 * math.sin(i / 5), 0.8, i / 200) for i in range(200)])
    a = c.doc.layer
    col = lambda y: a.tiles.get((0, 0))[y, 200, 3] if (0, 0) in a.tiles else 0
    assert col(100) > 0.5 and col(112) < 0.05                          # on the line, not where the hand wobbled
    page._assist_clear()
    page.undo()
    page.sym_cb.setCurrentIndex([page.sym_cb.itemData(i) for i in range(page.sym_cb.count())].index("x"))
    c.stroke_from([Sample(100, 300 + i, 0.8, i / 100) for i in range(60)])
    px = c.doc.composite(0, 0, 600, 400)
    assert px[330, 100, 0] < 0.3 and px[330, 500, 0] < 0.3             # both sides, mirrored about x = 300
    page.undo()
    assert c.doc.composite(0, 0, 600, 400)[330, 500, 0] > 0.9          # one undo step took both away
    page.sym_cb.setCurrentIndex([page.sym_cb.itemData(i) for i in range(page.sym_cb.count())].index("wrap"))
    c.stroke_from([Sample(560 + i, 200, 0.8, i / 100) for i in range(60)])   # off the right edge
    px = c.doc.composite(0, 0, 600, 400)
    assert px[200, 10, 0] < 0.3                                        # comes in at the left
    page.sym_cb.setCurrentIndex(0)
    # reference: pick its colour
    from PIL import Image
    im = np.zeros((20, 20, 3), np.uint8)
    im[:] = (0, 200, 0)
    Image.fromarray(im).save(tmp_path / "ref.png")
    page._ref_add([str(tmp_path / "ref.png")])
    page.ref_view.resize(200, 200)
    page.ref_view._rescale()
    got = page.ref_view.pick_at(100, 100)
    assert got is not None and got[1] > 0.7
    # gamut mask moves a picked colour into the open sectors
    page.gmask_cb.setCurrentIndex([page.gmask_cb.itemData(i) for i in range(page.gmask_cb.count())].index("atmospheric"))
    page._picked(page.pickers[0], (0.2, 0.3, 0.9))
    from studio.engine.paint.aids import hue_allowed
    from studio.engine.paint.colour import srgb_to_oklch
    assert hue_allowed(float(srgb_to_oklch(c.colour)[2]), "atmospheric", 0) or \
        abs(((float(srgb_to_oklch(c.colour)[2]) - 55) + 180) % 360 - 180) < 2
    assert page.harm_row.count() >= 2
    before = c._img.copy()
    page.vision_cb.setCurrentIndex(2)
    assert page.canvas.vision == "deutan"
    page.vision_cb.setCurrentIndex(0)
    assert before.shape == c._img.shape


def test_pressure_bar_on_the_canvas(page):
    """The bar sits on the canvas, follows the pen's pressure from the canvas and the test box, and can be hidden."""
    m = page.pressure_meter
    assert m.parent() is page.canvas and page.meter_cb.isChecked()
    assert m.watch.state()[0] == "waiting"
    page._sample({"kind": "mouse"})
    assert m.watch.state()[0] == "mouse"
    for i in range(1, 61):
        page._sample({"kind": "tablet", "pressure": i / 60, "tilt_x": 0, "tilt_y": 0, "rotation": 0,
                      "eraser": False, "t": i / 233, "device": "pen", "x": i, "y": 0})
    kind, v, text = m.watch.state()
    assert kind == "ok" and abs(v - 1.0) < 1e-6 and "100 %" in text
    m.grab()                                                 # it draws without a fault in every state
    page.tablet.seen({"kind": "mouse"})                      # the Tablet check's test box feeds it too
    assert m.watch.state()[0] == "mouse"
    page.meter_cb.setChecked(False)
    assert m.isHidden() and page.settings.get("paint_pressure_bar") is False
    page.meter_cb.setChecked(True)
    assert not m.isHidden()
    page.tablet.reset()
    assert m.watch.state()[0] == "waiting"


def test_brush_list_starts_with_the_starter_set(page):
    from studio.engine.paint.pack import STARTER

    def shown():
        return [page.brushes[i].name for i in range(len(page.brushes)) if not page.brush_list.item(i).isHidden()]
    assert not page.full_pack_cb.isChecked()
    first = shown()
    assert "Soft round" in first and "Pencil (4H)" not in first and len(first) <= len(STARTER) + 1
    page.brush_find.setText("4H")                            # a search looks through the whole pack
    assert "Pencil (4H)" in shown()
    page.brush_find.setText("")
    page.full_pack_cb.setChecked(True)                       # hidden, not deleted
    assert "Pencil (4H)" in shown() and len(shown()) >= 100
    assert page.settings.get("paint_full_pack") is True
    page.full_pack_cb.setChecked(False)


def test_pen_setup_changes_the_pen_curve_and_shows_it(page):
    ps = page.open_pen_setup(show=False)
    ps.toggle_measure()                                      # Measure my hand
    for i in range(100):
        ps.pen(0.10 + 0.02 * (i % 5))
    for i in range(100):
        ps.pen(0.70 + 0.02 * (i % 5))
    ps.toggle_measure()                                      # Done
    assert 0.09 <= ps.lo <= 0.13 and 0.74 <= ps.hi <= 0.79
    c = page.canvas.pen_curve
    assert c(0.05) == 0.0 and c(0.9) == 1.0                  # the canvas uses it
    assert page.settings.get("paint_pen_cal")["hi"] == ps.hi and page.settings.get("paint_pen_curve")
    mid = (ps.lo + ps.hi) / 2
    before = c(mid)
    ps.sens_s.setValue(100)                                  # softer: the same press gives more
    assert page.canvas.pen_curve(mid) > before + 0.15
    ps.pen(mid)
    assert "Paint uses" in ps.out_lbl.text() and ps.out_bar.v > ps.raw_bar.v
    ps.pad.grab()
    ps.reset()                                               # back to how the pen came
    assert abs(page.canvas.pen_curve(0.5) - 0.5) < 1e-6
    ps.toggle_measure()
    ps.toggle_measure()                                      # nothing drawn: says so and changes nothing
    assert "Not enough" in ps.range_lbl.text() and abs(page.canvas.pen_curve(0.5) - 0.5) < 1e-6
    ps.close()


def test_the_bar_never_sets_the_window_width(page):
    """The fault that dropped her window out of full screen: the bar's least width must not depend on its buttons
    or on the zoom and title text, and what does not fit goes into the "more" menu."""
    least = page.bar.minimumSizeHint().width()
    assert least <= 200 and page.minimumSizeHint().width() < 900
    page.view_lbl.setText("100 %, rotated 345°, mirrored")
    page.canvas.doc.path = "/somewhere/a very long name for a painting that used to widen the bar.ora"
    page.canvas.doc.dirty = True
    page._title()
    assert page.bar.minimumSizeHint().width() == least and page.title_lbl.width() == 190
    assert "very long name" in page.title_lbl.toolTip()
    page.canvas.doc.dirty = False
    page.bar.resize(520, page.bar.sizeHint().height())
    page.bar.arrange()
    assert page.bar.hidden and not page.bar.more.isHidden() and page.hints_btn in page.bar.hidden
    shown = [w for w, _ in page.bar.items if not w.isHidden()]
    assert shown and all(w.geometry().right() <= page.bar.more.geometry().left() for w in shown)
    page.bar._fill()                                         # the folded controls are all in the menu
    assert len(page.bar._menu.actions()) == len(page.bar.hidden)
    page.bar.resize(page.bar.sizeHint().width() + 20, page.bar.height())
    page.bar.arrange()
    assert not page.bar.hidden and page.bar.more.isHidden()


def test_pen_samples_are_painted_once_a_frame_and_only_the_changed_part_is_redrawn(page):
    from studio.engine.paint.tiles import Document
    c = page.canvas
    c.resize(800, 600)
    c.fit()
    samples = _line()
    c.stroke_from(samples)                                   # the same stroke, every sample at once
    want = c.doc.composite().copy()
    c.set_document(Document(600, 400))
    c.resize(800, 600)
    c.fit()
    c._down = True
    c._begin(samples[0], False)
    for s in samples[1:]:
        c._enqueue(s)                                        # as pen events between two frames
    assert c._frame.isActive() and len(c._queue) == len(samples) - 1 and c._lat_t0 is not None
    c._flush()
    assert not c._queue and c.queue_peak == len(samples) - 1
    c.grab()                                                 # the frame is drawn: the delay is measured
    assert len(c.latency) == 1 and 0 <= c.latency[-1] < 5000 and c._lat_t0 is None
    c._down = False
    c._end()
    assert np.array_equal(c.doc.composite(), want)           # batching changes nothing in the painting
    r = c._screen_rect(100, 100, 140, 120)                   # a small change redraws a small part of the screen
    assert r.width() < c.width() / 2 and r.height() < c.height() / 2 and c.rect().contains(r)
    shot = c.grab().toImage()                                # and the redrawn picture is right: red where painted
    pt = c.transform().map(__import__("PySide6.QtCore").QtCore.QPointF(300, 200)).toPoint()
    assert shot.pixelColor(pt).red() < 250 or shot.pixelColor(pt).blue() < 250
    page._changed_panels()


def test_tablet_check_does_not_work_during_a_stroke(page):
    before = page.tablet.p_lbl.text()
    for i in range(1, 30):
        page._sample({"kind": "tablet", "pressure": i / 30, "tilt_x": 0, "tilt_y": 0, "rotation": 0,
                      "eraser": False, "t": i / 233, "device": "pen", "x": i, "y": 0})
    assert page.tablet.p_lbl.text() == before                # hidden tab: nothing redrawn per pen report
    assert page.tablet.stats.tablet_events == 29             # but everything is counted
    page.canvas.latency.extend([4.0, 6.0, 40.0])
    page.tablet._show_live(force=True)
    assert "0.967" in page.tablet.p_lbl.text() and "worst 40 ms" in page.tablet.lat_lbl.text()


def test_pen_slider_jumps_to_the_press(page):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from studio.app.paint.widgets import PenSlider
    s = page.s_opac
    assert isinstance(s, PenSlider)
    s.resize(222, 28)
    assert s.value_at(0) == s.minimum() and s.value_at(222) == s.maximum()
    QTest.mouseClick(s, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(111, 14))
    assert abs(s.value() - 50) <= 2 and abs(page.brushes[page.brush_i].opacity - 0.5) <= 0.02
    assert "Opacity" in page._slider_lbls["Opacity"][0].text() and "%" in page._slider_lbls["Opacity"][0].text()
    assert "px" in page._slider_lbls["Size"][0].text()


def test_new_painting_of_any_size(page):
    doc = page.new(size=(1234, 777))
    assert (doc.width, doc.height) == (1234, 777) and page.canvas.doc is doc and doc.background is not None
    box = page._new_box(show=False)
    assert (box.w.value(), box.h.value()) == (1234, 777)     # it remembers the last size
    box.w.setValue(3001)
    box.h.setValue(999)
    box.paper.setCurrentIndex(1)
    assert box.values() == ((3001, 999), "srgb", None)
    box.preset.activated.emit(2)                             # a ready size fills the numbers in
    assert (box.w.value(), box.h.value()) == (2480, 3508)
    doc = page.new(size=(50, 99999), paper=None)
    assert doc.width == 50 and doc.height == page.MAX_SIDE and doc.background is None


def test_hints_are_off_until_asked_for_and_the_panel_can_be_resized(page):
    assert page.brush_note.isHidden() and page.mode_note.isHidden() and not page.hints_btn.isChecked()
    assert not page.tip_lbl.isHidden() and not page.sel_note.isHidden()      # what is, not what to do: shown
    assert "best for" in page.mode_cb.toolTip().lower()                      # the words are still there
    page.set_hints(True)
    assert not page.brush_note.isHidden() and page.settings.get("paint_hints") is True
    page.set_hints(False)
    # the panels' narrowest width comes from what is in them (W1), not a number written by hand
    assert page.side.minimumWidth() == page.panel_min_width() <= 240 and page.side.maximumWidth() > 2000
    assert page.left.minimumWidth() == page.side.minimumWidth()


def test_sidebar_folds_for_paint_and_tab_hides_it(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_SETTINGS_DIR", str(tmp_path / "settings"))
    monkeypatch.setenv("STUDIO_PAINT_DIR", str(tmp_path / "paint"))
    from PySide6.QtWidgets import QApplication
    from studio.app import main as M
    monkeypatch.setattr(M.Settings, "set", lambda self, k, v: self.d.__setitem__(k, v))
    app = QApplication.instance() or QApplication([])
    w = M.MainWindow()
    try:
        assert w.side_frame.width() == w.SIDE_OPEN or w.side_frame.maximumWidth() == w.SIDE_OPEN
        w.nav.setCurrentRow(M.ROW["Paint"])
        assert w.sidebar_folded and w.side_frame.maximumWidth() == w.SIDE_FOLDED
        assert w.nav.item(0).text() == M.NAV[0][0] and w.nav.item(0).toolTip() == "Library"
        w.paint.toggle_canvas_only()                         # Tab: the sidebar goes too
        assert w.side_frame.isHidden() and w.paint.side.isHidden() and w.paint.bar.isHidden()
        w.paint.toggle_canvas_only()
        assert not w.side_frame.isHidden() and not w.paint.side.isHidden()
        w.nav.setCurrentRow(0)                               # leaving Paint: as it was
        assert not w.sidebar_folded and "Library" in w.nav.item(0).text()
        w.set_sidebar_folded(True)                           # folding by hand is remembered
        assert w.settings.get("sidebar_folded") is True and w.fold_b.text() == "»"
        w.set_sidebar_folded(False)
    finally:
        w.close()
        app.processEvents()


def test_two_sided_layout_and_one_sided(page):
    def tabs(t):
        return [t.tabText(i) for i in range(t.count())]
    assert page.layout_kind == "painter" and tabs(page.left) == ["Colour", "Brush"]
    assert "Layers" in tabs(page.side) and "Brush" not in tabs(page.side) and not page.left.isHidden()
    page.set_tool("fill")                                    # the Fill panel comes forward wherever it is
    assert page.side.tabText(page.side.currentIndex()) == "Fill"
    page.set_tool("brush")
    page.set_layout("one")
    assert tabs(page.side)[:3] == ["Brush", "Colour", "Layers"] and page.left.count() == 0 and page.left.isHidden()
    assert page.settings.get("paint_layout") == "one" and page.show_tab("Colour")
    page.set_layout("painter")
    assert tabs(page.left) == ["Colour", "Brush"] and not page.left.isHidden()
    page.toggle_canvas_only()
    assert page.left.isHidden() and page.side.isHidden()
    page.toggle_canvas_only()
    assert not page.left.isHidden() and not page.side.isHidden()


def test_size_of_an_open_painting_and_undo_in_the_window(page):
    c = page.canvas
    c.stroke_from(_line())
    assert page.set_canvas_size(900, 500, (0, 0))
    assert (c.doc.width, c.doc.height) == (900, 500) and c._img.shape[:2] == (500, 900)
    assert c.doc.layer.read(300, 200, 1, 1)[0, 0, 3] > 0.5   # anchored top left: the paint has not moved
    box = page.size_box(show=False)
    box.kind.setCurrentIndex(1)                              # image size, shape kept
    box.w.setValue(450)
    assert box.h.value() == 250
    assert box.apply() and (c.doc.width, c.doc.height) == (450, 250) and c._img.shape[:2] == (250, 450)
    assert c.doc.layer.read(150, 100, 1, 1)[0, 0, 3] > 0.3
    page.undo()
    page.undo()
    assert (c.doc.width, c.doc.height) == (600, 400) and c._img.shape[:2] == (400, 600)
    assert not page.set_canvas_size(4, 4) and (c.doc.width, c.doc.height) == (600, 400)   # refused, said, unchanged
    c.doc.dirty = False


def test_brush_pictures_and_shift_drag_size(page):
    names = [b.name for b in page.brushes]
    icon = page.brush_thumb(names.index("Soft round"))
    assert icon is not None and not icon.isNull() and page._thumb_file(page.brushes[names.index("Soft round")]).is_file()
    assert page.brush_thumb(names.index("Clone")) is None    # nothing to show without a place to copy from
    page._want_thumbs()
    assert page._thumb_todo and all(not page.brush_list.item(i).isHidden() for i in page._thumb_todo)
    n = len(page._thumb_todo)
    page._next_thumb()
    assert len(page._thumb_todo) == n - 1
    page._thumb_timer.stop()
    page.canvas.size_dragged.emit(77.4)                      # Shift + drag on the canvas sets the size
    assert page.s_size.value() == 77 and page.brushes[page.brush_i].size == 77
    page.canvas._view_moved()
    assert page.canvas._moving and page.canvas._settle.isActive()
    page.canvas._settled()
    assert not page.canvas._moving


def test_panels_never_cut_their_contents(page):
    """W1 (BUILD_PLAN_PAINT_WORKSPACE): at 220, 280 and 420 px every panel's contents fit inside it (rows wrap,
    long texts shorten), each panel can go to 220 px, and the colour wheel stays square at the same size when
    recent colours fill in and a stroke is painted (it once shrank on a click)."""
    from PySide6.QtWidgets import QApplication, QScrollArea, QWidget
    app = QApplication.instance()
    page.resize(1400, 900)
    page.show()
    app.processEvents()
    assert page.panel_min_width() <= 240
    for name, w, inner in page._panels():
        assert inner.minimumSizeHint().width() <= 220, name
    for width in (220, 280, 420):
        page.split.setSizes([width, 1400 - 2 * width, width])
        app.processEvents()
        for tabs in (page.left, page.side):
            assert abs(tabs.width() - width) <= 2
            for i in range(tabs.count()):
                tabs.setCurrentIndex(i)
                app.processEvents()
                w = tabs.widget(i)
                inner = w.widget() if isinstance(w, QScrollArea) else w
                room = w.viewport().width() if isinstance(w, QScrollArea) else w.width()
                assert inner.width() <= room, (tabs.tabText(i), width, inner.width(), room)
                for d in inner.findChildren(QWidget):
                    if d.isVisibleTo(inner) and d.width() > 0:
                        right = d.mapTo(inner, d.rect().topRight()).x()
                        assert right <= inner.width(), (tabs.tabText(i), width, type(d).__name__, right)
        # the colour wheel: square, and the same size after the colour and a stroke change what is under it
        page.show_tab("Colour")
        app.processEvents()
        wheel = page.wheel                     # drawn as a circle of side min(width, height), centred
        side = min(wheel.width(), wheel.height())
        assert wheel.height() == page.picker_stack.height() == max(150, min(wheel.width(), 320))
        assert 150 <= side <= 320 and side == min(wheel.width(), 320)
        for col in ((0.8, 0.2, 0.1), (0.1, 0.6, 0.3), (0.2, 0.3, 0.9), (0.9, 0.9, 0.2), (0.5, 0.1, 0.6)):
            page.set_colour(col)
            page._remember_colour()
        page.canvas.stroke_from(_line())
        app.processEvents()
        assert min(wheel.width(), wheel.height()) == side and wheel.height() == max(150, min(wheel.width(), 320)), \
            (width, wheel.width(), wheel.height())
    page.split.setSizes([300, 800, 300])


def test_wrapping_row_and_shortened_texts(page):
    """The pieces W1 is built from, with known answers: a wrapping row's minimum is its widest child and it is
    taller when narrower; a shortened button keeps its full text and shows it as the tooltip."""
    from PySide6.QtWidgets import QApplication, QPushButton, QWidget
    from studio.app.paint.widgets import ElideButton, ElideCheckBox, FlowLayout
    app = QApplication.instance()
    host = QWidget()
    row = FlowLayout(host)
    bs = []
    for wd in (60, 80, 100):
        b = QPushButton("x")
        b.setFixedWidth(wd)
        row.addWidget(b)
        bs.append(b)
    assert row.minimumSize().width() == 100
    one_line = row.heightForWidth(400)
    assert row.heightForWidth(150) > one_line and row.heightForWidth(100) > row.heightForWidth(150)
    host.resize(400, one_line)
    host.show()
    app.processEvents()
    assert len({b.y() for b in bs}) == 1                      # wide enough: one line
    host.resize(150, row.heightForWidth(150))
    app.processEvents()
    assert len({b.y() for b in bs}) > 1 and all(b.geometry().right() < 150 for b in bs)
    long = "Clip to the layer below (shows only on its paint)"
    for cls in (ElideButton, ElideCheckBox):
        e = cls(long)
        assert e.minimumSizeHint().width() < e.sizeHint().width() // 2
        e.resize(90, e.sizeHint().height())
        e.show()
        app.processEvents()
        assert e.text() == long and e.toolTip() == long        # the full text, always
        e.resize(e.sizeHint().width() + 20, e.sizeHint().height())
        app.processEvents()
        assert e.toolTip() == ""                               # nothing cut, no tooltip added
        e.setToolTip("Its own words")
        e.resize(90, e.sizeHint().height())
        app.processEvents()
        assert e.toolTip() == "Its own words"                  # a tooltip of its own is kept
        e.deleteLater()
    host.deleteLater()
