"""Figure: touching up rigged 3-D figures (studio/engine/figure, BUILD_PLAN_FIGURE.md).

Every test runs on the made-up rigged figure of figure_synth.py, whose truth is known (chin 1.52 m, pit 1.40 m,
crown 1.75 m, the face shape 'puff' pushing the head's sides out by 1 cm, a doubled body, a separate head)."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
import figure_synth as FS  # noqa: E402

from studio.engine.figure import editlist as EL, glb as G, measure as MS, regions as RG  # noqa: E402
from studio.engine.figure import skin as SK, stills as SS, tools as TL  # noqa: E402


@pytest.fixture()
def fig_path(tmp_path):
    p = tmp_path / "figure.glb"
    FS.build(str(p))
    return str(p)


def _write(fig, st, path):
    return G.write(fig, EL.changes(st), path)


def test_read_and_write_back_untouched(fig_path, tmp_path):
    fig = G.Figure(fig_path)
    assert fig.rigged and len(fig.joints) == len(FS.JOINTS)
    assert [p.mesh_name for p in fig.parts] == ["Body", "Body", "Head"]
    # the body's two parts carry the same points: welded into one place each
    p0, p1 = fig.parts[0], fig.parts[1]
    assert np.array_equal(fig.X[p0.start:p0.stop], fig.X[p1.start:p1.stop])
    assert fig.U < fig.N
    out = str(tmp_path / "same_Studio.glb")
    _write(fig, TL.new_state(fig), out)
    d0, b0 = G.read_glb_bytes(fig_path)
    d1, b1 = G.read_glb_bytes(out)
    for i in range(len(d0["accessors"])):
        assert np.array_equal(G.read_accessor(d0, b0, i, False), G.read_accessor(d1, b1, i, False))
    assert {k for k in set(d0) | set(d1) if d0.get(k) != d1.get(k)} == {"extras"}
    assert d1["extras"]["studio_figure"]["source_sha256"] == fig.sha256
    assert d1["asset"]["generator"] == d0["asset"]["generator"]        # the maker's own, kept


def test_regions_from_the_rig(fig_path):
    fig = G.Figure(fig_path)
    regs = RG.find(fig)
    assert regs.front == 1 and abs(regs.centre_x) < 1e-9
    jr = dict(zip([j.name for j in fig.joints], regs.joint_region))
    assert jr["mixamorig:Neck"] == "neck" and jr["mixamorig:Head"] == "head"
    assert jr["mixamorig:LeftArm"] == "upper_arm_l" and jr["mixamorig:RightForeArm"] == "lower_arm_r"
    assert jr["mixamorig:Spine2"] == "chest" and jr["mixamorig:LeftToeBase"] == "foot_l"
    assert regs.how["jaw"] == "estimated" and regs.how["neck"] == "rig"
    ax = regs.axes["neck"]
    assert ax.child_region == "head" and ax.parent_region == "chest"
    assert abs(ax.length - 0.13) < 1e-6
    head = regs.weight("head")
    hp = fig.parts[2]
    assert np.all(head[hp.start:hp.stop] > 0.99)
    assert RG.resolve("shoulders", regs) == ["shoulder_l", "shoulder_r"]
    assert RG.resolve("left forearm", regs) == ["lower_arm_l"]
    with pytest.raises(ValueError):
        RG.resolve("nek", regs)


def test_measure_against_truth(fig_path):
    fig = G.Figure(fig_path)
    m = MS.measure(fig)
    it = {i["key"]: i for i in m["items"]}
    assert abs(m["points"]["crown"] - FS.CROWN) < 1e-4
    assert abs(m["points"]["chin"][1] - FS.CHIN) < 0.015
    assert abs(m["points"]["pit"][1] - FS.PIT) < 0.01
    assert it["neck_length"]["how"] == "estimated" and it["neck_length"]["colour"] == "amber"
    assert it["height"]["colour"] == "cyan"
    assert it["neck_length"]["share"] > 0.5
    assert any("neck is long" in v for v in m["verdicts"])


def test_length_moves_the_rig_with_it(fig_path, tmp_path):
    fig = G.Figure(fig_path)
    st = TL.new_state(fig)
    m0 = MS.measure(fig)
    r = EL.apply_step(st, {"tool": "length", "place": {"region": "neck"}, "numbers": {"amount": -0.3}})
    assert abs(r["changes_m"]["neck"] + 0.039) < 1e-9
    hk = [k for k, j in enumerate(fig.joints) if j.name.endswith(":Head")][0]
    assert np.allclose(st.joint_off[hk], [0, -0.039, 0])
    # the head moved down whole; the pit stayed
    hp = fig.parts[2]
    assert np.allclose(st.X[hp.start:hp.stop] - fig.X[hp.start:hp.stop], [0, -0.039, 0], atol=1e-9)
    m1 = MS.measure(fig, st.X, None, st.joint_pos())
    n0 = [i for i in m0["items"] if i["key"] == "neck_length"][0]["value_m"]
    n1 = [i for i in m1["items"] if i["key"] == "neck_length"][0]["value_m"]
    assert abs((n0 - n1) - 0.039) < 0.008
    out = str(tmp_path / "short_Studio.glb")
    rep = _write(fig, st, out)
    assert rep["joints_moved"] == 1
    g = G.Figure(out)
    gh = [j for j in g.joints if j.name.endswith(":Head")][0]
    assert np.allclose(gh.pos, np.asarray(FS.JOINTS[5][2]) + [0, -0.039, 0], atol=1e-6)
    node_t = g.doc["nodes"][gh.node]["translation"]
    assert abs(node_t[1] - 0.091) < 1e-6
    an = g.doc["animations"][0]
    for c in an["channels"]:
        if c["target"]["node"] == gh.node and c["target"]["path"] == "translation":
            keys = G.read_accessor(g.doc, g.bin, an["samplers"][c["sampler"]]["output"])
            assert np.allclose(keys, node_t, atol=1e-6)
    from studio.engine.io import gltf as GL
    doc, b = GL.read_glb(out)
    assert GL.validate(doc, b) == []


def test_face_shapes_follow_a_width_edit(fig_path, tmp_path):
    fig = G.Figure(fig_path)
    st = TL.new_state(fig)
    EL.apply_step(st, {"tool": "width", "place": {"region": "head"}, "numbers": {"amount": 0.2, "which": "side"}})
    acc = fig.parts[2].target_pos[0]
    d = st.deltas[acc]
    assert abs(np.abs(d[:, 0]).max() - 0.012) < 1e-6         # the sideways push scaled with the head's width
    out = str(tmp_path / "wide_Studio.glb")
    rep = _write(fig, st, out)
    assert rep["shapes_changed"] == 1
    g = G.Figure(out)
    d2 = G.read_accessor(g.doc, g.bin, acc)
    assert abs(np.abs(d2[:, 0]).max() - 0.012) < 1e-6


def test_grab_keeps_doubled_points_together_and_is_capped(fig_path, tmp_path):
    fig = G.Figure(fig_path)
    st = TL.new_state(fig)
    seam = fig.parts[0].start + 0                         # the torso's seam: column 0 and column 28 are one place
    c = fig.X[seam]
    r = EL.apply_step(st, {"tool": "grab", "place": {"at": list(c)}, "numbers": {"move": [0, 0, 0.5],
                                                                                 "radius": 0.05, "soft": 1.0}})
    assert "capped" in r.get("note", "")
    assert r["move_m"] <= 0.6 * 0.05 + 1e-9
    P = np.zeros((fig.U, 3))
    P[fig.weld] = st.X
    assert np.abs(P[fig.weld] - st.X).max() == 0.0
    p0, p1 = fig.parts[0], fig.parts[1]
    assert np.array_equal(st.X[p0.start:p0.stop], st.X[p1.start:p1.stop])
    # symmetry: the same on the other side
    st2 = TL.new_state(fig)
    EL.apply_step(st2, {"tool": "grab", "place": {"at": [0.18, 1.25, 0.04]}, "numbers": {
        "move": {"left": 0.01}, "radius": 0.05, "symmetry": True}})
    d = st2.X - fig.X
    left, right = d[fig.X[:, 0] > 0.1], d[fig.X[:, 0] < -0.1]
    assert left[:, 0].max() > 0.005 and right[:, 0].min() < -0.005
    # untouched points keep their exact normals
    out = str(tmp_path / "grab_Studio.glb")
    _write(fig, st, out)
    g = G.Figure(out)
    far = np.linalg.norm(fig.X - c, axis=1) > 0.2
    assert np.array_equal(g.normals0[far].astype(np.float32), fig.normals0[far].astype(np.float32))


def test_smooth_and_inflate(fig_path):
    fig = G.Figure(fig_path)
    st = TL.new_state(fig)
    c = np.array([0.0, 1.2, 0.084])
    EL.apply_step(st, {"tool": "grab", "place": {"at": list(c)}, "numbers": {"move": [0, 0, 0.01], "radius": 0.02,
                                                                            "soft": 0.5}})
    bump = (st.X - fig.X)[:, 2].max()
    EL.apply_step(st, {"tool": "smooth", "place": {"at": list(c)}, "numbers": {"radius": 0.04, "strength": 1}})
    for _ in range(3):
        EL.apply_step(st, {"tool": "smooth", "place": {"at": list(c)}, "numbers": {"radius": 0.04, "strength": 1}})
    assert (st.X - fig.X)[:, 2].max() < 0.8 * bump
    st2 = TL.new_state(fig)
    a = np.array([0.18 + 0.04, 1.25, 0.0])
    EL.apply_step(st2, {"tool": "inflate", "place": {"at": list(a)}, "numbers": {"radius": 0.05, "strength": 1}})
    r0 = np.hypot(fig.X[:, 0] - 0.18, fig.X[:, 2])
    r1 = np.hypot(st2.X[:, 0] - 0.18, st2.X[:, 2])
    near = np.linalg.norm(fig.X - a, axis=1) < 0.02
    assert (r1[near] - r0[near]).mean() > 0


def test_edit_list_undo_redo_and_replay(fig_path, tmp_path):
    fig = G.Figure(fig_path)
    el = EL.EditList(fig_path, fig)
    el.add("length", {"region": "neck"}, {"amount": -0.1}, "hand")
    el.add("width", {"region": "waist"}, {"amount": -0.05}, "claude")
    el.save()
    lines = open(el.path, encoding="utf-8").read().splitlines()
    assert len(lines) == 3 and json.loads(lines[0])["layout"] == fig.layout()
    el2 = EL.EditList(fig_path)
    assert [s["who"] for s in el2.steps] == ["hand", "claude"]
    assert el2.undo()[0]["tool"] == "width" and len(el2.done()) == 1
    assert el2.redo()[0]["tool"] == "width" and len(el2.done()) == 2
    el2.undo()
    el2.add("grab", {"region": "neck"}, {"move": [0, 0.001, 0]})
    assert [s["tool"] for s in el2.steps] == ["length", "grab"]      # the undone step dropped
    # replay onto a second figure with the same layout: the same result
    other = str(tmp_path / "other.glb")
    FS.build(other)
    f2 = G.Figure(other)
    el2.check_layout(f2)
    s1, _ = EL.replay(fig, el2.done())
    s2, _ = EL.replay(f2, el2.done())
    assert np.allclose(s1.X, s2.X)
    # a figure with another layout is refused
    bad = EL.EditList(fig_path)
    bad.header["layout"] = [["Body", 1]]
    with pytest.raises(G.FigureError):
        bad.check_layout(fig)


def test_stills_without_a_window(fig_path):
    fig = G.Figure(fig_path)
    img = SS.draw(fig, fig.X, "front", 160)
    assert img.shape == (160, 160, 3)
    bg = img[2, 2].astype(int)
    assert (np.abs(img.astype(int) - bg).sum(2) > 30).mean() > 0.03     # the figure is in the picture
    st = TL.new_state(fig)
    EL.apply_step(st, {"tool": "length", "place": {"region": "neck"}, "numbers": {"amount": -0.2}})
    sheet = SS.sheet(fig, st.X, ("front", "side", "close"), 128, region="neck")
    assert sheet.shape == (128, 384, 3)
    pair = SS.pair(fig, fig.X, st.X, "side", 128, region="neck")
    assert pair.shape == (128, 384, 3)


def test_blend_line_evens_the_neck(fig_path, tmp_path):
    fig = G.Figure(fig_path)
    st = TL.new_state(fig)
    r = EL.apply_step(st, {"tool": "blend_line", "place": {"parts": ["Head", "Body"]}, "numbers": {"width": 0.03}})
    assert r["texels"] > 0 and r["difference_before"] > 0.05
    line = SK.meeting_line(st, *SK._parts_named(fig, ["Head", "Body"]), 0.0225)
    tx = SK.Texels(st, SK._tris_near(st, line, 0.006))
    from scipy.spatial import cKDTree
    d, _ = cKDTree(line).query(tx.pos)
    col = tx.colours()
    a = col[(d < 0.004) & np.isin(tx.part, [2])].mean(0)
    b = col[(d < 0.004) & np.isin(tx.part, [0, 1])].mean(0)
    assert np.abs(a - b).mean() < 0.5 * r["difference_before"]
    out = str(tmp_path / "blend_Studio.glb")
    rep = _write(fig, st, out)
    assert rep["pictures_changed"] >= 1
    g = G.Figure(out)
    for i in range(len(g.doc["images"])):
        assert g.image_array(i).shape == fig.image_array(i).shape
    from studio.engine.io import gltf as GL
    doc, b = GL.read_glb(out)
    assert GL.validate(doc, b) == []
    assert np.array_equal(g.X, fig.X)                         # a skin edit moves no point


def test_clone_and_heal_take_skin_from_the_source(fig_path):
    fig = G.Figure(fig_path)
    st = TL.new_state(fig)
    target = [0.0, 1.2, 0.084]                               # the chest (the pink picture)
    source = [0.0, 1.66, 0.13]                               # the face (the tan picture)
    EL.apply_step(st, {"tool": "clone", "place": {"at": target, "source": source},
                       "numbers": {"radius": 0.03, "strength": 1, "soft": 0.3}})
    pic = st.images[0]
    assert (pic[..., 0].astype(int) < 220).any()            # some of the body picture took the head's tan
    st2 = TL.new_state(fig)
    EL.apply_step(st2, {"tool": "heal", "place": {"at": target, "source": source},
                        "numbers": {"radius": 0.03, "strength": 1, "soft": 0.3}})
    # heal keeps this place's own colour (both pictures are flat: nothing to bring but the colour)
    assert np.abs(st2.images[0].astype(int) - fig.image_array(0).astype(int)).max() <= 2
    st3 = TL.new_state(fig)
    r = EL.apply_step(st3, {"tool": "soften", "place": {"at": target}, "numbers": {"radius": 0.03}})
    assert r["texels"] > 0


def test_maker_marks_become_regions(fig_path):
    fig = G.Figure(fig_path)
    md = os.path.join(os.path.dirname(fig_path), "marks")
    os.makedirs(md)
    faces = np.nonzero(fig.tri_part == 2)[0][:40].tolist()
    with open(os.path.join(md, "brow.lift.json"), "w", encoding="utf-8") as fh:
        json.dump({"mark": "brow", "faces": faces, "model_sha256": fig.sha256}, fh)
    with open(os.path.join(md, "old.lift.json"), "w", encoding="utf-8") as fh:
        json.dump({"mark": "old", "faces": faces, "model_sha256": "0" * 64}, fh)
    regs = RG.find(fig)
    assert "mark:brow" in regs.names and regs.how["mark:brow"] == "maker"
    assert "mark:old" not in regs.names and any("another version" in n for n in regs.notes)
    assert regs.weight("mark:brow").sum() > 0


def test_every_method_says_what_it_is_for():
    for k in TL.SHAPE_TOOLS:
        assert len(TL.METHODS[k]) == 2 and all(TL.METHODS[k])
    for k in EL.SKIN_TOOLS:
        assert len(SK.METHODS[k]) == 2 and all(SK.METHODS[k])


def test_smooth_leaves_points_no_triangle_uses(fig_path):
    """A point no triangle uses has no neighbours: smoothing must not pull it anywhere (it once went to the
    origin, 16 cm on a delivered figure)."""
    fig = G.Figure(fig_path)
    used = np.zeros(fig.U, bool)
    used[fig.TU.ravel()] = True
    lone = np.nonzero(~used[fig.weld])[0]
    assert len(lone) == 2                                 # the stray point, once in each of the body's two parts
    st = TL.new_state(fig)
    X0 = st.X.copy()
    c = np.array([0.0, 1.2, 0.084])
    EL.apply_step(st, {"tool": "smooth", "place": {"at": list(c)}, "numbers": {"radius": 0.05, "strength": 1}})
    assert np.array_equal(st.X[lone], X0[lone])
    assert np.abs(st.X - X0).max() < 0.01


# ---- eyes, skin through clothes, proportions (BUILD_PLAN_FIGURE section 2) -------------------------------------
@pytest.fixture()
def extras_path(tmp_path):
    p = tmp_path / "extras.glb"
    FS.build(str(p), extras=True)
    return str(p)


def test_eyes_report_and_align(extras_path, tmp_path):
    from studio.engine.figure import eyes as EY
    fig = G.Figure(extras_path)
    st = TL.new_state(fig)
    rep = {e["side"]: e for e in EY.report(st)["eyes"]}
    assert abs(rep["left"]["turned_in_deg"]) < 0.5
    assert abs(rep["right"]["turned_in_deg"] - FS.EYE_IN_DEG) < 0.5      # the planted turn, found
    assert abs(EY.report(st)["height_difference_m"] - 0.002) < 3e-4      # the planted 2 mm
    J0 = st.joint_pos().copy()
    EL.apply_step(st, {"tool": "eyes", "place": {}, "numbers": {}})
    after = EY.report(st)
    for e in after["eyes"]:
        assert abs(e["turned_in_deg"]) < 0.5 and abs(e["up_deg"]) < 0.5
    assert abs(after["height_difference_m"]) < 3e-4
    names = [j.name.split(":")[-1] for j in fig.joints]
    ji = [names.index(n) for n in ("Eye_L", "Eye_R")]
    assert abs(st.joint_pos()[ji[0], 1] - st.joint_pos()[ji[1], 1]) < 3e-4     # the eye bones moved with them
    assert np.linalg.norm(st.joint_pos()[ji] - J0[ji]) > 0
    out = str(tmp_path / "eyes_Studio.glb")
    _write(fig, st, out)
    back = TL.new_state(G.Figure(out))
    assert all(abs(e["turned_in_deg"]) < 0.5 for e in EY.report(back)["eyes"])


def test_eye_turn_one_eye(extras_path):
    from studio.engine.figure import eyes as EY
    st = TL.new_state(G.Figure(extras_path))
    EL.apply_step(st, {"tool": "eyes", "place": {"which": "left"}, "numbers": {"mode": "turn", "left": 5.0}})
    rep = {e["side"]: e for e in EY.report(st)["eyes"]}
    assert 4.0 < abs(rep["left"]["turned_in_deg"]) < 6.0
    assert abs(rep["right"]["turned_in_deg"] - FS.EYE_IN_DEG) < 0.5       # the other eye untouched


def test_eye_colour_changes_the_iris_only(extras_path):
    from studio.engine.figure import eyes as EY
    fig = G.Figure(extras_path)
    st = TL.new_state(fig)
    r = EL.apply_step(st, {"tool": "eye_colour", "place": {}, "numbers": {"preset": "green", "amount": 1.0}})
    assert r["eyes"] and r["eyes"][0]["texels"] > 0
    (img, new), = st.images.items()
    old = fig.image_array(img)
    ch = np.any(np.abs(new.astype(int) - old.astype(int)) > 2, axis=-1)
    assert 0 < ch.mean() < 0.9                                            # some of the picture, not all
    g = new[ch].astype(float).mean(0)
    assert g[1] > g[2] and g[1] > g[0] - 10                               # green leads where it changed
    assert "eye_colour" in EY.METHODS and all(EY.METHODS["eye_colour"])


def test_skin_through_clothes_found_and_covered(extras_path):
    from studio.engine.figure import cloth as CL
    fig = G.Figure(extras_path)
    st = TL.new_state(fig)
    spots = CL.pokes(st, None)["spots"]
    assert len(spots) == 1                                                # only the planted bump
    assert np.linalg.norm(np.array(spots[0]["at"])[:2] - np.array(FS.BUMP)[:2]) < 0.02
    X0 = st.X.copy()
    EL.apply_step(st, {"tool": "cover", "place": {}, "numbers": {}})
    assert CL.pokes(st, None)["spots"] == []
    moved = np.linalg.norm(st.X - X0, axis=1) > 1e-7
    assert moved.any() and np.linalg.norm(st.X - X0, axis=1).max() < 0.03
    for p in fig.parts:                                                   # the skin stays; the cloth moves
        if p.mesh_name in ("Body", "Head"):
            assert not moved[p.start:p.stop].any()
    st2 = TL.new_state(fig)
    EL.apply_step(st2, {"tool": "cover", "place": {}, "numbers": {"which": "skin"}})
    assert CL.pokes(st2, None)["spots"] == []


def test_proportion_targets(extras_path):
    st = TL.new_state(G.Figure(extras_path))
    r = EL.apply_step(st, {"tool": "proportion", "place": {"measure": "heads_tall"}, "numbers": {"to": 7.5}})
    assert abs(r["after"] - 7.5) < 0.05 and r["changed_by"] == "length"
    r = EL.apply_step(st, {"tool": "proportion", "place": {"measure": "head_ratio"}, "numbers": {"by": -0.05}})
    assert abs(r["after"] - r["target"]) < 0.01
    with pytest.raises(ValueError):
        EL.apply_step(st, {"tool": "proportion", "place": {"measure": "ears"}, "numbers": {"to": 1}})
