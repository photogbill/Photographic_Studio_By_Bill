"""Mend (BUILD_PLAN_MEND.md): tools that fix what Check finds, each on a made-up figure with known truth.

* even_seams: a pale square patch with a hard edge (a step of about 20 in CIELAB) painted into a head's picture of
  noisy skin: after, no edge is over the rule, the patch's colour is the skin's round it, and the noise (the detail)
  is kept texel for texel.
* turn: a forearm turned 20 degrees forward reads 20 degrees, its hand joint lands where the turn puts it, the elbow
  stays; a garment-only turn moves no joint; pose_match sets the upper arms' angle.
* the check names its mends, and figure mend keeps a mend that helps and takes back one that makes a still worse.
* figure check --pose reads the garment on the posed figure, the file untouched.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from studio.engine.figure import editlist as EL, glb as G, limbs as LB, mend as MD, sheet as SH, tools as TL

import figure_synth as FS


@pytest.fixture(scope="module")
def patched(tmp_path_factory):
    """The made-up figure with a 256 px head picture: skin with fine noise, and a pale square patch on the face."""
    d = tmp_path_factory.mktemp("mend")
    src = str(d / "fig.glb")
    FS.build(src)
    fig = G.Figure(src)
    rng = np.random.default_rng(7)
    n = 256
    base = np.array([196.0, 140.0, 100.0])
    noise = rng.normal(0, 4.0, (n, n, 1))
    pic = base + noise
    pic[100:150, 60:110] += np.array([38.0, 30.0, 24.0])     # the patch: lighter, a hard step
    pic = np.clip(pic, 0, 255).astype(np.uint8)
    head_img = fig.base_colour_image(1)
    out = str(d / "patched.glb")
    G.write(fig, G.Changes(fig.X, images={head_img: pic}), out)
    return out, head_img, noise[..., 0]


def test_even_seams_takes_a_patch_out_and_keeps_the_detail(patched):
    path, img, noise = patched
    fig = G.Figure(path)
    st = TL.new_state(fig)
    name = [n for n in SH.part_names(fig) if n.startswith("Head/")][0]
    before = SH.measure(st, name)
    assert before["longest_mm"] > 40 and before.get("long_edges", 0) >= 1
    r = EL.apply_step(st, {"tool": "even_seams", "place": {"part": name}, "numbers": {"reach": 80}})
    assert r["after"][name]["longest_edge_mm"] < SH.EDGE_MM
    pic = st.images[img].astype(float)
    lab = SH.srgb_to_lab(pic[..., :3].astype(np.uint8))
    inside = lab[110:140, 70:100].reshape(-1, 3).mean(0)
    around = np.concatenate([lab[100:150, 30:50].reshape(-1, 3), lab[100:150, 120:140].reshape(-1, 3)]).mean(0)
    assert np.linalg.norm(inside - around) < 4.0               # the patch is the skin round it
    # the detail is kept: the fine noise inside the patch is the same texel for texel
    hp = pic[110:140, 70:100, 0] - pic[110:140, 70:100, 0].mean()
    nz = noise[110:140, 70:100] - noise[110:140, 70:100].mean()
    assert np.corrcoef(hp.ravel(), nz.ravel())[0, 1] > 0.85
    # far from the patch nothing changed
    orig = fig.image_array(img)
    assert np.abs(pic[10:30, 200:240, :3] - orig[10:30, 200:240, :3]).max() <= 1


def test_turn_a_forearm_reads_its_angle(tmp_path):
    p = str(tmp_path / "f.glb")
    FS.build(p)
    fig = G.Figure(p)
    st = TL.new_state(fig)
    regs = st.regions()
    ax = regs.axes["lower_arm_l"]
    elbow, hand = ax.start.copy(), ax.end.copy()
    r = EL.apply_step(st, {"tool": "turn", "place": {"region": "lower_arm_l"}, "numbers": {"forward": 20}})
    assert r["joints_moved"] >= 1
    jp = st.joint_pos()
    hk = regs.axes["lower_arm_l"].end_joint
    L = np.linalg.norm(hand - elbow)
    want = elbow + L * np.array([0.0, -math.cos(math.radians(20)), math.sin(math.radians(20))])
    assert np.linalg.norm(jp[hk] - want) < 0.003                # the hand joint went where the turn puts it
    d = jp[hk] - st.joint_pos()[regs.axes["lower_arm_l"].joints[0]]
    assert abs(math.degrees(math.atan2(d[2], -d[1])) - 20) < 0.5
    assert np.linalg.norm(st.joint_pos()[regs.axes["lower_arm_l"].joints[0]] - elbow) < 1e-9   # the elbow stays
    # the written figure carries the new joint and reads the same
    out = str(tmp_path / "turned.glb")
    G.write(fig, EL.changes(st), out)
    f2 = G.Figure(out)
    assert np.linalg.norm(f2.joints[hk].pos - jp[hk]) < 1e-4


def test_turn_garment_only_and_pose_match(tmp_path):
    p = str(tmp_path / "f.glb")
    FS.build(p, extras=True)
    fig = G.Figure(p)
    st = TL.new_state(fig)
    r = EL.apply_step(st, {"tool": "turn", "place": {"region": "chest", "parts": ["Costume"]},
                           "numbers": {"twist": 5}})
    assert r["joints_moved"] == 0 and not st.joint_off.any() and r["moved_points"] > 0
    body = np.isin(fig.part_of, [k for k, q in enumerate(fig.parts) if q.mesh_name == "Body"])
    assert np.allclose(st.X[body], fig.X[body])                 # only the garment moved
    st = TL.new_state(fig)
    r = EL.apply_step(st, {"tool": "pose_match", "place": {}, "numbers": {"apart_deg": 30}})
    for k in ("upper_arm_l", "upper_arm_r"):
        assert abs(r["after_deg"][k] - 30) < 0.5


def test_check_names_mends_and_mend_keeps_only_what_helps(tmp_path):
    p = str(tmp_path / "f.glb")
    FS.build(p, extras=True)
    fig = G.Figure(p)
    st = TL.new_state(fig)
    data = MD.check(st)
    kinds = {f["finding"]: f for f in data["findings"]}
    assert "skin_through_cloth" in kinds and kinds["skin_through_cloth"]["mend"]["tool"] == "cover"
    # a mend that helps is kept; one that bares the body (the dress twisted off it) is taken back
    bad = {"finding": "sleeve:test", "what": "made up", "mend": {"tool": "turn", "place": {"region": "chest",
           "parts": ["Costume"]}, "numbers": {"twist": 40}}}
    rep = MD.run(st, [kinds["skin_through_cloth"], bad])
    did = {t["finding"]: t for t in rep["tried"]}
    assert did["skin_through_cloth"]["kept"] is True
    assert did["sleeve:test"]["kept"] is False
    assert len(rep["kept"]) == 1 and rep["kept"][0]["tool"] == "cover"
    assert not MD.check(st)["skin_through_cloth"]["spots"]
    # the JSON of a check carries its findings back in
    assert [f["finding"] for f in MD.from_json({"data": data})] == [f["finding"] for f in data["findings"]]


def test_check_posed_leaves_the_figure(tmp_path):
    p = str(tmp_path / "f.glb")
    FS.build(p, extras=True)
    fig = G.Figure(p)
    st = TL.new_state(fig)
    X0 = st.X.copy()
    r = LB.check_posed(st, "arms_down")
    assert np.array_equal(st.X, X0) and r["lines"]
    with pytest.raises(ValueError):
        LB.pose_turns("cartwheel")


def _costume_variant(tmp_path, move):
    """The made-up figure with its dress (a tube) changed by ``move(points, uv)`` -> new points (points only move)."""
    p = str(tmp_path / "f.glb")
    FS.build(p, extras=True)
    fig = G.Figure(p)
    k = [i for i, q in enumerate(fig.parts) if q.mesh_name == "Costume"][0]
    q = fig.parts[k]
    X = fig.X.copy()
    uv = G.read_accessor(fig.doc, fig.bin, fig.doc["meshes"][q.mesh]["primitives"][0]["attributes"]["TEXCOORD_0"])
    X[q.start:q.stop] = move(X[q.start:q.stop].copy(), uv)
    out = str(tmp_path / "v.glb")
    G.write(fig, G.Changes(X), out)
    return out


def test_close_seam_shuts_a_slit_of_known_gap(tmp_path):
    from studio.engine.figure import seams as SE

    def slit(P, uv):                                       # the picture seam's copies moved 1 cm round the tube
        last = uv[:, 0] > 0.999
        P[last, 0] += 0.01
        return P
    path = _costume_variant(tmp_path, slit)
    fig = G.Figure(path)
    st = TL.new_state(fig)
    g = SE.check(fig)
    seam = max(g["open_seams"], key=lambda r: r["length_m"])
    before = sum(x["length_m"] for x in g["open_seams"])
    assert before > 0.1                                    # the slit reads open (where no cuff joins it)
    r = EL.apply_step(st, {"tool": "close_seam", "place": {"at": seam["at"], "parts": ["Costume"]}, "numbers": {}})
    assert r["gap_before_mm"] > 8 and r["gap_after_mm"] < 2.0 and r["shut_share"] > 0.8
    g2 = SE.check(fig, X=st.X)
    assert sum(x["length_m"] for x in g2["open_seams"]) < 0.2 * before
    body = np.isin(fig.part_of, [k for k, q in enumerate(fig.parts) if q.mesh_name != "Costume"])
    assert np.array_equal(st.X[body], fig.X[body])         # only the garment moved


def test_relax_and_hem(tmp_path):
    from studio.engine.figure import garment as GA, seams as SE
    rng = np.random.default_rng(1)

    def rough(P, uv):
        top = uv[:, 1] > 0.999                              # the collar: its top ring, zig-zagged up and down 4 mm
        idx = np.nonzero(top)[0]
        P[idx, 1] += np.where(np.arange(len(idx)) % 2 == 0, 0.004, -0.004)
        mid = (uv[:, 1] > 0.4) & (uv[:, 1] < 0.6)           # lumps round the middle
        P[mid, 2] += np.where(P[mid, 2] > 0, 1, -1) * rng.uniform(0, 0.004, mid.sum())
        return P
    path = _costume_variant(tmp_path, rough)
    fig = G.Figure(path)
    st = TL.new_state(fig)
    k = [i for i, q in enumerate(fig.parts) if q.mesh_name == "Costume"][0]
    sel = fig.part_of == k
    top = sel & (fig.X[:, 1] > 1.32)
    at = fig.X[top][0]
    order, walked, _ = GA._loop_near(st, [k], at)
    before = GA.raggedness(GA._welded(st)[order], walked)
    r = EL.apply_step(st, {"tool": "hem", "place": {"at": [float(x) for x in at], "parts": ["Costume"]},
                           "numbers": {}})
    assert r["ragged_after_mm"] < 0.35 * before
    assert abs(st.X[top, 1].mean() - fig.X[top, 1].mean()) < 0.001    # the edge's height kept
    # relax: the lumps flatten, the tube does not shrink
    mid = sel & (np.abs(fig.X[:, 1] - 1.175) < 0.03)
    def lumpiness(X):
        rad = np.hypot(X[mid, 0], X[mid, 2] / 0.65)
        return float(np.std(rad)), float(np.mean(rad))
    s0, m0 = lumpiness(st.X)
    EL.apply_step(st, {"tool": "relax", "place": {"parts": ["Costume"], "region": "chest"}, "numbers": {"strength": 1}})
    EL.apply_step(st, {"tool": "relax", "place": {"parts": ["Costume"], "region": "waist"}, "numbers": {"strength": 1}})
    s1, m1 = lumpiness(st.X)
    assert s1 < 0.7 * s0 and abs(m1 - m0) / m0 < 0.02
    del SE


def test_heal_auto_finds_its_own_source(tmp_path):
    p = str(tmp_path / "f.glb")
    FS.build(p)
    fig = G.Figure(p)
    rng = np.random.default_rng(5)
    n = 256
    pic = np.array([196.0, 140.0, 100.0]) + rng.normal(0, 3.0, (n, n, 1))
    yy, xx = np.mgrid[:n, :n]
    spot = (yy - 128) ** 2 + (xx - 90) ** 2 < 7 ** 2
    pic[spot] += np.array([40.0, 34.0, 30.0])
    img = fig.base_colour_image(1)
    out = str(tmp_path / "spot.glb")
    G.write(fig, G.Changes(fig.X, images={img: np.clip(pic, 0, 255).astype(np.uint8)}), out)
    f2 = G.Figure(out)
    st = TL.new_state(f2)
    name = [x for x in SH.part_names(f2) if x.startswith("Head/")][0]
    assert SH.measure(st, name)["longest_mm"] > SH.EDGE_MM
    r = EL.apply_step(st, {"tool": "heal_auto", "place": {"part": name}, "numbers": {}})
    assert r["spots"] and "source" in r["spots"][0]
    assert r["after"][name] < SH.EDGE_MM


def test_symmetry_mass_and_fit_outline(tmp_path):
    from studio.engine.figure import build as BD
    p = str(tmp_path / "f.glb")
    FS.build(p)
    fig = G.Figure(p)
    # symmetry: the left thigh made 1 cm fatter (a lopsided body) comes back to its mirror
    st = TL.new_state(fig)
    EL.apply_step(st, {"tool": "mass", "place": {"region": "upper_leg_l"}, "numbers": {"cm": 1.0}})
    regs = st.regions()
    w = regs.weight("upper_leg_l")
    mid = (w > 0.9) & (np.abs(fig.X[:, 1] - 0.73) < 0.02)
    grow = np.linalg.norm(st.X[mid] - fig.X[mid], axis=1)
    assert 0.008 < np.median(grow) < 0.0105                     # the middle of the thigh: 1 cm out
    ends = (w > 0.1) & (np.abs(fig.X[:, 1] - 0.52) < 0.01) & (fig.X[:, 0] > 0)   # at the knee: nothing
    assert np.median(np.linalg.norm(st.X[ends] - fig.X[ends], axis=1)) < 0.002
    r = EL.apply_step(st, {"tool": "symmetry", "place": {}, "numbers": {"amount": 1.0}})
    assert r["mirror_gap_after_mm"] < 0.5 * r["mirror_gap_before_mm"]
    # fit_outline: an outline of the same figure with thighs 20 % wider; the fit reaches it
    st2 = TL.new_state(fig)
    EL.apply_step(st2, {"tool": "width", "place": {"region": "thighs"}, "numbers": {"amount": 0.2, "which": "side"}})
    used = np.zeros(fig.N, bool)
    used[fig.T.ravel()] = True
    H = float(st2.X[used, 1].max() - st2.X[used, 1].min())
    mask, bot, top, lo_x, _, _ = BD._figure_mask(st2, 0, 600 / H, used)
    from PIL import Image
    pic = str(tmp_path / "outline.png")
    Image.fromarray((mask * 255).astype(np.uint8)).save(pic)
    st3 = TL.new_state(fig)
    hip = (regs.weight("upper_leg_l") > 0.5) & (np.abs(fig.X[:, 1] - 0.75) < 0.02)   # the thigh's outer edge
    before = st3.X[hip, 0].max()
    r = EL.apply_step(st3, {"tool": "fit_outline", "place": {"picture": pic}, "numbers": {"most_cm": 6}})
    want = st2.X[hip, 0].max()
    got = st3.X[hip, 0].max()
    assert r["front"]["picture_outline"] == "outline given"
    assert abs(got - want) < 0.35 * abs(want - before)          # most of the way to the picture's width
    head = regs.weight("head") > 0.9
    assert np.allclose(st3.X[head], fig.X[head])                # the head is kept


def test_decast_takes_a_green_cast_out_of_dark_cloth_only():
    from studio.engine.figure import decast as DC
    rng = np.random.default_rng(2)
    pic = np.zeros((64, 96, 3), np.float64)
    pic[:, :32] = (22, 34, 24)                               # black cloth tinted green (the cast)
    pic[:, 32:64] = (90, 20, 30)                             # dark red cloth: a colour of its own
    pic[:, 64:] = (60, 200, 80)                              # bright green: not dark, kept
    pic = np.clip(pic + rng.normal(0, 1.0, pic.shape), 0, 255).astype(np.uint8)
    new, rep = DC.decast_picture(pic, "green")
    lab0 = DC._oklab(pic.reshape(-1, 3) / 255.0).reshape(pic.shape)
    lab1 = DC._oklab(new.reshape(-1, 3) / 255.0).reshape(pic.shape)
    tint0 = np.hypot(lab0[:, :32, 1], lab0[:, :32, 2]).mean()
    tint1 = np.hypot(lab1[:, :32, 1], lab1[:, :32, 2]).mean()
    assert tint1 < 0.3 * tint0                                # the cast is gone
    assert abs(lab1[:, :32, 0].mean() - lab0[:, :32, 0].mean()) < 0.01       # its lightness kept
    assert np.abs(lab1[:, 32:64] - lab0[:, 32:64]).max() < 0.01                # the red cloth keeps its red
    assert np.array_equal(new[:, 64:], pic[:, 64:])           # bright cloth untouched
    assert rep["tinted_share_after"] < rep["tinted_share_before"]


def test_skin_tone_findings_name_skin_match_and_mend_keeps_it(tmp_path):
    # M12 for skin measure: the made-up figure's body is lighter and pinker than its face; each part that shows is a
    # finding whose mend is skin_match (under cloth: no mend), and figure mend keeps it when the part reads closer
    p = str(tmp_path / "f.glb")
    FS.build(p, extras=True)
    st = TL.new_state(G.Figure(p))
    data = MD.check(st, tone=True)
    f = {x["finding"]: x for x in data["findings"]}
    assert f["tone:hands"]["mend"] == {"tool": "skin_match", "place": {"only": ["hands"]}, "numbers": {}}
    assert f["tone:arms (under cloth)"]["mend"] is None
    before = MD._score(data)["tone_hands"]
    rep = MD.run(st, [f["tone:hands"]])
    assert rep["kept"] and rep["kept"][0]["tool"] == "skin_match"
    assert rep["after"]["tone_hands"] < 0.5 * before
    # on a picture the same reading names the command instead
    tf = MD.tone_findings(data["skin_tone"], figure=False)
    assert all(x["mend"] is None for x in tf) and any("skin match" in x.get("command", "") for x in tf)


def test_render_findings_name_close_seam_and_decast(tmp_path):
    # M12 for check render: cloth missing on a forearm names close_seam on that region (found by the region alone,
    # no place given) and a key left on cloth names decast
    res = {"parts": {"left forearm": {"verdict": "redo", "cloth_missing": {"model": {"share": 0.35, "cm": 5.0},
                                                                          "colour": {"share": 0.3, "cm": 4.0}}},
                     "torso": {"verdict": "pass", "cloth_missing": {"model": {"share": 0.02, "cm": 1.0}}}},
           "surface": {"torso": {"verdict": "redo", "key_share": {"key": "green", "hue": {"value": 0.4},
                                                                   "rgb": {"value": 0.35}}}}}
    fs = {x["finding"]: x for x in MD.render_findings(res, "green")}
    assert fs["render_cloth:lower_arm_l"]["mend"]["tool"] == "close_seam"
    assert fs["render_cloth:lower_arm_l"]["mend"]["place"] == {"region": "lower_arm_l"}
    assert fs["render_key:torso"]["mend"]["tool"] == "decast"
    assert "render_cloth:chest" not in fs

    def slit(P, uv):
        P[uv[:, 0] > 0.999, 0] += 0.01
        return P
    fig = G.Figure(_costume_variant(tmp_path, slit))
    st = TL.new_state(fig)
    r = EL.apply_step(st, {"tool": "close_seam", "place": {"region": "waist", "parts": ["Costume"]}, "numbers": {}})
    assert r["gap_before_mm"] > 8 and r["gap_after_mm"] < 2.0
