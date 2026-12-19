"""Check, for the 3-D tool's build H: skin judged where it shows, the hands alone matched, the hair above the crown left
out of a render, and the finders' points given back. On made-up figures and people with known truth
(tests/figure_synth.py, tests/check_synth.py)."""
from __future__ import annotations

import numpy as np

import check_synth as S
import figure_synth as FS_
from studio.engine.check import render as CR, skintone as STN
from studio.engine.figure import glb as FG

HEAD_TAN = (196, 140, 100)


def _figure(tmp_path, paint=None, size=512):
    """The made-up figure with a dress over the torso (extras), its body picture laid out by place (u from x, v from
    height) so a region of the body can be painted by where it is, all in the head's tan; ``paint(x, y)`` gives a
    boolean picture of texels to make lighter."""
    p = str(tmp_path / "fig.glb")
    FS_.build(p, extras=True)
    fig = FG.Figure(p)
    fig.UV[:] = np.c_[(fig.X[:, 0] + 0.7) / 1.4, 1.0 - fig.X[:, 1] / 1.9]
    img = np.zeros((size, size, 3), np.uint8)
    img[:] = HEAD_TAN
    if paint is not None:
        v, u = np.mgrid[0:size, 0:size] + 0.5
        x, y = u / size * 1.4 - 0.7, (1.0 - v / size) * 1.9
        light = paint(x, y)
        img[light] = (236, 196, 170)
    cache = fig.__dict__.setdefault("_images", {})
    for k in range(len(fig.doc.get("images", []))):
        cache[k] = img.copy() if k != 2 else fig.image_array(k)
    return fig


def test_skin_under_the_dress_is_found_by_where_the_cloth_is(tmp_path):
    fig = _figure(tmp_path)
    body = np.array([fig.parts[fig.tri_part[t]].mesh_name == "Body" for t in range(len(fig.T))])
    bt = np.nonzero(body)[0]
    under = STN.under_cloth(fig, bt)
    c = fig.X[fig.T[bt]].mean(1)
    torso = (np.abs(c[:, 0]) < 0.12) & (c[:, 1] > 1.06) & (c[:, 1] < 1.30)
    assert under[torso].mean() > 0.9                            # the torso under the dress
    hands = (np.abs(c[:, 0]) > 0.15) & (c[:, 1] < 0.88)
    legs = c[:, 1] < 0.9
    assert not under[hands].any() and not under[legs & ~hands].any()


def test_lighter_only_under_cloth_is_a_look_and_on_the_bare_hand_a_redo(tmp_path):
    under = _figure(tmp_path, lambda x, y: (np.abs(x) < 0.12) & (y > 1.06) & (y < 1.30))
    r = STN.measure_figure(under)
    assert r["verdict"] == "look", r["reasons"]
    assert any("under cloth" in x for x in r["reasons"])
    assert "chest" in r["under_cloth"]
    hand = _figure(tmp_path, lambda x, y: (np.abs(x) > 0.14) & (np.abs(x) < 0.23) & (y > 0.72) & (y < 0.88))
    r = STN.measure_figure(hand)
    assert r["verdict"] == "redo", r["reasons"]
    assert r["parts"]["hands"]["verdict"] == "redo"


def test_match_only_the_hands_leaves_the_rest(tmp_path):
    fig = _figure(tmp_path, lambda x, y: (np.abs(x) > 0.14) & (np.abs(x) < 0.23) & (y > 0.72) & (y < 0.88)
                  | ((np.abs(x) < 0.12) & (y > 1.06) & (y < 1.30)))
    before = fig.image_array(0).copy()
    images, rep = STN.match_figure(fig, only=["hands"])
    assert set(rep) == {"hands"}
    after = images[0]
    T = STN.figure_texels(fig, cover=False)
    hands, chest = T["hands"][1], T["chest"][1] & ~T["hands"][1]
    assert np.abs(after[hands][:, :3].astype(int) - before[hands].astype(int)).mean() > 3
    assert np.abs(after[chest][:, :3].astype(int) - before[chest].astype(int)).mean() < 0.5


def test_render_leaves_hair_above_the_crown_out_when_asked():
    p, op = S.person(sleeves=True)
    st, ost = S.person(sleeves=True)
    yy, xx = np.mgrid[0:p.shape[0], 0:p.shape[1]]
    head = op["pts"][S.pp.NOSE, :2]
    knot = np.hypot(xx - head[0], yy - (head[1] - 68)) <= 24           # a top-knot on the picture's head
    p = p.copy()
    p[knot] = (0.25, 0.2, 0.15)
    m = np.array(op["mask"], copy=True)
    m[knot] = 1
    op = dict(op, mask=m)
    plain = CR.compare(st, ost, p, op, 1.8)
    asked = CR.compare(st, ost, p, op, 1.8, skip_above_crown=True)
    m0 = plain["parts"]["head"]["missing_cm"]["value"]
    m1 = asked["parts"]["head"]["missing_cm"]["value"]
    assert m0 > 4.0 and m1 < 0.5 * m0, (m0, m1)          # what is left lies beside the knot, at the crown
    assert asked["above_crown_left_out"]["pixels"] > 0
