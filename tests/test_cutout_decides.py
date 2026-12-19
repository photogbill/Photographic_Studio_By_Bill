"""Cut-out that decides (BUILD_PLAN_PORTRAIT.md section P, local/cutout.py): synthetic tests with known truth (P.11),
and the P.0 portrait as the regression case when it is on this PC (tests/data, not in the repository: it is a
picture). Everything is written under the test's own folder (outputs/pytest_tmp)."""
from __future__ import annotations

import json
import os

import numpy as np
import pytest
from PIL import Image

from studio.engine.local import cutout as cx

HERE = os.path.dirname(__file__)
P0 = os.path.join(HERE, "data", "cutout_p0_madam_448.png")
P0_REF = os.path.join(HERE, "data", "cutout_p0_madam_samlarge_448.png")


def _stick_figure(w=200, h=300):
    """33 BlazePose points (fractions) of a person standing in the middle of a w x h frame, all in view."""
    P = np.zeros((33, 3))
    P[:, 2] = 1.0
    cx_, top = 0.5, 0.12

    def put(i, x, y):
        P[i, 0], P[i, 1] = x, y
    put(0, cx_, top + 0.05)                                   # nose
    for i, dx in ((2, -0.02), (5, 0.02), (1, -0.015), (3, -0.025), (4, 0.015), (6, 0.025)):
        put(i, cx_ + dx, top + 0.035)                         # eyes
    put(7, cx_ - 0.05, top + 0.045)
    put(8, cx_ + 0.05, top + 0.045)                           # ears
    put(9, cx_ - 0.02, top + 0.075)
    put(10, cx_ + 0.02, top + 0.075)                          # mouth
    put(11, cx_ - 0.15, 0.27)
    put(12, cx_ + 0.15, 0.27)                                 # shoulders
    put(13, cx_ - 0.2, 0.42)
    put(14, cx_ + 0.2, 0.42)
    put(15, cx_ - 0.22, 0.55)
    put(16, cx_ + 0.22, 0.55)
    for i, j in ((17, 15), (19, 15), (21, 15), (18, 16), (20, 16), (22, 16)):
        put(i, P[j, 0], P[j, 1] + 0.02)
    put(23, cx_ - 0.08, 0.55)
    put(24, cx_ + 0.08, 0.55)                                 # hips
    put(25, cx_ - 0.09, 0.72)
    put(26, cx_ + 0.09, 0.72)
    put(27, cx_ - 0.09, 0.88)
    put(28, cx_ + 0.09, 0.88)
    for i, j in ((29, 27), (31, 27), (30, 28), (32, 28)):
        put(i, P[j, 0], P[j, 1] + 0.03)
    return P


def _grid(w, h):
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64) + 0.5
    return xs, ys


def test_envelope_holds_the_figure_and_clears_a_far_corner():
    w, h = 200, 300
    P = _stick_figure(w, h)
    xs, ys = _grid(w, h)
    e = cx.body_envelope(P, None, xs, ys, float(w), float(h), (1.0, 1.0))
    for i in (0, 11, 12, 13, 14, 23, 24, 25, 26, 27, 28):    # every body point is inside the body itself
        x, y = int(P[i, 0] * w), int(P[i, 1] * h)
        assert e["core"][y, x], i
    assert e["env"].sum() > e["core"].sum()                   # the margin and the hair zone grow it
    assert not e["env"][3, 3] and not e["env"][h - 4, w - 4]  # the far corners are background
    assert e["face"][int(P[0, 1] * h), int(P[0, 0] * w)]


def test_agreement_is_a_geometric_mean_and_outside_the_body_is_background():
    a = np.full((10, 10), 0.9, np.float32)
    b = np.full((10, 10), 0.1, np.float32)
    g = cx.agree({"a": a, "b": b})
    assert np.allclose(g, 0.3, atol=1e-4)                     # sqrt(0.9 * 0.1): one unsure model cannot lift it
    assert np.max(np.maximum(a, b)) == pytest.approx(0.9)     # (what max() gave before)
    w = {"b": np.zeros((10, 10), np.float32)}                 # a source with no say here is left out
    assert np.allclose(cx.agree({"a": a, "b": b}, w), 0.9, atol=1e-4)
    env = np.zeros((10, 10), bool)
    env[2:8, 2:8] = True
    prob = np.full((10, 10), 0.95, np.float32)                # the finders believe everything is the person
    fg, bg = cx.trimap(prob, env, np.zeros_like(env), {"a": prob})
    assert bg[0, 0] and not fg[0, 0]                          # outside the body: background, whatever they say
    assert fg[5, 5] and not bg[5, 5]
    assert not (fg & bg).any()


def test_trimap_band_only_where_the_sources_disagree():
    env = np.ones((20, 20), bool)
    p = np.zeros((20, 20), np.float32)
    p[:, 12:] = 0.95
    p[:, 8:12] = 0.5                                          # the uncertain ribbon
    fg, bg = cx.trimap(p, env, np.zeros_like(env), {"p": p})
    band = ~(fg | bg)
    assert band[:, 8:12].all() and not band[:, :8].any() and not band[:, 12:].any()


def _two_colour_matte(h=48, w=64, soft=10):
    """Foreground (0.85, 0.75, 0.2) over background (0.1, 0.2, 0.6), with a known soft edge ``soft`` px wide,
    plus a little texture on both sides so the local colour model has something to fit."""
    rng = np.random.default_rng(3)
    x = np.arange(w)[None, :].repeat(h, 0).astype(np.float32)
    alpha = np.clip((x - (w / 2 - soft / 2)) / soft, 0.0, 1.0)
    F = np.array([0.85, 0.75, 0.2], np.float32) + rng.normal(0, 0.01, (h, w, 3)).astype(np.float32)
    B = np.array([0.1, 0.2, 0.6], np.float32) + rng.normal(0, 0.01, (h, w, 3)).astype(np.float32)
    img = alpha[..., None] * F + (1 - alpha[..., None]) * B
    return np.clip(img, 0, 1), alpha


def test_closed_form_matting_recovers_a_known_soft_edge():
    img, truth = _two_colour_matte()
    fg = truth > 0.999
    bg = truth < 0.001
    fg[:, : img.shape[1] // 2 + 8] = False                    # a band wider than the true soft edge
    bg[:, img.shape[1] // 2 - 8:] = False
    a = cx.matting_laplacian_solve(img, fg, bg, iters=2000, tol=1e-8)
    band = ~(fg | bg)
    assert float(np.mean((a[band] - truth[band]) ** 2)) < 0.02
    assert (a[fg] == 1).all() and (a[bg] == 0).all()


def test_graph_cut_relabels_a_band_by_the_photos_colours():
    """A yellow disc on blue; the band covers the disc's edge widely. The cut puts the edge where the colour
    changes (P.6)."""
    h, w = 60, 80
    ys, xs = np.mgrid[0:h, 0:w]
    disc = (xs - 40) ** 2 + (ys - 30) ** 2 < 18 ** 2
    rng = np.random.default_rng(0)
    img = np.where(disc[..., None], [0.85, 0.75, 0.2], [0.1, 0.2, 0.6]).astype(np.float32)
    img += rng.normal(0, 0.02, img.shape).astype(np.float32)
    r = np.hypot(xs - 40, ys - 30)
    fg, bg = r < 8, r > 28
    band = ~(fg | bg)
    lab = cx.graph_cut_band(img, fg, bg, band)
    assert float(np.mean((lab[band] > 0.5) == disc[band])) > 0.97


def test_decontamination_leaves_no_background_colour_in_the_edge():
    h, w = 40, 60
    x = np.arange(w)[None, :].repeat(h, 0).astype(np.float32)
    alpha = np.clip((x - 25) / 10.0, 0.0, 1.0)
    F = np.array([0.02, 0.02, 0.02], np.float32)              # black hair
    B = np.array([0.6, 0.05, 0.05], np.float32)               # a red curtain
    img = alpha[..., None] * F + (1 - alpha[..., None]) * B
    out = cx.foreground(img, alpha)
    band = (alpha > 0.05) & (alpha < 0.95)
    red_before = float((img[band][:, 0] - img[band][:, 1]).mean())
    red_after = float((out[band][:, 0] - out[band][:, 1]).mean())
    assert red_before > 0.1 and red_after < 0.03


def test_the_check_warns_about_an_over_kept_cut_out_and_not_a_good_one():
    env = np.zeros((100, 100), bool)
    env[10:90, 30:70] = True
    src = {"selfie": np.where(env, 0.9, 0.7).astype(np.float32)}   # the finders also see the background as person
    good = cx.check(np.where(env, 1.0, 0.0).astype(np.float32), 0.25, env, {"s": np.where(env, 0.9, 0.0)})
    assert good["warnings"] == []
    over = cx.check(np.ones((100, 100), np.float32), 0.25, env, src)
    assert len(over["warnings"]) >= 2 and over["envelope_coverage"] > 3


def test_an_adjustment_person_mask_is_untouched():
    """A saved Person adjustment mask (no "decide" key) gives the refined probability exactly as before."""
    from studio.engine.local import masks as mk
    from studio.engine.local import people as pp
    h, w = 40, 60
    prob = np.zeros((h, w), np.float32)
    prob[10:30, 20:40] = 0.8
    sh = {"type": "person", "part": "person", "w": w, "h": h,
          "data": mk.encode_bitmap(np.clip(prob * 255 + 0.5, 0, 255).astype(np.uint8)), "people": [], "faces": []}
    xs, ys = _grid(w, h)
    rgb = np.full((h, w, 3), 0.2, np.float32)
    rgb[10:30, 20:40] = 0.6
    c = mk.Ctx(rgb, xs, ys, w, h, 1.0, lambda y: y)
    before = pp.part_alpha(sh, c)
    from scipy.ndimage import map_coordinates
    bm = mk.decode_bitmap(sh["data"], w, h).astype(np.float32) / 255.0
    P0 = map_coordinates(bm, [ys / h * h - 0.5, xs / w * w - 0.5], order=1, mode="nearest").astype(np.float32)
    assert np.array_equal(before, mk.refine(P0, c, max(6.0, 0.003 * c.long)))


# ------------------------------------------------------------------------------------------ the P.0 portrait
needs_p0 = pytest.mark.skipif(not os.path.isfile(P0), reason="the P.0 portrait is not on this PC (tests/data)")


def _people_models():
    from studio.engine.local import people as pp
    return pp.available()


@needs_p0
def test_p0_portrait_person_cutout_decides(tmp_path, capsys):
    """The regression case: a dark busy background (red curtain, a gilt frame holding a painted figure). Before
    section P, --person kept 0.86 of the picture and never cleared a pixel; she is about 0.6."""
    if not _people_models():
        pytest.skip("the people models are not on this PC")
    from studio import cli
    capsys.readouterr()
    code = cli.main(["cutout", P0, "--person", "--model", "classic", "--edge", "guided", "--make", "both",
                     "--out", str(tmp_path / "c"), "--json"])
    res = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert code == 0 and res["ok"], res
    o = {x["kind"]: x for x in res["outputs"]}
    for k in ("method", "band_share", "envelope_coverage", "warnings"):
        assert k in o["mask"], k
    assert o["mask"]["method"] == "classic"
    a = np.asarray(Image.open(o["mask"]["output"])).astype(np.float32) / 65535.0
    # at this half size the old --person kept 0.95 of the picture and 0.82 of the background (measured 2026-12-11);
    # the classic path (no SAM) now keeps 0.72 and 0.08; with SAM it is better still (docs/RESULTS.md, P)
    assert 0.5 < float(a.mean()) < 0.76
    if os.path.isfile(P0_REF):
        ref = np.asarray(Image.open(P0_REF)).astype(np.float32) / 65535.0
        if ref.shape == a.shape:
            assert float(a[ref < 0.05].mean()) < 0.12         # background kept
    # --probability gives the old soft map, for anyone who relied on it
    code = cli.main(["cutout", P0, "--person", "--probability", "--make", "mask", "--out", str(tmp_path / "p"),
                     "--json"])
    res2 = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    b = np.asarray(Image.open(res2["outputs"][0]["output"])).astype(np.float32) / 65535.0
    assert "method" not in res2["outputs"][0] and float(b.mean()) > 0.8
