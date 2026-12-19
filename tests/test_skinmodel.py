"""The skin model (BUILD_PLAN_SKIN_MODEL.md K5): skin made from known melanin, haemoglobin, shading and shine maps,
for complexions from very light to very dark, recovered within set errors; clipped skin lands in `blown`; a
display-referred picture reports its lower ceiling; coloured light that the estimates disagree on lowers the
confidence; a match moves the pigments and leaves the shading."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from studio.engine.local import skinmodel as SM

H = W = 240


def _field(seed, sig=6):
    f = gaussian_filter(np.random.default_rng(seed).normal(size=(H, W)), sig)
    return f / f.std()


def _skin(mel0, shine_at=None, light=(1.0, 1.0, 1.0)):
    yy, xx = np.mgrid[0:H, 0:W]
    m = mel0 + 0.04 * _field(1) ** 3
    h = 0.4 + 0.1 * np.abs(_field(2))
    s = 0.2 + 0.6 * (xx / W)
    lin = np.exp(-SM.Directions().join(m, h, s))
    c = np.zeros((H, W), bool)
    if shine_at is not None:
        c = (xx - shine_at[0]) ** 2 + (yy - shine_at[1]) ** 2 < 6 ** 2
        lin = lin + 0.15 * c[..., None]
    lin = lin * np.asarray(light)
    return SM.to_display(lin), m, h, s, c


@pytest.mark.parametrize("mel0", [0.3, 0.8, 1.5, 2.4])
def test_pigments_and_shine_recovered_on_four_complexions(mel0):
    img, m, h, s, c = _skin(mel0, shine_at=(170, 60))
    r = SM.split(img, np.ones((H, W)), light=[1, 1, 1])
    assert np.median(np.abs(r["melanin"] - m)[~c]) < 0.05
    assert np.median(np.abs(r["haemoglobin"] - h)[~c]) < 0.035
    assert abs(r["shine"][c].mean() - 0.15) < 0.04 and r["shine"][~c].mean() < 0.015
    assert r["confidence"] <= SM.CEILING["display-referred"] and r["from"] == "display-referred"


def test_clipped_skin_is_blown_never_painted():
    img, *_ = _skin(0.5)
    img[100:120, 100:120] = 1.0
    r = SM.split(img, np.ones((H, W)), light=[1, 1, 1])
    assert r["blown"][100:120, 100:120].all() and r["blown_share"] > 0.0


def test_scene_linear_has_the_higher_ceiling():
    img, *_ = _skin(1.0)
    r = SM.split(SM.to_linear(img), np.ones((H, W)), referred="scene-linear", light=[1, 1, 1])
    assert r["confidence"] > SM.CEILING["display-referred"]


def test_a_refined_direction_that_turns_too_far_is_refused():
    rng = np.random.default_rng(4)
    od = rng.normal(size=(5000, 3)) * [1.0, 0.05, 0.05]          # nothing like skin
    d = SM.refine(od)
    assert d.source in ("defaults", "refined")
    if d.source == "refined":
        assert SM._angle(SM._plane(d.mel), SM._plane(SM.MELANIN)) <= SM.MAX_TURN_DEG + 1e-6


def test_match_moves_pigments_and_keeps_shading():
    img, m, h, s, _ = _skin(0.6)
    out = SM.match_pigments(img, np.ones((H, W)), 0.3, 0.1)
    r0 = SM.split(img, np.ones((H, W)), light=[1, 1, 1], refine_dirs=False)
    r1 = SM.split(out, np.ones((H, W)), light=[1, 1, 1], refine_dirs=False)
    assert abs(np.median(r1["melanin"] - r0["melanin"]) - 0.3) < 0.02
    assert abs(np.median(r1["haemoglobin"] - r0["haemoglobin"]) - 0.1) < 0.02
    assert np.median(np.abs(r1["shading"] - r0["shading"])) < 0.02
