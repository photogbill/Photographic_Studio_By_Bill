"""A made-up person for the check tests (BUILD_PLAN_CHECK.md): a figure drawn from capsules on a plain backdrop,
with the 33 body points and a face mesh placed where the drawing puts them, so the checks can be run without the
finders (which need a real-looking person) and with known truth: how many arms, at what angle, legs apart or not,
which parts are cloth."""
from __future__ import annotations

import math

import numpy as np

from studio.engine.local import faces as ff
from studio.engine.local import people as pp

W, H = 600, 980


def _capsule(xs, ys, a, b, r):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    t = np.clip(((xs - a[0]) * d[0] + (ys - a[1]) * d[1]) / max(float(d @ d), 1e-9), 0, 1)
    return np.hypot(xs - (a[0] + t * d[0]), ys - (a[1] + t * d[1])) <= r


def person(arm_deg: float = 30.0, extra_arms: bool = False, legs_apart: float = 40.0, scale: float = 1.0,
           shift=(0.0, 0.0), sleeves: bool = False, skin=(0.78, 0.6, 0.5), cloth=(0.1, 0.1, 0.12),
           bare_forearm: str | None = None, face_skin=None):
    """(img, o): o is what common.find_person returns (points, mask, classes, face). ``arm_deg``: each upper arm's
    angle from the body's down line. ``extra_arms``: a second pair of arms hanging at 8 degrees. ``legs_apart``:
    the gap between the ankles, pixels. ``sleeves``: the arms are cloth (classes and colour); ``bare_forearm``:
    'left' or 'right' shows skin there anyway (an open sleeve)."""
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
    cx, cy = W / 2 + shift[0], 80 + shift[1]
    k = scale
    P = np.zeros((33, 3))
    P[:, 2] = 0.99

    def at(dx, dy):
        return np.array([cx + dx * k, cy + dy * k])
    head_c = at(0, 55)
    sh_l, sh_r = at(70, 160), at(-70, 160)            # their left is on the picture's right
    hip_l, hip_r = at(40, 400), at(-40, 400)
    ua, fa = 130 * k, 120 * k
    arms = {}
    for name, sh, sgn in (("left", sh_l, 1), ("right", sh_r, -1)):
        a = math.radians(arm_deg)
        el = sh + np.array([sgn * math.sin(a), math.cos(a)]) * ua
        wr = el + np.array([sgn * math.sin(a), math.cos(a)]) * fa
        arms[name] = (sh, el, wr)
    kn_l, kn_r = at(20 + legs_apart / 4, 590), at(-20 - legs_apart / 4, 590)
    an_l, an_r = at(10 + legs_apart / 2, 780), at(-10 - legs_apart / 2, 780)
    P[pp.NOSE, :2] = at(0, 62)
    P[pp.L_EYE, :2], P[pp.R_EYE, :2] = at(14, 48), at(-14, 48)
    P[pp.L_EAR, :2], P[pp.R_EAR, :2] = at(30, 55), at(-30, 55)
    P[pp.MOUTH_L, :2], P[pp.MOUTH_R, :2] = at(10, 82), at(-10, 82)
    P[pp.L_SH, :2], P[pp.R_SH, :2] = sh_l, sh_r
    P[pp.L_EL, :2], P[pp.L_WR, :2] = arms["left"][1], arms["left"][2]
    P[pp.R_EL, :2], P[pp.R_WR, :2] = arms["right"][1], arms["right"][2]
    for wr_i, idx_i, pk_i, (sh, el, wr) in ((pp.L_WR, pp.L_IDX, 17, arms["left"]), (pp.R_WR, pp.R_IDX, 18,
                                                                                    arms["right"])):
        d = (wr - el) / np.hypot(*(wr - el))
        P[idx_i, :2] = wr + d * 30 * k
        P[pk_i, :2] = wr + d * 25 * k
        P[idx_i + 2, :2] = wr + d * 20 * k             # thumbs
    P[pp.L_HIP, :2], P[pp.R_HIP, :2] = hip_l, hip_r
    P[pp.L_KN, :2], P[pp.R_KN, :2] = kn_l, kn_r
    P[pp.L_AN, :2], P[pp.R_AN, :2] = an_l, an_r
    P[29, :2], P[30, :2] = an_l + [0, 12 * k], an_r + [0, 12 * k]
    P[pp.L_FT, :2], P[pp.R_FT, :2] = an_l + [8 * k, 18 * k], an_r + [-8 * k, 18 * k]
    body = np.zeros((H, W), bool)
    body |= np.hypot((xs - head_c[0]) / (38 * k), (ys - head_c[1]) / (52 * k)) <= 1
    body |= _capsule(xs, ys, at(0, 100), at(0, 165), 20 * k)
    tor = np.zeros((H, W), bool)
    for t in np.linspace(0, 1, 30):
        c = sh_l * (1 - t) + hip_l * t, sh_r * (1 - t) + hip_r * t
        tor |= _capsule(xs, ys, c[0] - [12 * k, 0], c[1] + [12 * k, 0], 14 * k)
    body |= tor
    armm = {}
    for name, (sh, el, wr) in arms.items():
        armm[name] = _capsule(xs, ys, sh, el, 17 * k) | _capsule(xs, ys, el, wr, 14 * k) | \
            _capsule(xs, ys, wr, wr + (wr - el) / np.hypot(*(wr - el)) * 30 * k, 12 * k)
        body |= armm[name]
    if extra_arms:
        for sh, sgn in ((sh_l, 1), (sh_r, -1)):
            a = math.radians(6)
            el = sh + np.array([sgn * (math.sin(a) * ua + 16 * k), math.cos(a) * ua])
            wr = el + np.array([sgn * math.sin(a), math.cos(a)]) * fa
            body |= _capsule(xs, ys, sh + [sgn * 16 * k, 0], el, 15 * k) | _capsule(xs, ys, el, wr, 13 * k)
    legs = _capsule(xs, ys, hip_l, kn_l, 30 * k) | _capsule(xs, ys, kn_l, an_l, 22 * k) | \
        _capsule(xs, ys, hip_r, kn_r, 30 * k) | _capsule(xs, ys, kn_r, an_r, 22 * k) | \
        _capsule(xs, ys, an_l, an_l + [10 * k, 25 * k], 14 * k) | _capsule(xs, ys, an_r, an_r + [-10 * k, 25 * k],
                                                                           14 * k)
    body |= legs
    img = np.full((H, W, 3), 0.8, np.float32)
    img[body] = skin
    cls = np.zeros((H, W, 6), np.float32)
    cls[..., 0] = 1.0
    cls[body] = [0, 0, 1, 0, 0, 0]
    if sleeves:
        for name, m in armm.items():
            hand = _capsule(xs, ys, arms[name][2], arms[name][2] + (arms[name][2] - arms[name][1]) /
                            np.hypot(*(arms[name][2] - arms[name][1])) * 30 * k, 12 * k)
            cloth_m = m & ~hand
            if bare_forearm == name:
                cloth_m &= ~_capsule(xs, ys, arms[name][1], arms[name][2], 14 * k)
            img[cloth_m] = cloth
            cls[cloth_m] = [0, 0, 0, 0, 1, 0]
        img[tor] = cloth
        cls[tor] = [0, 0, 0, 0, 1, 0]
    # a face mesh: every point on the face's oval, the points the checks read placed where a face has them
    F = np.tile(head_c, (468, 1)).astype(float)
    ang = np.linspace(0, 2 * np.pi, 468, endpoint=False)
    F[:, 0] += 26 * k * np.cos(ang)
    F[:, 1] += 30 * k * np.sin(ang) + 8 * k
    for i in ff.RIGHT_EYE:
        F[i] = at(-14, 48)
    for i in ff.LEFT_EYE:
        F[i] = at(14, 48)
    F[152] = at(0, 104)
    F[234], F[454] = at(-34, 60), at(34, 60)
    F[172], F[397] = at(-26, 88), at(26, 88)
    if face_skin is not None:
        img[np.hypot((xs - head_c[0]) / (30 * k), (ys - head_c[1] - 10 * k) / (40 * k)) <= 1] = face_skin
    o = {"people": [{"pts": P, "conf": 1.0}], "pts": P, "conf": 1.0, "mask": body.astype(np.float32),
         "classes": cls, "face": F, "crop": None, "faces": 1}
    from studio.engine.check import common as C
    return img, C._judge_readable(o)
