"""check picture --portrait: is a portrait fit to be baked onto a head (BUILD_PLAN_MEND.md M14).

Read from the face mesh (468 points) and the picture, each reason with its own verdict:

* **turned**: the face turned left or right, by two measures: the nose's place between the eyes' outer corners, and
  the face outline's middle against the nose (degrees, estimated from the mesh); both over the limit for a redo.
* **tilted**: the line through the eyes against level (degrees, measured).
* **eyes**: each eye's opening against its width; an eye shut is a redo when both lids' readings agree (the opening
  at the middle and at a third of the way).
* **mouth**: the lips apart against the mouth's width; open (teeth or a dark mouth in the bake) is a look, wide open
  a redo when the inner lips and the outer lips agree.
* **light**: the two cheeks' lightness (CIELAB L of each cheek's middle) and a hard shadow edge across the face (the
  steepest step of the smoothed lightness on the line through the nose): both for a redo.
* **size**: the face's height in pixels and as a share of the picture: too few pixels to bake well.
* **hair**: hair (the parts model) over the brows or the eyes, as a share of them.

Best for: a front portrait the 3-D tool lays onto a head. Weak at: a face drawn in profile on purpose; spectacles
(their rims read as shadow); a face the finder cannot read (look, never pass).
"""
from __future__ import annotations

import math

import numpy as np

from . import common as C
from .common import ESTIMATED, LOOK, MEASURED, PASS, REDO, num

METHOD = {"best_for": "a front portrait to be baked onto a head",
          "weak_at": "a face in profile on purpose, spectacles (their rims read as shadow), a face the finder cannot "
                     "read (look, never pass)"}

LIMITS = {
    "turn_deg": [8.0, 18.0],          # look from, redo from (both measures)
    "tilt_deg": [5.0, 12.0],
    "eye_open": [0.16, 0.10],         # opening / width: look under, redo under (both readings)
    "mouth_open": [0.06, 0.18],       # lips apart / mouth width: look from, redo from (both readings)
    "cheek_dl": [10.0, 18.0],         # the two cheeks' lightness apart (CIELAB L)
    "shadow_step": [6.0, 10.0],       # the steepest step across the face (L per 1 % of the face's width)
    "face_px": [400.0, 220.0],        # the face's height in pixels: look under, redo under (with the share)
    "face_share": [0.30, 0.15],       # the face's height as a share of the picture's
    "hair_share": [0.15, 0.40],       # of the brows' and eyes' area covered by hair
}


def _poly_mask(shape, pts):
    from PIL import Image, ImageDraw
    im = Image.new("L", (shape[1], shape[0]), 0)
    ImageDraw.Draw(im).polygon([tuple(map(float, p)) for p in pts], fill=255)
    return np.asarray(im) > 0


def judge(img: np.ndarray, o: dict, limits: dict | None = None) -> dict:
    from ..figure.sheet import srgb_to_lab
    from ..local import faces as ff
    lim = dict(LIMITS, **(limits or {}))
    V = C.Verdict()
    res = {"method": METHOD}
    F = o.get("face")
    if F is None:
        V.add("readable", LOOK, "no face was found: the portrait cannot be judged")
        res.update(V.result())
        res["readable"] = False
        return res
    F = np.asarray(F, float)[:, :2]
    h, w = img.shape[:2]
    rd = {}
    # ---- turned: nose between the eyes' outer corners; the oval's middle against the nose
    r_out, l_out, nose = F[33], F[263], F[1]
    eye_w = float(np.linalg.norm(l_out - r_out))
    axis = (l_out - r_out) / max(eye_w, 1e-6)
    t = float((nose - r_out) @ axis) / max(eye_w, 1e-6)              # 0.5 when facing straight on
    yaw1 = math.degrees(math.asin(max(-1.0, min(1.0, 2.0 * (t - 0.5)))))
    oval = F[ff.FACE_OVAL]
    xs = oval @ axis
    mid = 0.5 * (xs.min() + xs.max())
    half = max(0.5 * (xs.max() - xs.min()), 1e-6)
    yaw2 = math.degrees(math.asin(max(-1.0, min(1.0, float(nose @ axis - mid) / half))))
    rd["turned_deg"] = {"by_nose_between_eyes": num(yaw1, ESTIMATED, "deg", 1),
                        "by_outline": num(yaw2, ESTIMATED, "deg", 1)}
    lo, hi = lim["turn_deg"]
    a1, a2 = abs(yaw1), abs(yaw2)
    v = REDO if (a1 >= hi and a2 >= hi) else LOOK if (a1 >= lo or a2 >= lo) else PASS
    if v != PASS:
        V.add("turned", v, f"the face is turned {max(a1, a2):.0f} degrees ({'both readings' if v == REDO else 'one reading'})")
    else:
        V.add("turned", PASS)
    # ---- tilted
    tilt = math.degrees(math.atan2(float(l_out[1] - r_out[1]), float(l_out[0] - r_out[0])))
    if abs(tilt) > 90:
        tilt = tilt - math.copysign(180, tilt)
    rd["tilted_deg"] = num(tilt, MEASURED, "deg", 1)
    lo, hi = lim["tilt_deg"]
    v = REDO if abs(tilt) >= hi else LOOK if abs(tilt) >= lo else PASS
    V.add("tilted", v, f"the face is tilted {abs(tilt):.0f} degrees" if v != PASS else "")
    # ---- eyes
    eyes = {}
    for side, (up, dn, up2, dn2, a, b) in (("right", (159, 145, 160, 144, 33, 133)),
                                         ("left", (386, 374, 385, 380, 263, 362))):
        width = float(np.linalg.norm(F[a] - F[b])) or 1e-6
        o1 = float(np.linalg.norm(F[up] - F[dn])) / width
        o2 = float(np.linalg.norm(F[up2] - F[dn2])) / width
        eyes[side] = {"open_middle": num(o1, ESTIMATED, "", 3), "open_third": num(o2, ESTIMATED, "", 3)}
        look_at, redo_at = lim["eye_open"]
        v = REDO if (o1 < redo_at and o2 < redo_at) else LOOK if (o1 < look_at or o2 < look_at) else PASS
        if v != PASS:
            V.add("eyes", v, f"the {side} eye is {'shut' if v == REDO else 'nearly shut'} (opening {o1:.2f} of its width)")
    if "eyes" not in V.items:
        V.add("eyes", PASS)
    rd["eyes"] = eyes
    # ---- mouth
    mw = float(np.linalg.norm(F[61] - F[291])) or 1e-6
    inner = float(np.linalg.norm(F[13] - F[14])) / mw
    outer = (float(np.linalg.norm(F[0] - F[17])) / mw) - 0.45                # closed lips are about 0.45 thick
    rd["mouth"] = {"inner_lips_apart": num(inner, ESTIMATED, "", 3), "outer_beyond_closed": num(outer, ESTIMATED, "", 3)}
    lo, hi = lim["mouth_open"]
    v = REDO if (inner >= hi and outer >= hi) else LOOK if inner >= lo else PASS
    V.add("mouth", v, f"the mouth is open ({inner:.2f} of its width)" if v != PASS else "")
    # ---- light
    lab = srgb_to_lab(np.clip(img[..., :3] * 255.0 + 0.5, 0, 255).astype(np.uint8)) if img.dtype != np.uint8 \
        else srgb_to_lab(img[..., :3])
    L = lab[..., 0]

    def patch(i, r):
        c = F[i]
        y0, y1 = int(max(c[1] - r, 0)), int(min(c[1] + r + 1, h))
        x0, x1 = int(max(c[0] - r, 0)), int(min(c[0] + r + 1, w))
        return float(np.median(L[y0:y1, x0:x1])) if y1 > y0 and x1 > x0 else float("nan")
    r_ = max(2, int(0.06 * eye_w))
    cr, cl = patch(205, r_), patch(425, r_)
    dl = abs(cr - cl)
    from scipy.ndimage import gaussian_filter, map_coordinates
    Ls = gaussian_filter(L, max(1.0, 0.01 * eye_w * 2))
    face_w = max(float(np.ptp(xs)), 1e-6)
    line = np.linspace(oval[np.argmin(xs)], oval[np.argmax(xs)], 200)
    line = line[(line[:, 0] > 0) & (line[:, 0] < w - 1) & (line[:, 1] > 0) & (line[:, 1] < h - 1)]
    prof = map_coordinates(Ls, [line[:, 1], line[:, 0]], order=1) if len(line) > 10 else np.zeros(2)
    # the steepest step, in L per 1 % of the face's width (the line holds len(prof) samples across the face)
    step_ = float(np.abs(np.diff(prof)).max() * len(prof) / 100.0) if len(prof) > 2 else 0.0
    rd["light"] = {"cheeks_lightness_apart": num(dl, MEASURED, "L", 1), "steepest_step": num(step_, MEASURED, "L/1%", 1)}
    (a_lo, a_hi), (s_lo, s_hi) = lim["cheek_dl"], lim["shadow_step"]
    v = REDO if (dl >= a_hi and step_ >= s_hi) else LOOK if (dl >= a_lo or step_ >= s_hi) else PASS
    V.add("light", v, f"the light is uneven: the cheeks {dl:.0f} apart in lightness"
          + (f", a hard shadow across the face ({step_:.1f})" if step_ >= s_lo else "") if v != PASS else "")
    # ---- size
    fh = float(np.linalg.norm(F[10] - F[152]))
    share = fh / h
    rd["size"] = {"face_px": num(fh, MEASURED, "px", 0), "face_share": num(share, MEASURED, "", 3)}
    (p_lo, p_hi), (q_lo, q_hi) = lim["face_px"], lim["face_share"]
    v = REDO if (fh < p_hi and share < q_hi) else LOOK if (fh < p_lo or share < q_lo) else PASS
    V.add("size", v, f"the face is small: {fh:.0f} pixels tall, {share:.0%} of the picture" if v != PASS else "")
    # ---- hair over the brows or eyes
    cl_ = o.get("classes")
    if cl_ is not None:
        hair = np.argmax(cl_, axis=-1) == 1
        m = np.zeros((h, w), bool)
        for poly in (ff.RIGHT_EYE, ff.LEFT_EYE, ff.RIGHT_BROW, ff.LEFT_BROW):
            m |= _poly_mask((h, w), F[poly])
        sh = float(hair[m].mean()) if m.any() else 0.0
        rd["hair_over_brows_eyes"] = num(sh, MEASURED, "", 3)
        lo, hi = lim["hair_share"]
        v = LOOK if sh >= lo else PASS                          # one reading: never a redo alone
        V.add("hair", v, f"hair covers {sh:.0%} of the brows and eyes" if v != PASS else "")
    else:
        rd["hair_over_brows_eyes"] = None
        V.add("hair", PASS)
    res["portrait"] = rd
    res["readable"] = True
    res.update(V.result())
    return res
