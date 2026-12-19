"""check render: a still of a finished figure against the picture it was made from, same view
(BUILD_PLAN_CHECK.md 1.3).

Both are found (the still is usually a whole figure small in a wide frame: it is found again on a crop), the still is
lined up on the picture by the body points (a similarity fit: scale, turn and shift, on the points both see), and
the two are compared part by part (head, torso, upper arms, forearms, hands, thighs, shins, feet):
* the outlines: where the picture has the person and the still does not (missing), and the other way (extra), each
  mismatch given to its nearest part, with its area and its thickness in cm;
* skin against cloth, by two measures: the parts model (skin / clothes) and the colour (near the face's own skin
  in OKLab, or not). Skin in the still where the picture has cloth, by both: "cloth missing on the left upper arm".
* the feet: the lowest point of each foot in both, the difference in cm.
Sizes in cm come from the figure's height (``height_m``; 1.75 when not given, and the JSON says so).

Best for: the 3-D tool's front stills against the dressed start picture: one figure, standing, the same pose.
Weak at: a still from another angle than the picture (the fit cannot turn in depth); sheer cloth (it reads as skin
to both measures); a pose that differs (the figure's own arms then show as mismatches: check pose first).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates

from ..local import people as pp
from . import common as C
from .common import ESTIMATED, LOOK, MEASURED, PASS, REDO, num

METHOD = {"best_for": "a front still of a finished figure against the dressed picture it was made from",
          "weak_at": "stills from another angle than the picture, sheer cloth (reads as skin), a different pose "
                     "(check pose first)"}

LIMITS = {
    "cloth_missing_share": [0.10, 0.25],   # share of a covered part showing skin in the still: pass under, look under
    "cloth_missing_cm": 3.0,               # and at least this wide (cm) to count at all
    "cloth_hole_cm": 4.0,                  # a hole this wide where both readings agree is a look on any share (a coat's
                                           # trouser leg with a 6 cm hole read 5 % of the thigh and passed)
    "outline_cm": [4.0, 8.0],              # thickness of an outline mismatch on a part (cm)
    "outline_share": [0.15, 0.30],         # its share of the part's area
    "feet_cm": [3.0, 6.0],                 # the feet's lowest point apart (cm)
    "skin_colour_distance": 0.09,          # OKLab distance from the face's skin that still counts as skin
    # --surface (BUILD_PLAN_MEND.md M13)
    "surface_de": [12.0, 20.0],            # a part's colour in the still against the picture's (CIE76 of the medians)
    "surface_overlap": 0.5,                # and its colours' spread barely overlapping the picture's (both for a redo)
    "key_share": [0.03, 0.10],             # share of a part's cloth in the key's colour (two readings for a redo)
    "detail_kept": 0.15,                   # the still's fine detail as a share of the picture's, under this: look
}
KEYS = {"green": 0.0, "blue": 0.0, "magenta": 0.0}        # filled below: each key's hue angle in OKLab (degrees)

FIT_POINTS = (pp.NOSE, pp.L_SH, pp.R_SH, pp.L_EL, pp.R_EL, pp.L_WR, pp.R_WR, pp.L_HIP, pp.R_HIP, pp.L_KN, pp.R_KN,
              pp.L_AN, pp.R_AN)
PARTS = {   # name: (start point, end point, radius as a share of the shoulder width)
    "head": (pp.NOSE, None, 0.0), "torso": (None, None, 0.0),
    "left upper arm": (pp.L_SH, pp.L_EL, 0.16), "right upper arm": (pp.R_SH, pp.R_EL, 0.16),
    "left forearm": (pp.L_EL, pp.L_WR, 0.13), "right forearm": (pp.R_EL, pp.R_WR, 0.13),
    "left hand": (pp.L_WR, pp.L_IDX, 0.12), "right hand": (pp.R_WR, pp.R_IDX, 0.12),
    "left thigh": (pp.L_HIP, pp.L_KN, 0.2), "right thigh": (pp.R_HIP, pp.R_KN, 0.2),
    "left shin": (pp.L_KN, pp.L_AN, 0.15), "right shin": (pp.R_KN, pp.R_AN, 0.15),
    "left foot": (pp.L_AN, pp.L_FT, 0.12), "right foot": (pp.R_AN, pp.R_FT, 0.12),
}


def _key_hues():
    for name, rgb in (("green", (0, 177, 64)), ("blue", (0, 71, 187)), ("magenta", (255, 0, 255))):
        lab = C.srgb_to_oklab(np.array([rgb], np.float64) / 255.0)[0]
        KEYS[name] = float(np.degrees(np.arctan2(lab[2], lab[1])))


_key_hues()


def surface(still_w, pic, both, lab, names, skin_pic, key: str | None, lim: dict, V) -> dict:
    """M13: part by part, where both have the person: the still's colour against the picture's (CIELAB medians, and
    how much their colour spreads overlap), the share of the cloth in a key's colour (by its OKLab hue and by plain RGB
    dominance: two readings), and the fine detail kept (the still's against the picture's). Measured."""
    from scipy.ndimage import gaussian_filter
    from ..figure.sheet import srgb_to_lab
    out = {}
    s8 = np.clip(still_w * 255.0 + 0.5, 0, 255).astype(np.uint8)          # pictures here are 0..1
    L_s = srgb_to_lab(s8)
    L_p = srgb_to_lab(np.clip(pic[..., :3] * 255.0 + 0.5, 0, 255).astype(np.uint8))
    fine_s = np.abs(L_s[..., 0] - gaussian_filter(L_s[..., 0], 2.0))
    fine_p = np.abs(L_p[..., 0] - gaussian_filter(L_p[..., 0], 2.0))
    ok_s = C.srgb_to_oklab(np.clip(still_w, 0, 1).reshape(-1, 3)).reshape(still_w.shape)
    hue = np.degrees(np.arctan2(ok_s[..., 2], ok_s[..., 1]))
    chroma = np.hypot(ok_s[..., 1], ok_s[..., 2])
    rgb = s8.astype(np.float32)
    for i, n in enumerate(names):
        if n in ("head", "left hand", "right hand"):          # the surface reading is the cloth's
            continue
        P = (lab == i) & both
        if skin_pic is not None:
            P &= ~skin_pic
        if P.sum() < 60:
            continue
        a, b = L_s[P], L_p[P]
        de = float(np.linalg.norm(np.median(a, 0) - np.median(b, 0)))
        # overlap of the two colour spreads (a*, b*), Bhattacharyya on 16 x 16 bins
        rng_ = [[-60, 60], [-60, 60]]
        ha, _, _ = np.histogram2d(a[:, 1], a[:, 2], 16, rng_)
        hb, _, _ = np.histogram2d(b[:, 1], b[:, 2], 16, rng_)
        ov = float(np.sqrt((ha / max(ha.sum(), 1)) * (hb / max(hb.sum(), 1))).sum())
        own = float(np.median(fine_p[P]))
        kept = float(np.median(fine_s[P]) / own) if own > 0.3 else None     # a flat picture has no detail to keep
        rec = {"colour_de": num(de, MEASURED, "dE", 1), "colour_overlap": num(ov, MEASURED),
               "detail_kept": num(kept, MEASURED) if kept is not None else None}
        lo, hi = lim["surface_de"]
        v = PASS
        if de >= hi and ov < lim["surface_overlap"]:
            v = REDO
            V.add("surface", REDO, f"{n}: the still's colour is {de:.0f} from the picture's, its colours barely "
                  f"overlap ({ov:.2f}): both agree")
        elif de >= lo:
            v = LOOK
            V.add("surface", LOOK, f"{n}: the still's colour is {de:.0f} from the picture's (ask for an unlit still "
                  f"if the light is strong)")
        if kept is not None and kept < lim["detail_kept"]:
            v = C.worst(v, LOOK)
            V.add("surface", LOOK, f"{n}: the still keeps {kept:.0%} of the picture's fine detail (smeared?)")
        if key:
            cloth = P
            if cloth.sum() >= 60:
                kh = KEYS[key]
                dh = np.abs(((hue[cloth] - kh) + 180) % 360 - 180)
                by_hue = float(np.mean((dh < 25) & (chroma[cloth] > 0.04)))
                c = rgb[cloth]
                k = {"green": 1, "blue": 2, "magenta": None}[key]
                if k is None:
                    dom = (c[:, 0] > c[:, 1] + 20) & (c[:, 2] > c[:, 1] + 20)
                else:
                    others = [j for j in range(3) if j != k]
                    dom = (c[:, k] > c[:, others[0]] + 12) & (c[:, k] > c[:, others[1]] + 12)
                by_rgb = float(np.mean(dom))
                rec["key_share"] = {"hue": num(by_hue, MEASURED), "rgb": num(by_rgb, MEASURED), "key": key}
                lo, hi = lim["key_share"]
                if by_hue >= hi and by_rgb >= hi:
                    v = REDO
                    V.add("surface", REDO, f"{n}: {max(by_hue, by_rgb):.0%} of its cloth is the key's {key} (hue and "
                          "plain colour agree)")
                elif by_hue >= lo or by_rgb >= lo:
                    v = C.worst(v, LOOK)
                    V.add("surface", LOOK, f"{n}: {max(by_hue, by_rgb):.0%} of its cloth leans to the key's {key}")
        rec["verdict"] = v
        out[n] = rec
    return out


def similarity(src: np.ndarray, dst: np.ndarray):
    """Scale s, rotation R, shift t with s R src + t ~ dst (Umeyama 1991), least squares."""
    ms, md = src.mean(axis=0), dst.mean(axis=0)
    A, B = src - ms, dst - md
    U, S, Vt = np.linalg.svd(B.T @ A / len(src))
    D = np.eye(2)
    if np.linalg.det(U @ Vt) < 0:
        D[1, 1] = -1
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / ((A ** 2).sum() / len(src)))
    t = md - s * R @ ms
    return s, R, t


def _seg_dist(xs, ys, a, b):
    d = b - a
    n = float(d @ d)
    t = np.clip(((xs - a[0]) * d[0] + (ys - a[1]) * d[1]) / max(n, 1e-9), 0.0, 1.0)
    return np.hypot(xs - (a[0] + t * d[0]), ys - (a[1] + t * d[1]))


def part_map(P: np.ndarray, shape, shw: float) -> tuple[np.ndarray, list]:
    """Each pixel's nearest body part (index into the names), by distance to the part's bone (the torso: its own
    quadrilateral; the head: round the nose)."""
    h, w = shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    names = list(PARTS)
    D = np.full((len(names), h, w), 1e9, np.float32)
    f = C.frame_of(P)
    for i, n in enumerate(names):
        a, b, r = PARTS[n]
        if n == "head":
            ears = P[[pp.L_EAR, pp.R_EAR], :2].mean(axis=0)
            c = 0.5 * (P[pp.NOSE, :2] + ears)
            D[i] = np.hypot(xs - c[0], ys - c[1]) - 0.35 * shw
        elif n == "torso":
            D[i] = _seg_dist(xs, ys, f["sh"], f["hip"]) - 0.38 * shw
        else:
            D[i] = _seg_dist(xs, ys, P[a, :2], P[b, :2]) - r * shw
    lab = np.argmin(D, axis=0)
    return lab, names


def _skin_maps(img, o, tone):
    """Two independent skin maps: the parts model's (skin classes) and the colour's (near the face's skin)."""
    cl = o.get("classes")
    by_model = None if cl is None else np.isin(np.argmax(cl, axis=-1), (2, 3))
    by_colour = None
    if tone is not None:
        lab = C.srgb_to_oklab(img.reshape(-1, 3)).reshape(img.shape)
        # lightness counts half: a figure's skin under another light still reads as skin
        d = np.sqrt(0.25 * (lab[..., 0] - tone[0]) ** 2 + (lab[..., 1] - tone[1]) ** 2 + (lab[..., 2] - tone[2]) ** 2)
        by_colour = d < LIMITS["skin_colour_distance"]
    return by_model, by_colour


def _warp(arr, s, R, t, shape):
    """The still's map brought into the picture's pixels (inverse map)."""
    h, w = shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    Ri = R.T / s
    q = np.stack([xs - t[0], ys - t[1]], -1) @ Ri.T
    if arr.ndim == 2:
        return map_coordinates(arr.astype(np.float32), [q[..., 1], q[..., 0]], order=1, mode="constant", cval=0.0)
    return np.stack([map_coordinates(arr[..., k].astype(np.float32), [q[..., 1], q[..., 0]], order=1,
                                     mode="constant", cval=0.0) for k in range(arr.shape[-1])], -1)


def compare(still, o_s, pic, o_p, height_m: float | None = None, limits: dict | None = None,
            skip_above_crown: bool = False, surface_check: bool = False, key: str | None = None) -> dict:
    """skip_above_crown: the picture's outline above its own crown (by the eye-line rule) is left out of what the still
    lacks: hair tied up in a bun or a top-knot that the figure is not meant to have (the 3-D tool draws its own hair
    from the portrait), read as 'the head 5.5 cm missing' on the 3-D tool's first suited singer."""
    lim = dict(LIMITS, **(limits or {}))
    V = C.Verdict()
    res = {"method": METHOD, "readable": [o_s["readable"], o_p["readable"]], "why_unreadable": [o_s["why"],
                                                                                              o_p["why"]]}
    if o_s["pts"] is None or o_p["pts"] is None or not o_p["readable"] or o_s["conf"] < 0.5:
        V.add("readable", LOOK, "the body finder could not read " + " and ".join(
            n for n, o in (("the still", o_s), ("the picture", o_p)) if not o["readable"]))
        res.update(V.result())
        return res
    if not o_s["readable"]:
        V.add("readable", LOOK, "the still was read with doubts: " + "; ".join(o_s["why"]))
    Ps, Pp = o_s["pts"], o_p["pts"]
    idx = [k for k in FIT_POINTS if Ps[k, 2] > 0.5 and Pp[k, 2] > 0.5]
    s, R, t = similarity(Ps[idx, :2], Pp[idx, :2])
    fit = (s * (R @ Ps[idx, :2].T).T + t) - Pp[idx, :2]
    rms = float(np.sqrt((fit ** 2).sum(axis=1).mean()))
    h, w = pic.shape[:2]
    fp = C.frame_of(Pp)
    shw = max(float(np.hypot(*(Pp[pp.L_SH, :2] - Pp[pp.R_SH, :2]))), 0.4 * fp["T"])
    # the picture person's height in pixels (crown by the eye-line rule, floor by the outline)
    mp = C.person_only(o_p)
    ys, xs = np.nonzero(mp)
    floor = float(ys.max())
    from ..local import faces as ff
    re_, le_ = ff.eye_centres(o_p["face"])
    eyes = 0.5 * (re_ + le_)
    half = float(np.dot(eyes - o_p["face"][152], fp["up"]))
    crown_y = float((eyes + fp["up"] * half)[1])
    height_px = max(floor - crown_y, 1.0)
    hm = height_m or 1.75
    cm = 100.0 * hm / height_px                            # cm per picture pixel
    res["scale"] = {"height_m": hm, "height_said": height_m is not None, "cm_per_pixel": round(cm, 4),
                    "fit_rms_cm": round(rms * cm, 2), "fit_points": len(idx)}
    if rms * cm > 6.0:
        V.add("fit", LOOK, f"the still lines up on the picture only to {rms * cm:.1f} cm (the poses differ? check "
              "pose first)")
    ms = _warp(C.person_only(o_s).astype(np.float32), s, R, t, (h, w)) > 0.5
    lab, names = part_map(Pp, (h, w), shw)
    missing = mp & ~ms
    if skip_above_crown:
        left_out = missing & (np.arange(h)[:, None] < crown_y)
        missing &= ~left_out
        res["above_crown_left_out"] = {"pixels": int(left_out.sum()), "crown_y": round(crown_y, 1),
                                       "why": "hair above the crown left out (asked)"}
    extra = ms & ~mp
    dm = distance_transform_edt(missing)
    de = distance_transform_edt(extra)
    # skin against cloth
    tone_p = C.face_tone(pic, o_p["face"])
    tone_s = C.face_tone(still, o_s["face"]) if o_s.get("face") is not None else None
    mp_model, mp_colour = _skin_maps(pic, o_p, tone_p)
    ms_model, ms_colour = _skin_maps(still, o_s, tone_s if tone_s is not None else tone_p)
    if ms_model is not None:
        ms_model = _warp(ms_model.astype(np.float32), s, R, t, (h, w)) > 0.5
    if ms_colour is not None:
        ms_colour = _warp(ms_colour.astype(np.float32), s, R, t, (h, w)) > 0.5
    both = mp & ms
    parts = {}
    for i, n in enumerate(names):
        P = (lab == i)
        area = int((P & mp).sum())
        if area < 30:
            continue
        mi, ex = P & missing, P & extra
        thick_m = 2.0 * float(dm[mi].max()) * cm if mi.any() else 0.0
        thick_e = 2.0 * float(de[ex].max()) * cm if ex.any() else 0.0
        rec = {"area_cm2": num(area * cm * cm, MEASURED, "cm2", 1),
               "missing_share": num(mi.sum() / area, MEASURED), "missing_cm": num(thick_m, MEASURED, "cm", 1),
               "extra_share": num(ex.sum() / area, MEASURED), "extra_cm": num(thick_e, MEASURED, "cm", 1)}
        # cloth missing: the picture has cloth, the still shows skin, where both have the person
        cov = P & both
        votes = []
        if n in ("head", "left hand", "right hand", "left foot", "right foot"):
            cov = cov & False                     # hair, gloves and shoes: not judged as cloth over skin
        for nm, a, b in (("model", mp_model, ms_model), ("colour", mp_colour, ms_colour)):
            if a is None or b is None or cov.sum() < 30:
                continue
            cloth_p = cov & ~a
            if cloth_p.sum() < 0.3 * cov.sum():            # the picture leaves this part bare: nothing to miss
                votes.append((nm, 0.0, 0.0))
                continue
            skin_s = cloth_p & b
            share = float(skin_s.sum() / max(cloth_p.sum(), 1))
            wide = 2.0 * float(distance_transform_edt(skin_s).max()) * cm if skin_s.any() else 0.0
            votes.append((nm, share, wide))
        rec["cloth_missing"] = {nm: {"share": round(sh_, 3), "cm": round(wd, 1)} for nm, sh_, wd in votes}
        lo, hi = lim["cloth_missing_share"]
        flag = [(sh_ >= lo and wd >= lim["cloth_missing_cm"]) for _, sh_, wd in votes]
        big = [(sh_ >= hi and wd >= lim["cloth_missing_cm"]) for _, sh_, wd in votes]
        v = PASS
        if len(votes) == 2 and all(flag):
            v = REDO if any(big) else LOOK
        elif any(flag):
            v = LOOK
        hole = len(votes) == 2 and all(wd >= lim["cloth_hole_cm"] and sh_ > 0 for _, sh_, wd in votes)
        if v == PASS and hole:
            v = LOOK
            wd = min(x[2] for x in votes)
            V.add("cloth", v, f"a hole in the cloth on the {n}: skin shows {wd:.0f} cm across or more, on "
                  f"{max(x[1] for x in votes):.0%} of the cloth there (model and colour agree)")
        elif v != PASS:
            sh_ = max(x[1] for x in votes)
            wd = max(x[2] for x in votes)
            V.add("cloth", v, f"cloth missing on the {n}: skin shows on {sh_:.0%} of the cloth there, up to {wd:.0f} cm "
                  f"across ({', '.join(nm for (nm, a_, b_), f_ in zip(votes, flag) if f_)}"
                  f"{' agree' if len(votes) == 2 and all(flag) else ' only'})")
        rec["verdict"] = v
        # the outline
        for kind, share, thick in (("missing", mi.sum() / area, thick_m), ("extra", ex.sum() / area, thick_e)):
            vt = PASS if thick < lim["outline_cm"][0] else LOOK if thick < lim["outline_cm"][1] else REDO
            vs = PASS if share < lim["outline_share"][0] else LOOK if share < lim["outline_share"][1] else REDO
            vo = REDO if (vt == REDO and vs == REDO) else LOOK if (vt != PASS and vs != PASS) else PASS
            if vo != PASS:
                what = "the still lacks" if kind == "missing" else "the still has extra"
                V.add("outline", vo, f"{n}: {what} {thick:.0f} cm of outline ({share:.0%} of the part)")
                rec["verdict"] = C.worst(rec["verdict"], vo)
        parts[n] = rec
    # the feet
    feet = {}
    for side_, a, b in (("left", pp.L_AN, pp.L_FT), ("right", pp.R_AN, pp.R_FT)):
        def lowest(m, P):
            c = 0.5 * (P[a, :2] + P[b, :2])
            r = 0.25 * shw
            yy, xx = np.nonzero(m[:, max(0, int(c[0] - r)):int(c[0] + r) + 1])
            return float(yy.max()) if yy.size else None
        lp, ls = lowest(mp, Pp), lowest(ms, Pp)
        if lp is None or ls is None:
            continue
        dcm = (ls - lp) * cm
        feet[side_] = num(dcm, MEASURED, "cm", 1)
        v = PASS if abs(dcm) < lim["feet_cm"][0] else LOOK if abs(dcm) < lim["feet_cm"][1] else REDO
        if v != PASS:
            V.add("feet", v, f"the {side_} foot of the still reaches {abs(dcm):.0f} cm "
                  f"{'below' if dcm > 0 else 'above'} the picture's")
    if surface_check or key:
        still_w = _warp(still[..., :3].astype(np.float32), s, R, t, (h, w))
        res["surface"] = surface(still_w, pic, both, lab, names, mp_colour if mp_colour is not None else mp_model,
                                 key, lim, V)
        res["surface_method"] = {"best_for": "cloth the generator smeared or tinted, a painted costume that should be "
                                             "the picture's", "weak_at": "a still under a strong light (ask for an "
                                                                         "unlit still)"}
    res.update(V.result())
    res.update({"parts": parts, "feet_offset_cm": feet,
                "fit": {"scale": round(s, 4), "turn_deg": round(float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))), 2),
                        "shift_px": [round(float(t[0]), 1), round(float(t[1]), 1)]}})
    res["_draw"] = {"both": both, "missing": missing, "extra": extra, "lab": lab, "names": names,
                    "skin_still": ms_colour if ms_colour is not None else ms_model, "skin_pic": mp_colour,
                    "Pp": Pp, "Ps_in_pic": np.c_[(s * (R @ Ps[:, :2].T).T + t), Ps[:, 2]]}
    return res


def draw(pic, still, res: dict, title: str = ""):
    """The picture faded, with what the still lacks in red, what it has extra in blue, and skin where the picture
    has cloth in magenta; the still's points (lined up) in amber over the picture's in cyan."""
    from PIL import Image, ImageDraw
    D = res.get("_draw")
    base = 0.45 * pic + 0.3
    if D:
        ov = base.copy()
        ov[D["missing"]] = [0.9, 0.15, 0.15]
        ov[D["extra"]] = [0.2, 0.4, 0.95]
        if D["skin_still"] is not None and D["skin_pic"] is not None:
            judged = ~np.isin(D["lab"], [i for i, n in enumerate(D["names"]) if n in (
                "head", "left hand", "right hand", "left foot", "right foot")])
            cm = D["skin_still"] & ~D["skin_pic"] & D["both"] & judged
            ov[cm] = [0.95, 0.2, 0.85]
        base = ov
    im, s = C.canvas(base)
    d = ImageDraw.Draw(im, "RGBA")
    if D:
        C.draw_skeleton(d, D["Pp"], s, (40, 220, 230), 3)
        C.draw_skeleton(d, D["Ps_in_pic"], s, (240, 170, 40), 2)
        P = D["Pp"]
        for n, rec in (res.get("parts") or {}).items():
            if rec.get("verdict", PASS) == PASS:
                continue
            a, b, _ = PARTS[n]
            if a is None:
                f_ = C.frame_of(P)
                c = 0.5 * (f_["sh"] + f_["hip"])
            elif b is None:
                c = P[a, :2]
            else:
                c = 0.5 * (P[a, :2] + P[b, :2])
            x, y = c * s
            d.text((x + 8, y - 8), n, fill=C.VERDICT_RGB[rec["verdict"]], font=C.font(16))
    st, _ = C.canvas(still, im.size[1])
    out = Image.new("RGB", (im.size[0] + st.size[0], max(im.size[1], st.size[1])), (18, 18, 22))
    out.paste(im, (0, 0))
    out.paste(st, (im.size[0], 0))
    lines = list(res.get("reasons", []))
    if res.get("scale"):
        sc = res["scale"]
        lines.append(f"red: the still lacks; blue: the still has extra; magenta: skin where the picture has cloth. "
                     f"Height {sc['height_m']} m{' (not said: 1.75 assumed)' if not sc['height_said'] else ''}; "
                     f"fit {sc['fit_rms_cm']} cm")
    return C.banner(out, res["verdict"], lines, title)
