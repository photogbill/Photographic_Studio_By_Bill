"""check picture: one verdict on a start picture of a person (BUILD_PLAN_CHECK.md 1.1).

One whole person in frame, head to feet; facing the camera; arms clear of the body (the angle at each shoulder);
legs apart enough to separate; proportions in heads (the figure-drawing guide: adults 7 to 7.5 heads, the neck 1/3
to 1/2 of a head, the head about 2/3 as wide as tall); build as ratios (shoulders, waist and hips against the height
and each other); extra limbs, by two measures that must agree (the pose finder assumes two arms and two legs and
never reports four); and, when a brief is given, the picture held to it.

Best for: a person standing upright, facing the camera, on a plain or quiet background, arms held out, as the 3-D
tool's start pictures are. Weak at: people seen from the side or sitting; a long skirt or cape (the legs and the
build are then estimated); tall hair or a hat (the head is measured from the face, so only the hair check sees it);
a person cut by the frame.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import label, map_coordinates

from ..local import people as pp
from . import common as C
from .common import ESTIMATED, LOOK, MEASURED, PASS, REDO, num

METHOD = {"best_for": "a whole person standing upright facing the camera, arms out, on a plain or quiet background "
                      "(the 3-D tool's start pictures)",
          "weak_at": "side views, sitting, long skirts or capes (legs and build then estimated), hats or tall hair "
                     "(only the hair check sees them), pictures that cut the person"}

# limits, each a --set name (schema)
LIMITS = {
    "arm_angle_min": 15.0,        # degrees between the upper arm and the torso's down line: under this, look
    "arm_angle_redo": 8.0,        # under this, redo (the arm lies on the body)
    "legs_gap_min": 0.6,          # share of the shins with background between the legs: under this, look
    "legs_gap_redo": 0.25,        # under this, redo
    "heads_tall": [6.8, 8.0],     # pass range (the guide: 7 to 7.5; generated pictures run a little long)
    "neck_heads": [0.26, 0.55],   # neck length in heads (guide 1/3 to 1/2)
    "head_ratio": [0.55, 0.80],   # head width over head height (guide about 2/3)
    "slack": 0.15,                # outside a range by up to this share of it: look; beyond: redo
    "outside_share": 0.008,        # share of the person outline outside the body's own outline: over, an extra limb
    "margin": 0.01,               # the person must stand this share of the frame clear of its top and bottom
}


def _rows(mask, P, f, t_from, t_to, n: int = 24, min_w: float = 0.04):
    """Runs of the person outline across the body (perpendicular to its up line) at heights t (0 = hips, 1 =
    shoulders; negative below the hips), as [(t, [(start, end) along the side, in shoulder widths], ...)]."""
    up, side, hip, T = f["up"], f["side"], f["hip"], f["T"]
    shw = f["shw"]
    s = np.linspace(-2.2 * shw, 2.2 * shw, 441)
    out = []
    for t in np.linspace(t_from, t_to, n):
        c = hip + up * T * t
        X, Y = c[0] + side[0] * s, c[1] + side[1] * s
        m = map_coordinates(mask, [Y, X], order=1, mode="constant", cval=0.0) > 0.5
        runs, k = [], 0
        while k < len(m):
            if m[k]:
                j = k
                while j + 1 < len(m) and m[j + 1]:
                    j += 1
                if (s[j] - s[k]) >= min_w * shw:
                    runs.append((s[k] / shw, s[j] / shw))
                k = j + 1
            else:
                k += 1
        out.append((float(t), runs))
    return out


def _arc_runs(mask, c, down, outer, r: float, shw: float, a0: float = -5.0, a1: float = 140.0):
    """Separate runs of the person outline crossing an arc of radius r round point c, on its outer side, from a0
    degrees (0 = straight down the body) to a1 (toward up); widths in shoulder widths. ``excl``: none."""
    ang = np.radians(np.linspace(a0, a1, 361))
    dirs = np.cos(ang)[:, None] * down[None] + np.sin(ang)[:, None] * outer[None]
    X, Y = c[0] + r * dirs[:, 0], c[1] + r * dirs[:, 1]
    m = map_coordinates(mask, [Y, X], order=1, mode="constant", cval=0.0) > 0.5
    step = r * (ang[1] - ang[0])
    runs, k = [], 0
    while k < len(m):
        if m[k]:
            j = k
            while j + 1 < len(m) and m[j + 1]:
                j += 1
            w = (j - k + 1) * step / shw
            runs.append({"from_deg": round(math.degrees(ang[k]), 1), "to_deg": round(math.degrees(ang[j]), 1),
                         "width": round(w, 3), "touches_start": k == 0})
            k = j + 1
        else:
            k += 1
    return runs


def _torso_free(mask, P, f):
    """The person outline with the torso taken out (row by row, the run that holds the torso's centre line), so
    what is left near the shoulders is arms (and anything else growing there)."""
    h, w = mask.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    up, side, hip, T = f["up"], f["side"], f["hip"], f["T"]
    t = ((xs - hip[0]) * up[0] + (ys - hip[1]) * up[1]) / T
    sd = ((xs - hip[0]) * side[0] + (ys - hip[1]) * side[1]) / f["shw"]
    # a simpler, sturdier torso: between the edges found at each height, from the hips to the shoulders
    rows = _rows(mask, P, f, -0.15, 1.0, n=60, min_w=0.0)
    tt = np.array([r[0] for r in rows])
    lo = np.array([next((a for a, b in r[1] if a <= 0.0 <= b), 0.0) for r in rows])
    hi = np.array([next((b for a, b in r[1] if a <= 0.0 <= b), 0.0) for r in rows])
    lo_i = np.interp(t, tt, lo)
    hi_i = np.interp(t, tt, hi)
    torso = (t >= -0.15) & (t <= 1.0) & (sd >= lo_i - 0.02) & (sd <= hi_i + 0.02)
    hipw = 0.5 * float(np.hypot(*(P[pp.L_HIP, :2] - P[pp.R_HIP, :2]))) / f["shw"]
    legs = (t < 0.05) & (np.abs(sd) <= max(0.45, 1.9 * hipw))
    return (mask > 0.5) & ~torso & ~legs, torso | legs


def measure(img: np.ndarray, o: dict, brief: dict | None = None) -> dict:
    """Every measurement of one person in a picture, each with how it was got."""
    h, w = img.shape[:2]
    P = o["pts"]
    mask = o["mask"]
    f = C.frame_of(P)
    up, side, T = f["up"], f["side"], f["T"]
    face = o["face"]
    from ..local import faces as ff
    re_, le_ = ff.eye_centres(face)
    eyes = 0.5 * (re_ + le_)
    chin = face[152]
    half_head = float(np.dot(eyes - chin, up))
    head_h = 2.0 * half_head                                  # the eye line halves the head (estimated)
    crown = eyes + up * half_head
    head_w = float(np.hypot(*(face[234] - face[454])))
    jaw_w = float(np.hypot(*(face[172] - face[397])))
    # the floor: the lowest foot point, or the outline's bottom under the feet when lower
    feet = P[[pp.L_AN, pp.R_AN, 29, 30, pp.L_FT, pp.R_FT]]
    foot_low = float(np.max(-(feet[:, :2] - f["hip"]) @ up))
    m = mask > 0.5
    ys, xs = np.nonzero(m)
    proj = -((xs - f["hip"][0]) * up[0] + (ys - f["hip"][1]) * up[1])
    sidep = (xs - f["hip"][0]) * side[0] + (ys - f["hip"][1]) * side[1]
    shw_pts = float(np.hypot(*(P[pp.L_SH, :2] - P[pp.R_SH, :2])))
    f["shw"] = max(shw_pts, 0.4 * T)
    near_feet = np.abs(sidep) < 1.2 * f["shw"]
    floor_mask = float(np.percentile(proj[near_feet], 99.8)) if near_feet.any() else foot_low
    floor = max(foot_low, floor_mask)
    crown_h = float(np.dot(crown - f["hip"], up))
    height = crown_h + floor
    # hair: the outline's top over the head (measured)
    head_c = eyes
    hp = (xs - head_c[0]) * side[0] + (ys - head_c[1]) * side[1]
    hz = np.abs(hp) < 0.9 * head_w
    top = float(np.max((xs[hz] - f["hip"][0]) * up[0] + (ys[hz] - f["hip"][1]) * up[1])) if hz.any() else crown_h
    hair_above = (top - crown_h) / max(head_h, 1e-6)
    # the neck
    pit = P[[pp.L_SH, pp.R_SH], :2].mean(axis=0)
    neck_len = float(np.dot(chin - pit, up))
    mid = 0.5 * (chin + pit)
    s = np.linspace(-1.5 * head_w, 1.5 * head_w, 301)
    line = map_coordinates(mask, [mid[1] + side[1] * s, mid[0] + side[0] * s], order=1, mode="constant") > 0.5
    c0 = 150
    neck_w = None
    if line[c0]:
        a = c0
        while a > 0 and line[a - 1]:
            a -= 1
        b = c0
        while b < len(line) - 1 and line[b + 1]:
            b += 1
        neck_w = float(s[b] - s[a])
    # build: shoulders, waist and hips from the body-part measures (outline, arms cut away by their tubes)
    from ..local import bodies as BD
    frac = np.c_[P[:, 0] / w, P[:, 1] / h, P[:, 2]]
    parts = {q["part"]: q for q in BD.find_parts([frac], mask, w, h) if q["side"] == ""}
    L = float(max(w, h))

    def part_w(name):
        q = parts.get(name)
        if not q:
            return None, ESTIMATED
        how = MEASURED if q["how_l"] == MEASURED and q["how_r"] == MEASURED else ESTIMATED
        return (q["wl"] + q["wr"]) * L, how
    shoulders, sh_how = part_w("shoulders")
    waist, wa_how = part_w("waist")
    hips, hi_how = part_w("hips")
    # angles at the shoulders and the hips
    down = -up

    def ang(a, b, ref):
        return C.angle_between(P[b, :2] - P[a, :2], ref)
    arm_l, arm_r = ang(pp.L_SH, pp.L_EL, down), ang(pp.R_SH, pp.R_EL, down)
    elb_l = 180.0 - C.angle_between(P[pp.L_SH, :2] - P[pp.L_EL, :2], P[pp.L_WR, :2] - P[pp.L_EL, :2])
    elb_r = 180.0 - C.angle_between(P[pp.R_SH, :2] - P[pp.R_EL, :2], P[pp.R_WR, :2] - P[pp.R_EL, :2])
    leg_l, leg_r = ang(pp.L_HIP, pp.L_KN, down), ang(pp.R_HIP, pp.R_KN, down)
    # rows across the shins: are the legs apart, and how many legs
    tk = float(np.dot(P[[pp.L_KN, pp.R_KN], :2].mean(axis=0) - f["hip"], up)) / T
    ta = float(np.dot(P[[pp.L_AN, pp.R_AN], :2].mean(axis=0) - f["hip"], up)) / T
    shin = _rows(mask, P, f, tk + 0.1 * (ta - tk), ta - 0.1 * (ta - tk), n=20, min_w=0.05)
    legs_runs = [len([r for r in runs if abs(0.5 * (r[0] + r[1])) < 1.3]) for _, runs in shin]
    legs_apart = float(np.mean([n >= 2 for n in legs_runs])) if legs_runs else 0.0
    legs_count = int(np.median(legs_runs)) if legs_runs else 0
    legs_cloth = None                                   # how much of the shins the parts model calls clothes
    if o.get("classes") is not None:
        cl = o["classes"]
        pts_t = ((xs - f["hip"][0]) * up[0] + (ys - f["hip"][1]) * up[1]) / T
        sel = (pts_t <= tk) & (pts_t >= ta) & (np.abs(sidep) < 1.3 * f["shw"])
        if sel.any():
            legs_cloth = float(np.mean(np.argmax(cl[ys[sel], xs[sel]], axis=-1) == 4))
    # rows across the body, from the chest to below the hips: separate runs out to each side of the torso and the
    # legs are arms (an independent count of arms, per side)
    hipw = 0.5 * float(np.hypot(*(P[pp.L_HIP, :2] - P[pp.R_HIP, :2]))) / f["shw"]
    tor = _rows(mask, P, f, -0.35, 0.6, n=40, min_w=0.05)
    per_side = {"left": [], "right": []}
    clear = []
    sl = 1.0 if float(np.dot(P[pp.L_SH, :2] - f["sh"], side)) >= 0 else -1.0     # which sign is their left
    for tt, runs in tor:
        core = [r for r in runs if r[0] <= 0.0 <= r[1]]
        lim_in = max(core[0][1], -core[0][0]) if (core and tt >= -0.05) else max(0.45, 1.9 * hipw)
        outs = [r for r in runs if not (r[0] <= 0.0 <= r[1]) and abs(0.5 * (r[0] + r[1])) > lim_in]
        nl = len([r for r in outs if 0.5 * (r[0] + r[1]) * sl > 0])
        nr = len(outs) - nl
        per_side["left"].append(nl)
        per_side["right"].append(nr)
        if core and tt >= 0.1:
            clear.append(nl >= 1 and nr >= 1)
    arms_rows = [int(np.round(np.percentile(v, 85))) if v else 0 for v in per_side.values()]
    arm_clear_rows = float(np.mean(clear)) if clear else 0.0
    # arcs round each shoulder, outer side, two distances (the torso taken out first)
    free, _ = _torso_free(mask, P, f)
    free = free.astype(np.float32)
    arcs = {}
    for name, sh_i, el_i, sgn in (("left", pp.L_SH, pp.L_EL, 1.0), ("right", pp.R_SH, pp.R_EL, -1.0)):
        c = P[sh_i, :2]
        outer = side * (1.0 if float(np.dot(c - f["sh"], side)) >= 0 else -1.0)
        ua = float(np.hypot(*(P[el_i, :2] - c)))
        ua = max(ua, 0.45 * T)
        got = []
        for k in (1.4, 1.9):
            runs = [r for r in _arc_runs(free, c, down, outer, k * ua, f["shw"], 0.0, 150.0)
                    if r["width"] >= 0.06]
            got.append(runs)
        arcs[name] = got
    arms_arc = [max(len(g[0]), len(g[1])) for g in arcs.values()]
    # the outline outside the body's own outline (drawn from the points): extra limbs, other people's parts
    from ..local.cutout import body_envelope
    g = 256.0 / max(h, w)
    gh, gw = int(round(h * g)), int(round(w * g))
    yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float64)
    env = body_envelope(frac, face, (xx + 0.5) / g, (yy + 0.5) / g, w, h,
                        (1.0 / g, 1.0 / g), margin=0.35)
    ms = map_coordinates(mask, [(yy + 0.5) / g - 0.5, (xx + 0.5) / g - 0.5], order=1) > 0.5
    outside = ms & ~env["env"]
    # below the hips and within the legs' reach, outline outside the body is a skirt, a cape or a train: not a limb
    gx, gy = (xx + 0.5) / g, (yy + 0.5) / g
    tg = ((gx - f["hip"][0]) * up[0] + (gy - f["hip"][1]) * up[1]) / T
    sg = np.abs((gx - f["hip"][0]) * side[0] + (gy - f["hip"][1]) * side[1]) / f["shw"]
    skirt = outside & (tg < 0.0) & (sg < 1.2)
    outside = outside & ~skirt
    lab, n = label(outside)
    blobs = []
    if n:
        sizes = np.bincount(lab.ravel())[1:]
        for i in np.argsort(-sizes)[:4]:
            if sizes[i] < 6:
                break
            yb, xb = np.nonzero(lab == i + 1)
            blobs.append({"at": [round(float(xb.mean() / g)), round(float(yb.mean() / g))],
                          "share": round(float(sizes[i] / max(ms.sum(), 1)), 4)})
    outside_share = float(outside.sum() / max(ms.sum(), 1))
    # in frame
    top_px = float(ys.min()) if ys.size else 0.0
    bot_px = float(ys.max()) if ys.size else float(h)
    return {
        "frame": f, "head_h": head_h, "crown": crown, "eyes": eyes, "chin": chin, "pit": pit,
        "numbers": {
            "height_px": num(height, ESTIMATED, "px", 1),
            "head_height_px": num(head_h, ESTIMATED, "px", 1),
            "heads_tall": num(height / max(head_h, 1e-6), ESTIMATED, "heads"),
            "neck_heads": num(neck_len / max(head_h, 1e-6), ESTIMATED, "heads"),
            "neck_to_jaw": num(None if neck_w is None else neck_w / max(jaw_w, 1e-6), MEASURED if neck_w else
                               ESTIMATED),
            "head_ratio": num(head_w / max(head_h, 1e-6), ESTIMATED),
            "hair_above_crown_heads": num(hair_above, MEASURED, "heads"),
            "shoulders_heights": num(None if shoulders is None else shoulders / height, sh_how),
            "waist_heights": num(None if waist is None else waist / height, wa_how),
            "hips_heights": num(None if hips is None else hips / height, hi_how),
            "shoulders_to_hips": num(None if not (shoulders and hips) else shoulders / hips,
                                     MEASURED if sh_how == hi_how == MEASURED else ESTIMATED),
            "waist_to_hips": num(None if not (waist and hips) else waist / hips,
                                 MEASURED if wa_how == hi_how == MEASURED else ESTIMATED),
            "arm_angle_left_deg": num(arm_l, MEASURED, "deg", 1), "arm_angle_right_deg": num(arm_r, MEASURED, "deg", 1),
            "elbow_bend_left_deg": num(elb_l, MEASURED, "deg", 1), "elbow_bend_right_deg": num(elb_r, MEASURED, "deg", 1),
            "leg_angle_left_deg": num(leg_l, MEASURED, "deg", 1), "leg_angle_right_deg": num(leg_r, MEASURED, "deg", 1),
            "legs_apart_share": num(legs_apart, MEASURED),
            "shins_in_cloth_share": num(legs_cloth, MEASURED),
            "arms_clear_share": num(arm_clear_rows, MEASURED),
            "outside_outline_share": num(outside_share, MEASURED, "", 4),
            "skirt_share": num(float(skirt.sum() / max(ms.sum(), 1)), MEASURED, "", 4),
            "top_margin": num(top_px / h, MEASURED), "bottom_margin": num(1.0 - (bot_px + 1) / h, MEASURED),
        },
        "counts": {"arms_by_arcs": arms_arc, "arms_by_rows": arms_rows, "legs_by_rows": legs_count,
                   "arcs": arcs, "outside_blobs": blobs},
    }


def judge(img: np.ndarray, o: dict, brief: dict | None = None, limits: dict | None = None) -> dict:
    """The verdict on one start picture (see the module notes)."""
    lim = dict(LIMITS, **(limits or {}))
    V = C.Verdict()
    n_found, n_pieces = C.person_count(o)
    res = {"readable": o["readable"], "why_unreadable": o["why"], "method": METHOD, "people_found": n_found,
           "person_pieces": n_pieces}
    if n_found > 1 or n_pieces > 1:
        two = n_found > 1 and n_pieces > 1
        V.add("one_person", REDO if two else LOOK, f"{max(n_found, n_pieces)} people or person-sized pieces in the "
              f"picture (finder {n_found}, outline {n_pieces})")
    if not o["readable"]:
        V.add("readable", LOOK, "the body finder could not read this picture: " + "; ".join(o["why"]))
        res.update(V.result())
        return res
    M = measure(img, o, brief)
    N = M["numbers"]
    res["numbers"] = N
    res["counts"] = M["counts"]
    # in frame
    tm, bm = N["top_margin"]["value"], N["bottom_margin"]["value"]
    P = o["pts"]
    if tm < lim["margin"] or bm < lim["margin"]:
        # a redo needs a second measure that agrees: the finder's own points at that edge (the feet's lowest point
        # within the margin, or not seen; the eyes within a head of the top, or not seen). A sole or a bun that only
        # reaches the edge, with the feet or the face whole inside, is a look (seen on a dancer's dressed picture:
        # the slippers 0.8 % from the bottom, his toes 2 % clear)
        hh = float(img.shape[0])
        top = tm < lim["margin"]
        if top:
            ey = P[[pp.L_EYE, pp.R_EYE, pp.NOSE]]
            agree = float(ey[:, 1].min()) / hh < 3 * lim["margin"] or float(ey[:, 2].min()) < 0.5
        else:
            ft = P[[29, 30, pp.L_FT, pp.R_FT]]
            agree = 1.0 - float(ft[:, 1].max()) / hh < lim["margin"] or float(ft[:, 2].min()) < 0.5
        V.add("in_frame", REDO if agree else LOOK, "the person touches the frame's " + ("top" if top else "bottom") +
              (": not the whole person head to feet" if agree else
               ", but the finder sees the " + ("face" if top else "feet") + " whole inside it"))
    else:
        V.add("in_frame", PASS)
    if min(P[[pp.L_AN, pp.R_AN, pp.NOSE], 2]) < 0.5:
        V.add("in_frame", LOOK, "the finder is not sure it sees the feet and the face")
    # facing
    from ..local import bodies as BD
    h, w = img.shape[:2]
    body = BD.Body(np.c_[P[:, 0] / w, P[:, 1] / h, P[:, 2]], w, h)
    view, facing = body.view()
    res["view"] = view
    if view != "front" or facing != 0.0:
        V.add("facing", REDO if view == "side" else LOOK, f"the person is {view}" +
              ("" if facing == 0.0 else ", the head turned") + ", not facing the camera")
    else:
        V.add("facing", PASS)
    # arms clear: the angle at each shoulder, and gaps between arm and torso in rows across the body
    for sd in ("left", "right"):
        a = N[f"arm_angle_{sd}_deg"]["value"]
        v = PASS if a >= lim["arm_angle_min"] else LOOK if a >= lim["arm_angle_redo"] else REDO
        V.add("arms_clear", v, "" if v == PASS else f"their {sd} arm is {a:.0f} degrees from the body "
              f"(at least {lim['arm_angle_min']:.0f})")
    if N["arms_clear_share"]["value"] < 0.3 and min(N["arm_angle_left_deg"]["value"],
                                                     N["arm_angle_right_deg"]["value"]) < lim["arm_angle_min"] + 10:
        V.add("arms_clear", LOOK, f"background shows between arms and body on only "
              f"{N['arms_clear_share']['value']:.0%} of the torso")
    # legs apart
    la = N["legs_apart_share"]["value"]
    v = PASS if la >= lim["legs_gap_min"] else LOOK if la >= lim["legs_gap_redo"] else REDO
    lc = N["shins_in_cloth_share"]["value"]
    covered = v != PASS and lc is not None and lc > 0.5
    if covered:
        v = LOOK                     # a skirt or a robe hides the legs: their gap cannot be seen, so not a redo
    V.add("legs_apart", v, "" if v == PASS else f"background shows between the legs on {la:.0%} of the shins "
          f"(at least {lim['legs_gap_min']:.0%})" + (f"; {lc:.0%} of the shins are clothes, so the legs are hidden, "
                                                     "not judged" if covered else ""))
    # proportions
    for key, name, rng in (("heads_tall", "heads tall", lim["heads_tall"]), ("neck_heads", "neck (heads)",
                                                                               lim["neck_heads"]),
                           ("head_ratio", "head width / height", lim["head_ratio"])):
        val = N[key]["value"]
        v = C.band(val, rng[0], rng[1], lim["slack"])
        V.add("proportions", LOOK if v == REDO else v, "" if v == PASS else
              f"{name} {val:.2f}, the guide's range {rng[0]}-{rng[1]} (estimated: a person should look)")
    # extra limbs: arcs at the shoulders, rows across the torso, the outline outside the body's own outline
    arcs = M["counts"]["arms_by_arcs"]
    rows = M["counts"]["arms_by_rows"]
    outside = N["outside_outline_share"]["value"]
    extra_arc = any(n >= 2 for n in arcs)
    extra_rows = any(n >= 2 for n in rows)
    extra_out = outside > lim["outside_share"]
    votes = int(extra_arc) + int(extra_rows) + int(extra_out)
    reason = (f"limbs: arms by the arcs at the shoulders {arcs[0]} and {arcs[1]} (one each expected), by rows across "
              f"the body {rows[0]} and {rows[1]} (one each expected); {outside:.1%} of the outline lies outside the body's own outline")
    res["extra_limbs"] = {"arcs": extra_arc, "rows": extra_rows, "outside": extra_out}
    if votes >= 2:
        V.add("extra_limbs", REDO, "more than two arms, by two measures that agree: " + reason)
    elif votes == 1:
        V.add("extra_limbs", LOOK, "perhaps an extra limb (one measure only): " + reason)
    else:
        V.add("extra_limbs", PASS)
    if M["counts"]["legs_by_rows"] > 2:
        V.add("extra_limbs", LOOK, f"{M['counts']['legs_by_rows']} legs across the shins")
    # the brief
    if brief:
        _brief(V, N, brief, lim)
    res.update(V.result())
    res["_draw"] = M
    return res


def _rng(b, k):
    v = b.get(k)
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v) * 0.93, float(v) * 1.07
    return float(v[0]), float(v[1])


BRIEF_KEYS = {"shoulders_to_hips": "shoulders over hips", "waist_to_hips": "waist over hips",
              "shoulders_heights": "shoulders over height", "waist_heights": "waist over height",
              "hips_heights": "hips over height", "heads_tall": "heads tall", "neck_heads": "neck in heads"}


def _brief(V, N, brief: dict, lim: dict) -> None:
    """The picture held to a brief given as numbers: {"shoulders_to_hips": [lo, hi] or a value, ..., "hair":
    "short" | "long" | "up" | "any"}. A build ratio outside its range is a redo only when two ratios agree."""
    bad = []
    for k, name in BRIEF_KEYS.items():
        r = _rng(brief, k)
        if r is None or N.get(k, {}).get("value") is None:
            continue
        val = N[k]["value"]
        v = C.band(val, r[0], r[1], lim["slack"])
        if v != PASS:
            bad.append((k, v, f"{name} {val:.2f}, the brief asks {r[0]:.2f}-{r[1]:.2f}"))
    build = [b for b in bad if b[0] in ("shoulders_to_hips", "waist_to_hips", "shoulders_heights", "hips_heights",
                                        "waist_heights")]
    for k, v, why in bad:
        agree = len(build) >= 2 and k in [b[0] for b in build]
        V.add("brief", REDO if (v == REDO and (agree or k not in [b[0] for b in build])) else LOOK, why)
    hair = str(brief.get("hair", "any")).lower()
    up = N["hair_above_crown_heads"]["value"]
    if hair == "short" and up is not None and up > 0.30:
        V.add("brief", REDO if up > 0.45 else LOOK, f"the hair stands {up:.2f} of a head above the crown (a bun or "
              "tall hair); the brief asks short hair")
    if not bad and hair in ("any", "") or (hair == "short" and up is not None and up <= 0.30 and not bad):
        V.add("brief", PASS)


def draw(img: np.ndarray, o: dict, res: dict, title: str = ""):
    """The picture with the points, the arcs and the flags."""
    from PIL import ImageDraw
    im, s = C.canvas(img)
    d = ImageDraw.Draw(im, "RGBA")
    if o.get("mask") is not None:
        pass
    if o.get("pts") is not None:
        C.draw_skeleton(d, o["pts"], s)
    M = res.get("_draw")
    if M:
        f = M["frame"]
        for p, col in ((M["crown"], C.HOW_RGB[ESTIMATED]), (M["chin"], C.HOW_RGB[MEASURED]),
                       (M["pit"], C.HOW_RGB[ESTIMATED])):
            x, y = p * s
            d.line([(x - 40, y), (x + 40, y)], fill=col, width=3)
        for name, (sh_i, el_i) in (("left", (pp.L_SH, pp.L_EL)), ("right", (pp.R_SH, pp.R_EL))):
            c = o["pts"][sh_i, :2]
            ua = max(float(np.hypot(*(o["pts"][el_i, :2] - c))), 0.45 * f["T"])
            n = M["counts"]["arms_by_arcs"][0 if name == "left" else 1]
            col = C.VERDICT_RGB[PASS if n <= 1 else REDO]
            for k in (1.4, 1.9):
                r = k * ua * s
                d.ellipse([c[0] * s - r, c[1] * s - r, c[0] * s + r, c[1] * s + r], outline=col + (160,), width=2)
        for b in M["counts"]["outside_blobs"]:
            x, y = np.asarray(b["at"]) * s
            d.ellipse([x - 14, y - 14, x + 14, y + 14], outline=C.VERDICT_RGB[REDO], width=4)
    N = res.get("numbers") or {}
    lines = list(res.get("reasons", []))
    if N:
        lines.append(f"heads tall {N['heads_tall']['value']}  neck {N['neck_heads']['value']} head  head w/h "
                     f"{N['head_ratio']['value']}  shoulders/hips {N['shoulders_to_hips']['value']}  waist/hips "
                     f"{N['waist_to_hips']['value']}  arms {N['arm_angle_left_deg']['value']}/"
                     f"{N['arm_angle_right_deg']['value']} deg")
    return C.banner(im, res["verdict"], lines, title)
