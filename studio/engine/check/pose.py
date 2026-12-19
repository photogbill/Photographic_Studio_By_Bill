"""check pose: two pictures of the same person (bare and dressed) held in the same pose? (BUILD_PLAN_CHECK.md 1.2)

Joint by joint, the difference in angle at the shoulders, elbows, hips and knees; the difference in scale and
position; whether it is the same person at all (face shape and skin, common.same_person); a verdict with the worst
joint named. A garment is cut from the dressed picture and worn by the body made from the bare one, so where the
garment covers a limb (a sleeve, a trouser leg) the limits are tighter: a sleeve made on an arm held 5 degrees away
from the body's comes out open.

Measures per joint, independent of each other:
* the angle in the picture (the upper arm against the torso's down line, the thigh likewise; the bend at the elbow
  and the knee), measured from the body points;
* where the far end sits (wrist, ankle) in the body's own frame, in torso lengths, measured;
* how much the limb is foreshortened (its length in the picture against the torso's): an arm brought forward looks
  shorter; turned into degrees, estimated, and reported only (on plainly right pairs it reads 10 to 15 degrees).
A redo needs the angle and the far end to agree. A joint is estimated (amber, never a redo alone) when the finder is
unsure of it, or loose cloth hides it (the dressed outline across the limb is much wider than the bare one's).

Best for: the 3-D tool's pairs: one generated person, bare and dressed, standing facing the camera. Weak at: a limb
turned straight toward the camera (its angle in the picture says little); long robes and wide sleeves (joints then
estimated); two pictures framed very differently (the scale and position are reported, not corrected away).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import map_coordinates

from ..local import people as pp
from . import common as C
from .common import ESTIMATED, LOOK, MEASURED, PASS, REDO, num

METHOD = {"best_for": "a bare and a dressed picture of one generated person, standing, facing the camera",
          "weak_at": "limbs pointing at the camera, long robes and wide sleeves (joints estimated), pictures framed "
                     "very differently"}

LIMITS = {
    "covered_deg": [2.0, 3.0],      # a limb the garment covers: pass under the first, look under the second, else
                                    # redo (3 degrees at the shoulder moves the wrist about 3 cm: more than a fitted
                                    # sleeve's ease)
    "bare_deg": [5.0, 10.0],        # a limb the garment leaves bare
    "bend_deg": [8.0, 15.0],        # elbow and knee bends
    "end_arm_covered": [0.03, 0.05],  # wrist moved, in torso lengths (pass under, look under, else redo)
    "end_arm_bare": [0.06, 0.12],
    "end_leg_covered": [0.05, 0.10],  # ankle moved (shoes move the ankle point a little)
    "end_leg_bare": [0.08, 0.15],
    "scale": [0.03, 0.08],          # torso length differs by this share
    "shift": [0.03, 0.08],          # torso centre moved by this share of the height
    "loose": 1.6,                   # dressed limb wider than bare by this factor: loose cloth, joint estimated
    "covered_share": 0.5,           # a limb is covered when the parts model calls this share of it clothes
}

JOINTS = {   # name: (root, joint, end, kind)
    "shoulder_left": (pp.L_SH, pp.L_EL, pp.L_WR, "arm"), "shoulder_right": (pp.R_SH, pp.R_EL, pp.R_WR, "arm"),
    "hip_left": (pp.L_HIP, pp.L_KN, pp.L_AN, "leg"), "hip_right": (pp.R_HIP, pp.R_KN, pp.R_AN, "leg"),
}


def _signed(v, f) -> float:
    """The direction of v in the body's frame: degrees from the down line, positive away from the body's centre
    line on the side v lies on (so left and right read alike)."""
    d = float(np.dot(v, -f["up"]))
    s = float(np.dot(v, f["side"]))
    return math.degrees(math.atan2(abs(s), d))


def _width_across(mask, a, b, t: float, reach: float) -> float | None:
    """The outline's width across the limb a->b at t (0..1 along it), pixels; None when the centre is outside."""
    d = b - a
    L = float(np.hypot(*d))
    d = d / max(L, 1e-9)
    n = np.array([-d[1], d[0]])
    c = a + d * L * t
    s = np.linspace(-reach, reach, 201)
    m = map_coordinates(mask, [c[1] + n[1] * s, c[0] + n[0] * s], order=1, mode="constant") > 0.5
    k = 100
    if not m[k]:
        return None
    i = k
    while i > 0 and m[i - 1]:
        i -= 1
    j = k
    while j < 200 and m[j + 1]:
        j += 1
    return float(s[j] - s[i])


def _cloth_share(o, a, b) -> float | None:
    cl = o.get("classes")
    if cl is None:
        return None
    h, w = cl.shape[:2]
    got = []
    for t in np.linspace(0.15, 0.85, 9):
        x, y = (a + (b - a) * t).round().astype(int)
        if 0 <= x < w and 0 <= y < h:
            got.append(int(np.argmax(cl[y, x])) == 4)
    return float(np.mean(got)) if got else None


def _band3(val, lims, how):
    v = PASS if val < lims[0] else LOOK if val < lims[1] else REDO
    return LOOK if (v == REDO and how == ESTIMATED) else v


def compare(img_a, o_a, img_b, o_b, limits: dict | None = None) -> dict:
    """Picture a (bare) against picture b (dressed)."""
    lim = dict(LIMITS, **(limits or {}))
    V = C.Verdict()
    res = {"method": METHOD, "readable": [o_a["readable"], o_b["readable"]],
           "why_unreadable": [o_a["why"], o_b["why"]]}
    if not (o_a["readable"] and o_b["readable"]):
        V.add("readable", LOOK, "the body finder could not read " + " and ".join(
            n for n, o in (("the first picture", o_a), ("the second picture", o_b)) if not o["readable"]))
        res.update(V.result())
        return res
    Pa, Pb = o_a["pts"], o_b["pts"]
    fa, fb = C.frame_of(Pa), C.frame_of(Pb)
    joints = {}
    worst_j = (None, -1.0, PASS)
    for name, (r, j, e, kind) in JOINTS.items():
        ua, ub = Pa[j, :2] - Pa[r, :2], Pb[j, :2] - Pb[r, :2]
        ang_a, ang_b = _signed(ua, fa), _signed(ub, fb)
        d_ang = abs(ang_a - ang_b)
        bend_a = 180.0 - C.angle_between(Pa[r, :2] - Pa[j, :2], Pa[e, :2] - Pa[j, :2])
        bend_b = 180.0 - C.angle_between(Pb[r, :2] - Pb[j, :2], Pb[e, :2] - Pb[j, :2])
        d_bend = abs(bend_a - bend_b)
        # the far end in each body's own frame (torso lengths from the root)
        def end_at(P, f):
            v = P[e, :2] - P[r, :2]
            return np.array([np.dot(v, f["side"]), np.dot(v, f["up"])]) / f["T"]
        shift = float(np.hypot(*(end_at(Pa, fa) - end_at(Pb, fb))))
        # foreshortening: the limb's length against the torso's, the longer taken as seen side-on
        la = (np.hypot(*ua) + np.hypot(*(Pa[e, :2] - Pa[j, :2]))) / fa["T"]
        lb = (np.hypot(*ub) + np.hypot(*(Pb[e, :2] - Pb[j, :2]))) / fb["T"]
        fwd = math.degrees(abs(math.acos(min(1.0, min(la, lb) / max(la, lb)))))
        # estimated? the finder unsure, or loose cloth over the joint
        vis = float(min(Pa[j, 2], Pb[j, 2], Pa[r, 2], Pb[r, 2]))
        reach = 0.9 * fa["T"]
        wa = _width_across(o_a["mask"], Pa[r, :2], Pa[e, :2], 0.5, reach)
        wb = _width_across(o_b["mask"], Pb[r, :2], Pb[e, :2], 0.5, reach)
        loose = wa is not None and wb is not None and (wb / max(wa, 1e-6)) > lim["loose"]
        how = ESTIMATED if (vis < 0.8 or loose) else MEASURED
        cover = _cloth_share(o_b, Pb[r, :2], Pb[e, :2])
        covered = cover is not None and cover >= lim["covered_share"]
        rng = lim["covered_deg"] if covered else lim["bare_deg"]
        v_ang = _band3(d_ang, rng, how)
        v_end = _band3(shift, lim[f"end_{kind}_{'covered' if covered else 'bare'}"], how)
        v_bend = _band3(d_bend, lim["bend_deg"], how)
        v_fwd = PASS            # foreshortening is reported, not judged: shoes, cuffs and the finder move it 10-15
        #                         degrees on pairs that are plainly right
        # a redo needs the angle and the far end to agree
        v = v_ang if v_ang != REDO else (REDO if v_end != PASS else LOOK)
        if v_bend == REDO and v_end != PASS:
            v = REDO
        v = C.worst(v, LOOK if v_bend == LOOK else PASS, v_fwd)
        side = name.split("_")[1]
        what = "arm" if kind == "arm" else "leg"
        cap = (lambda x: x if (x != REDO or v == REDO) else LOOK)
        if v_ang != PASS:
            V.add("pose", v_ang if v_ang != REDO else v, f"their {side} {what} is {d_ang:.1f} degrees from the first "
                  f"picture's ({ang_a:.1f} against {ang_b:.1f}"
                  f"{', under a sleeve' if covered and kind == 'arm' else ''}"
                  f"{', under cloth' if covered and kind == 'leg' else ''}" + (", estimated: loose cloth"
                                                                               if loose else "") + ")")
        if v_end != PASS:
            V.add("pose", cap(v_end), f"their {side} {'wrist' if kind == 'arm' else 'ankle'} moved {shift:.2f} "
                  "torso lengths")
        if v_bend != PASS:
            V.add("pose", cap(v_bend), f"their {side} {'elbow' if kind == 'arm' else 'knee'} bends {d_bend:.1f} "
                  "degrees differently")
        V.add("pose", PASS)
        joints[name] = {"verdict": v, "angle_a_deg": num(ang_a, how, "deg", 1), "angle_b_deg": num(ang_b, how, "deg", 1),
                        "angle_difference_deg": num(d_ang, how, "deg", 1),
                        "bend_difference_deg": num(d_bend, how, "deg", 1),
                        "end_shift_torsos": num(shift, how, "", 3),
                        "forward_deg": num(fwd, ESTIMATED, "deg", 1), "covered": covered,
                        "cloth_share": None if cover is None else round(cover, 2), "loose": loose,
                        "how": how}
        score = max(d_ang / rng[1], shift / lim[f"end_{kind}_{'covered' if covered else 'bare'}"][1])
        if C._RANK[v] > C._RANK[worst_j[2]] or (v == worst_j[2] and score > worst_j[1]):
            worst_j = (name, score, v)
    # scale and position
    ha = abs(float(np.dot(Pa[[pp.L_AN, pp.R_AN], :2].mean(axis=0) - Pa[pp.NOSE, :2], fa["up"])))
    sc = fb["T"] / fa["T"] - 1.0
    cen_a = 0.5 * (fa["sh"] + fa["hip"])
    cen_b = 0.5 * (fb["sh"] + fb["hip"])
    mv = float(np.hypot(*(cen_b - cen_a))) / max(ha, 1e-6)
    vs = PASS if abs(sc) < lim["scale"][0] else LOOK if abs(sc) < lim["scale"][1] else REDO
    vp = PASS if mv < lim["shift"][0] else LOOK if mv < lim["shift"][1] else REDO
    V.add("framing", C.worst(vs, vp), "; ".join(x for x in (
        f"the person is {abs(sc):.0%} {'larger' if sc > 0 else 'smaller'} in the second picture" if vs != PASS else "",
        f"the person moved {mv:.0%} of their height" if vp != PASS else "") if x))
    # the same person?
    sp = C.same_person(img_a, o_a, img_b, o_b)
    for rr in sp["reasons"] or [""]:
        V.add("same_person", sp["verdict"], rr)
    res.update(V.result())
    res.update({"joints": joints, "worst_joint": worst_j[0], "scale_difference": num(sc, MEASURED, "", 3),
                "position_difference_heights": num(mv, MEASURED, "", 3), "same_person": sp,
                "estimated_joints": [k for k, j in joints.items() if j["how"] == ESTIMATED]})
    return res


def draw(img_a, o_a, img_b, o_b, res: dict, title: str = ""):
    """The two pictures side by side, the second's points laid on the first (lined up on the torso) in amber."""
    from PIL import Image, ImageDraw
    ia, sa = C.canvas(img_a, 800)
    ib, sb = C.canvas(img_b, 800)
    H = max(ia.size[1], ib.size[1])
    out = Image.new("RGB", (ia.size[0] + ib.size[0], H), (18, 18, 22))
    out.paste(ia, (0, 0))
    out.paste(ib, (ia.size[0], 0))
    d = ImageDraw.Draw(out, "RGBA")
    if o_a.get("pts") is not None:
        C.draw_skeleton(d, o_a["pts"], sa, (40, 220, 230), 3)
    if o_b.get("pts") is not None:
        Pb = o_b["pts"].copy()
        Pb[:, 0] += ia.size[0] / sb
        C.draw_skeleton(d, Pb, sb, (40, 220, 230), 3)
    if o_a.get("pts") is not None and o_b.get("pts") is not None:
        fa, fb = C.frame_of(o_a["pts"]), C.frame_of(o_b["pts"])
        k = fa["T"] / fb["T"]
        Pm = o_a["pts"].copy()
        Pm[:, :2] = (o_b["pts"][:, :2] - (0.5 * (fb["sh"] + fb["hip"]))) * k + 0.5 * (fa["sh"] + fa["hip"])
        C.draw_skeleton(d, Pm, sa, (240, 170, 40), 2)
        for name, j in (res.get("joints") or {}).items():
            r, jj, e, _ = JOINTS[name]
            x, y = o_a["pts"][jj, :2] * sa
            col = C.VERDICT_RGB[j["verdict"]]
            d.ellipse([x - 9, y - 9, x + 9, y + 9], outline=col, width=4)
    lines = list(res.get("reasons", []))
    J = res.get("joints") or {}
    if J:
        lines.append("angle differences: " + ", ".join(f"{k.replace('_', ' ')} {v['angle_difference_deg']['value']}"
                                                       for k, v in J.items()))
    return C.banner(out, res["verdict"], lines, title)
