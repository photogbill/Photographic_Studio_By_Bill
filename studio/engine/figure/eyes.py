"""The eyes of a figure: found, measured, aligned, and their colour changed (BUILD_PLAN_FIGURE section 2).

An eye is the parts whose mesh is named for it (Eye_L, eye.R, EyeRight ...): usually an eyeball, an iris ball and a
clear cornea. For each eye:

  * its **centre** is a sphere fitted to its points (the cornea's bulge left out by a second, closer fit);
  * its **gaze** runs from the centre through the cornea (the part named cornea, else the points that bulge out of
    the sphere, else the figure's front);
  * its joint is the eye bone whose points they are (it moves with the eye).

Steps (the same edit list as every tool; points only move, so the eye bones, the pupil shapes and the pictures stay
valid):
    {"tool": "eyes", "place": {"which": "both|left|right"},
     "numbers": {"mode": "align", "converge": metres (0 = straight ahead), "level": true, "centre": true}}
                 align: each eye moved right behind the middle of its own eye opening (the lids' rim; "centre_in":
                 "opening", the default) and turned to look straight ahead (or at a point that far in front), so
                 the iris sits centred in the opening; with no opening (or "centre_in": "body"): level puts both at
                 the same height and depth, centre at the same distance from the body's middle
    {"tool": "eyes", "place": {"which": ...}, "numbers": {"mode": "turn", "left": degrees, "up": degrees}}
    {"tool": "eyes", "place": {"which": ...}, "numbers": {"mode": "move", "left": m, "up": m, "forward": m}}
    {"tool": "eye_colour", "place": {"which": "both|left|right"},
     "numbers": {"preset": "blue|green|hazel|grey|amber|brown|violet|custom", "hue", "sat", "light", "amount": 0..1}}

Turning is about the eye's own centre, so the eye stays in its socket; moving moves the eye bone with it. The
colour is changed in a copy of the iris picture (skin.py's texels): lightness detail kept, hue and colour strength
set to the preset's (the same presets as the photo Eyes tool), the pupil left dark. Two eyes that share one iris
picture take one colour (said in the result). No Qt here.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

from . import regions as RG
from . import tools as TL

METHODS = {
    "eyes": ("Eyes that do not look the same way or sit at different heights: Align turns each eye about its own "
             "centre to look straight ahead (or at a near point), and can level and centre them.",
             "Turns and moves the eyeballs only; eyelids that were shaped round a wrong eye still need the brush. A "
             "turn of more than a few degrees shows the white differently from the maker's picture."),
    "eye_colour": ("A new eye colour that keeps the iris's own pattern: the presets match the photo Eyes tool.",
                   "Changes the iris picture; two eyes that share one picture cannot take two colours. Very dark "
                   "irises carry little pattern to keep."),
}
COLOURS = {"blue": (245.0, 0.20, 0.62), "green": (150.0, 0.16, 0.55), "hazel": (85.0, 0.15, 0.50),
           "grey": (235.0, 0.04, 0.62), "amber": (75.0, 0.24, 0.55), "brown": (55.0, 0.15, 0.38),
           "violet": (300.0, 0.17, 0.55)}
NOT_EYE = ("lash", "brow", "occlusion", "lid", "socket", "blend", "lacrimal", "shadow")


@dataclass
class Eye:
    side: str  # noqa                     # "l" | "r"
    parts: list                   # Figure.parts indices
    points: np.ndarray            # point indices
    centre: np.ndarray
    radius: float
    gaze: np.ndarray              # unit
    joints: list                  # Figure.joints indices of the eye's bones
    cornea_parts: list
    how: str                      # how the gaze was found: cornea | bulge | front


def _fit_sphere(P: np.ndarray):
    A = np.c_[2 * P, np.ones(len(P))]
    b = (P * P).sum(1)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = x[:3]
    return c, float(math.sqrt(max(x[3] + c @ c, 1e-12)))


def find(st: "TL.State") -> list:
    """The figure's eyes (none when no part is named for an eye)."""
    fig = st.fig
    groups: dict = {}
    for k, p in enumerate(fig.parts):
        n = p.mesh_name.lower()
        if "eye" not in n or any(w in n for w in NOT_EYE):
            continue
        side = RG.side_of(p.mesh_name)
        if side is None:
            continue
        groups.setdefault(side, []).append(k)
    front = st.regions().front
    out = []
    for side, parts in sorted(groups.items()):
        idx = np.concatenate([np.arange(fig.parts[k].start, fig.parts[k].stop) for k in parts])
        mats = fig.materials()
        cornea = [k for k in parts if "cornea" in fig.parts[k].mesh_name.lower() or any(
            "cornea" in str(mats[m].get("name", "")).lower() for m in np.unique(fig.tri_material[fig.tri_part == k])
            if m >= 0)]
        body = np.concatenate([np.arange(fig.parts[k].start, fig.parts[k].stop) for k in parts if k not in cornea]) \
            if len(cornea) < len(parts) else idx
        P = st.X[body]
        c, r = _fit_sphere(P)
        d = np.linalg.norm(P - c, axis=1)
        keep = d < np.median(d) * 1.03                    # leave out anything that bulges (a cornea on one mesh)
        if keep.sum() > 20:
            c, r = _fit_sphere(P[keep])
        how = "front"
        g = np.array([0.0, 0.0, float(front)])
        cornea_g = None
        if cornea:
            cp = np.concatenate([st.X[fig.parts[k].start:fig.parts[k].stop] for k in cornea])
            cc = _fit_sphere(cp)[0] if len(cp) >= 10 else cp.mean(0)     # its own middle (seams double some points)
            if np.linalg.norm(cc - cp.mean(0)) > 2 * r:
                cc = cp.mean(0)
            v = cc - c
            if np.linalg.norm(v) > 0.2 * r:
                g, how = v / np.linalg.norm(v), "cornea"
                cornea_g = g
        painted = _painted_gaze(st, parts, c, g)
        if painted is not None:                           # what one sees: the pupil painted on the eyeball
            g, how = painted, "painted iris"
        if how == "front":
            Pa = st.X[idx]
            bulge = np.linalg.norm(Pa - c, axis=1) > 1.04 * r
            if bulge.sum() >= 6:
                v = Pa[bulge].mean(0) - c
                g, how = v / np.linalg.norm(v), "bulge"
        # the eye's bones: the joints that most of its points hang on
        J, W = fig.J[idx], fig.W[idx]
        counts: dict = {}
        for col in range(J.shape[1]):
            for j, w in zip(J[:, col], W[:, col]):
                if w > 0.5:
                    counts[int(j)] = counts.get(int(j), 0) + 1
        joints = [j for j, n in counts.items() if n > 0.5 * len(idx) and "eye" in fig.joints[j].name.lower()]
        e = Eye(side, parts, idx, c, r, g, joints, cornea, how)
        e.cornea_off_deg = (math.degrees(math.acos(max(-1.0, min(1.0, float(g @ cornea_g)))))
                            if cornea_g is not None and how == "painted iris" else None)
        out.append(e)
    return out


def _pupil_uv(pic: np.ndarray):
    """The pupil painted in an iris picture, as (u, v): the largest dark blob that does not touch the picture's
    edge (the corners of an iris card are often dark too). None when there is none."""
    from scipy import ndimage
    L = pic[..., :3].astype(float) @ np.array([0.2126, 0.7152, 0.0722]) / 255.0
    dark = L < max(0.06, 0.12 * float(np.percentile(L, 95)))
    lab, n = ndimage.label(dark)
    if n == 0:
        return None
    edge = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]]).tolist())
    sizes = ndimage.sum(dark, lab, range(1, n + 1))
    best, bs = None, 0
    for i, sz in enumerate(sizes, 1):
        if i in edge or sz < 0.0005 * dark.size:
            continue
        if sz > bs:
            best, bs = i, sz
    if best is None:
        return None
    yy, xx = np.nonzero(lab == best)
    h, w = L.shape
    return (float(xx.mean()) + 0.5) / w, (float(yy.mean()) + 0.5) / h, math.sqrt(bs / math.pi) / max(w, h)


def _painted_gaze(st, parts, c, ref):
    """Where the painted pupil is on the eyeball: the picture's pupil found (_pupil_uv), then the point of the
    eyeball's surface that carries it, on the side facing ``ref`` (a picture projected flat onto a ball shows on its
    back too). The gaze runs from the centre through it. None when no part has a pupil in its picture."""
    fig = st.fig
    for k in parts:
        tri = np.nonzero(fig.tri_part == k)[0]
        tm = np.unique(fig.tri_material[tri])
        imgs = [fig.base_colour_image(int(m)) for m in tm if m >= 0]
        imgs = [i for i in imgs if i is not None]
        if not imgs:
            continue
        try:
            uvp = _pupil_uv(fig.image_array(imgs[0]))
        except Exception:                                 # noqa: BLE001  (an unreadable picture: no painted gaze)
            uvp = None
        if uvp is None:
            continue
        uvp, rad = np.asarray(uvp[:2]), uvp[2]
        T = fig.T[tri]
        U = np.mod(fig.UV[T], 1.0)
        a, b, cc = U[:, 0], U[:, 1], U[:, 2]
        v0, v1, v2 = b - a, cc - a, uvp - a
        den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
        ok = np.abs(den) > 1e-14
        den = np.where(ok, den, 1.0)
        l1 = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
        l2 = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
        inside = ok & (l1 >= -1e-6) & (l2 >= -1e-6) & (l1 + l2 <= 1 + 1e-6)
        if not inside.any():
            # the pupil over a hole in the ball (a pupil of its own, or a cornea over an opening): the middle of the
            # ring of points round the hole, on the side facing ref
            p = fig.parts[k]
            used = np.unique(T.ravel())
            du = np.linalg.norm(np.mod(fig.UV[used], 1.0) - uvp, axis=1)
            ring = used[du < max(2.0 * rad, float(np.sort(du)[min(5, len(du) - 1)]) * 1.5)]
            if not len(ring):
                continue
            dirs = st.X[ring] - c
            dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)
            front = dirs @ ref > 0
            if not front.any():
                continue
            m = (st.X[ring][front]).mean(0) - c
            del p
            return m / max(np.linalg.norm(m), 1e-12)
        P = st.X[T[inside]]
        w1, w2 = l1[inside], l2[inside]
        pts = P[:, 0] * (1 - w1 - w2)[:, None] + P[:, 1] * w1[:, None] + P[:, 2] * w2[:, None]
        dirs = pts - c
        dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)
        return dirs[int(np.argmax(dirs @ ref))]
    return None


def opening(st, e: Eye, size: int = 96):
    """The middle of the eye's opening as a viewer sees it: the figure drawn from the front in a small window round
    the eye (solid materials only: no lashes, cornea or shadow cards), and the middle of the eyeball that shows
    between the lids. Works for any head, open rims or closed ones. None when too little of the eye shows."""
    from ..scan import raster as RA
    from .skin import _solid
    fig = st.fig
    f = st.regions().front
    half = 2.2 * e.radius
    c = e.centre
    tri_ok = _solid(fig).copy()                           # the shared mask itself must not be narrowed
    near = np.zeros(fig.N, bool)
    near[np.nonzero(np.abs(st.X[:, 0] - c[0]) < half * 1.5)[0]] = True
    near &= np.abs(st.X[:, 1] - c[1]) < half * 1.5
    tri_ok &= near[fig.T].any(1)
    T = fig.T[tri_ok]
    if not len(T):
        return None
    k = size / (2 * half)
    P = np.c_[(st.X[:, 0] - c[0]) * k * f + size / 2, (c[1] - st.X[:, 1]) * k + size / 2]
    z = -f * st.X[:, 2]                                   # nearer the viewer in front = smaller
    face, _, _ = RA.rasterize(P, z, T, size, size)
    eye_tri = np.isin(fig.tri_part[tri_ok], e.parts)
    seen = (face >= 0)
    seen[seen] = eye_tri[face[seen]]
    if seen.sum() < 0.02 * size * size:
        return None
    yy, xx = np.nonzero(seen)
    ox = c[0] + (xx.mean() + 0.5 - size / 2) / k * f
    oy = c[1] - (yy.mean() + 0.5 - size / 2) / k
    return np.array([ox, oy, c[2]])


def part_fronts(st, e: Eye) -> dict:
    """Each part of an eye with the way it faces: an iris ball by its painted pupil, a cornea by its own middle, a
    shell with an opening (a sclera open at the front) by the middle of the opening; a part with nothing to tell
    faces the way the eye does. A maker can place these apart (an iris ball turned inside its shell): aligning each
    part by its own front brings them together again."""
    fig = st.fig
    out = {}
    for k in e.parts:
        p = fig.parts[k]
        P = st.X[p.start:p.stop]
        g = None
        if k in e.cornea_parts:
            cc = _fit_sphere(P)[0] if len(P) >= 10 else P.mean(0)
            v = cc - e.centre
            if np.linalg.norm(v) > 0.2 * e.radius:
                g = v / np.linalg.norm(v)
        if g is None:
            g = _painted_gaze(st, [k], e.centre, e.gaze)
        if g is None:
            # the part's own open edges (its opening's rim can lie right on another part's points, which the weld
            # would close)
            T = fig.T[fig.tri_part == k] - p.start
            key = np.ascontiguousarray(st.X[p.start:p.stop].astype(np.float32)).view(np.dtype((np.void, 12))).ravel()
            _, wl = np.unique(key, return_inverse=True)   # welded within this part only (its picture seams closed)
            Tw = wl[T]
            ed = np.sort(np.r_[Tw[:, [0, 1]], Tw[:, [1, 2]], Tw[:, [2, 0]]], 1)
            u, cnt = np.unique(ed, axis=0, return_counts=True)
            open_w = np.zeros(wl.max() + 1, bool)
            open_w[u[cnt == 1].ravel()] = True
            rim = open_w[wl]
            if rim.sum() >= 6:
                v = P[rim].mean(0) - e.centre
                if np.linalg.norm(v) > 0.3 * e.radius and v @ e.gaze > 0:
                    g = v / np.linalg.norm(v)
        out[k] = g if g is not None else e.gaze
    return out


def report(st: "TL.State") -> dict:
    """How the eyes sit: each gaze against straight ahead, and the two against each other (degrees, metres)."""
    eyes = find(st)
    regs = st.regions()
    f = regs.front
    out = {"eyes": [], "notes": []}
    if not eyes:
        out["notes"].append("No eye was found (no part named for a left or right eye).")
        return out
    for e in eyes:
        g = e.gaze
        yaw = math.degrees(math.atan2(g[0] * f, g[2] * f))        # + to the figure's left
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, g[1]))))
        inward = yaw if e.side == "r" else -yaw                      # + towards the nose
        out["eyes"].append({"side": "left" if e.side == "l" else "right", "centre": [round(float(x), 4)
                            for x in e.centre], "radius_m": round(e.radius, 4), "gaze_found_by": e.how,
                            "turned_in_deg": round(inward, 1), "up_deg": round(pitch, 1),
                            "joints": [st.fig.joints[j].name for j in e.joints]})
        o = opening(st, e)
        if o is not None:                                 # where the iris is in the opening, seen from the front
            iris = e.centre + e.gaze * e.radius
            off = (iris - o) - ((iris - o) @ np.array([0.0, 0.0, 1.0])) * np.array([0.0, 0.0, 1.0])
            out["eyes"][-1]["iris_off_opening_mm"] = [round(1000 * float(off[0]) * f, 1), round(1000 * float(off[1]), 1)]
            if np.linalg.norm(off) > 0.0015:
                out["notes"].append(f"The {'left' if e.side == 'l' else 'right'} iris sits "
                                    f"{1000 * np.linalg.norm(off):.1f} mm off the middle of its eye opening: Align "
                                    f"centres it.")
        if getattr(e, "cornea_off_deg", None) is not None and e.cornea_off_deg > 3:
            out["notes"].append(f"The {'left' if e.side == 'l' else 'right'} eye's clear cornea sits "
                                f"{e.cornea_off_deg:.0f} degrees off its painted iris (the maker placed them apart); "
                                f"the painted iris is what is aligned.")
    if len(eyes) == 2:
        L = next(e for e in eyes if e.side == "l")
        R = next(e for e in eyes if e.side == "r")
        dy = float(L.centre[1] - R.centre[1])
        dz = float(f * (L.centre[2] - R.centre[2]))
        mid = 0.5 * float(L.centre[0] + R.centre[0])
        out["height_difference_m"] = round(dy, 4)
        out["depth_difference_m"] = round(dz, 4)
        out["off_centre_m"] = round(mid - regs.centre_x, 4)
        out["between_eyes_m"] = round(float(np.linalg.norm(L.centre - R.centre)), 4)
        a = [x["turned_in_deg"] for x in out["eyes"]]
        u = [x["up_deg"] for x in out["eyes"]]
        msgs = []
        if max(abs(a[0]), abs(a[1])) > 2.0 or abs(u[0] - u[1]) > 2.0:
            msgs.append(f"The eyes do not look the same way (turned in {a[0]:+.1f} and {a[1]:+.1f} degrees, up "
                        f"{u[0]:+.1f} and {u[1]:+.1f}): Align turns both to look straight ahead.")
        if abs(dy) > 0.0015:
            msgs.append(f"One eye sits {1000 * abs(dy):.1f} mm higher than the other: Align with level evens them.")
        if abs(dz) > 0.0015:
            msgs.append(f"One eye sits {1000 * abs(dz):.1f} mm further forward: Align with level evens them.")
        out["notes"] += msgs or ["The eyes look the same way and sit level."]
    return out


def _which(st, place) -> list:
    w = str((place or {}).get("which", "both")).lower()
    if w not in ("both", "left", "right"):
        raise ValueError("which: both, left or right")
    eyes = find(st)
    if not eyes:
        raise ValueError("this figure has no part named for an eye (Eye_L, eye.R, EyeRight ...)")
    return [e for e in eyes if w == "both" or e.side == w[0]]


def _rot(axis, ang):
    axis = np.asarray(axis, float)
    axis = axis / max(np.linalg.norm(axis), 1e-12)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def _between(a, b):
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    s, c = np.linalg.norm(v), float(a @ b)
    if s < 1e-12:
        return np.eye(3)
    return _rot(v, math.atan2(s, c))


def _apply(st, e: Eye, Rm: np.ndarray, t: np.ndarray, per_part: dict | None = None) -> int:
    """Turn an eye by Rm about its centre and move it by t: its points, its pupil shapes, its bones.
    ``per_part``: {part: its own turn} for parts that turn differently (each brought to its own front)."""
    fig = st.fig
    rot_of = np.full(len(st.X), -1)
    mats = [Rm]
    for k in e.parts:
        p = fig.parts[k]
        Rk = (per_part or {}).get(k, Rm)
        mats.append(Rk)
        rot_of[p.start:p.stop] = len(mats) - 1
    R3 = np.array(mats)
    c = e.centre.copy()

    def fld(P, idx):
        D = np.zeros_like(P)
        r = rot_of[idx]
        m = r >= 0
        if m.any():
            Q = P[m] - c
            D[m] = np.einsum("nij,nj->ni", R3[r[m]], Q) + c + t - P[m]
        return D
    n = TL._apply_field(st, fld, None, 0.0)
    jp = st.joint_pos()
    for j in e.joints:
        st.joint_off[j] += t + (Rm @ (jp[j] - c) + c - jp[j])
    return n


def eyes(st: "TL.State", step: dict) -> dict:
    n = step.get("numbers") or {}
    mode = str(n.get("mode", "align")).lower()
    sel = _which(st, step.get("place"))
    regs = st.regions()
    f = regs.front
    fwd = np.array([0.0, 0.0, float(f)])
    left = np.array([float(f), 0.0, 0.0])
    up = np.array([0.0, 1.0, 0.0])
    did = []
    if mode == "align":
        conv = TL._f(n, "converge", 0.0, 0.0, 50.0)
        all_eyes = find(st)
        mid = np.mean([e.centre for e in all_eyes], 0)
        targets = {}
        if n.get("level", True) and len(all_eyes) == 2:
            y = float(np.mean([e.centre[1] for e in all_eyes]))
            z = float(np.mean([e.centre[2] for e in all_eyes]))
            half = 0.5 * abs(all_eyes[0].centre[0] - all_eyes[1].centre[0])
            cx = regs.centre_x if n.get("centre", True) else float(mid[0])
            for e in all_eyes:
                sx = 1.0 if (e.centre[0] - mid[0]) > 0 else -1.0
                targets[e.side] = np.array([cx + sx * half, y, z])
        in_opening = str(n.get("centre_in", "opening")).lower() == "opening"
        for e in sel:
            newc = targets.get(e.side, e.centre)
            o = opening(st, e) if in_opening else None
            if o is not None:                             # behind the middle of its own opening, at its depth
                newc = np.array([o[0], o[1], newc[2]])
            t = newc - e.centre
            if conv > 0:
                aim = np.array([regs.centre_x, newc[1], newc[2]]) + fwd * conv
                want = aim - newc
            else:
                want = fwd
            Rm = _between(e.gaze, want)
            ang = math.degrees(math.acos(max(-1.0, min(1.0, float(e.gaze @ (want / np.linalg.norm(want)))))))
            fronts = part_fronts(st, e)
            per = {k: _between(g, want) for k, g in fronts.items()}
            spread = max(math.degrees(math.acos(max(-1.0, min(1.0, float(g @ e.gaze))))) for g in fronts.values())
            _apply(st, e, Rm, t, per)
            d = {"side": e.side, "turned_deg": round(ang, 2), "moved_mm": round(1000 * float(np.linalg.norm(t)), 2)}
            if spread > 3:
                d["parts_brought_together_deg"] = round(spread, 1)
            did.append(d)
    elif mode == "turn":
        yaw = math.radians(TL._f(n, "left", 0.0, -45, 45))
        pitch = math.radians(TL._f(n, "up", 0.0, -45, 45))
        for e in sel:
            Rm = _rot(up, yaw) @ _rot(np.cross(e.gaze, up) if abs(e.gaze[1]) < 0.99 else left, pitch)
            _apply(st, e, Rm, np.zeros(3))
            did.append({"side": e.side, "left_deg": math.degrees(yaw), "up_deg": math.degrees(pitch)})
    elif mode == "move":
        t = (TL._f(n, "left", 0.0, -0.02, 0.02) * left + TL._f(n, "up", 0.0, -0.02, 0.02) * up
             + TL._f(n, "forward", 0.0, -0.02, 0.02) * fwd)
        for e in sel:
            tt = t.copy()
            if e.side == "r" and n.get("mirror", False):
                tt[0] = -tt[0]
            _apply(st, e, np.eye(3), tt)
            did.append({"side": e.side, "moved_mm": [round(1000 * float(x), 2) for x in tt]})
    else:
        raise ValueError("eyes mode: align, turn or move")
    st.invalidate()
    return {"mode": mode, "eyes": did, "after": report(st)}


# ====================================================================================================== colour
_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]])


def _lab(lin):
    return np.cbrt(np.maximum(lin @ _M1.T, 0)) @ _M2.T


def _from_lab(lab):
    l3 = (lab @ np.linalg.inv(_M2).T) ** 3
    return np.clip(l3 @ np.linalg.inv(_M1).T, 0, 1)


def eye_colour(st: "TL.State", step: dict) -> dict:
    from . import skin as SK
    n = step.get("numbers") or {}
    preset = str(n.get("preset", "blue")).lower()
    if preset == "custom":
        h, s, lt = (TL._f(n, "hue", 245.0, 0, 360), TL._f(n, "sat", 0.18, 0, 0.4), TL._f(n, "light", 0.55, 0.15, 0.95))
    elif preset in COLOURS:
        h, s, lt = COLOURS[preset]
    else:
        raise ValueError(f"preset: {', '.join(COLOURS)} or custom")
    amt = TL._f(n, "amount", 1.0, 0.0, 1.0)
    sel = _which(st, step.get("place"))
    fig = st.fig
    out = {"preset": preset, "eyes": [], "notes": []}
    done_images: dict = {}
    for e in sel:
        tris = np.nonzero(np.isin(fig.tri_part, e.parts))[0]
        tx = SK.Texels(st, tris)
        if not len(tx):
            out["notes"].append(f"the {'left' if e.side == 'l' else 'right'} eye has no picture to colour")
            continue
        v = tx.pos - e.centre
        ang = np.arccos(np.clip((v @ e.gaze) / np.maximum(np.linalg.norm(v, axis=1), 1e-12), -1, 1))
        # the iris: round the gaze, as wide as the cornea (else 0.55 rad), fading at its rim
        r_iris = 0.55
        if e.cornea_parts:
            cp = np.concatenate([st.X[fig.parts[k].start:fig.parts[k].stop] for k in e.cornea_parts])
            rc = float(np.percentile(np.linalg.norm((cp - e.centre) - np.outer((cp - e.centre) @ e.gaze, e.gaze),
                                                    axis=1), 90))
            r_iris = math.asin(min(0.95, rc / max(e.radius, 1e-9)))
        col = tx.colours()
        lab = _lab(col)
        rim = 1.0 - TL._smoothstep((ang - 0.9 * r_iris) / (0.2 * r_iris))
        inside = rim > 0.05
        if inside.sum() < 10:
            out["notes"].append("no iris found round the gaze")
            continue
        Lmed = float(np.median(lab[inside, 0]))
        pupil = TL._smoothstep((lab[:, 0] - 0.45 * Lmed) / (0.25 * Lmed))           # 0 in the dark pupil
        w = rim * pupil * amt
        key = tuple(sorted(set(tx.img[inside].tolist())))
        if key in done_images:
            out["notes"].append("both eyes share one iris picture: one colour for both")
            continue
        done_images[key] = e.side
        L = lab[:, 0] * (lt / max(Lmed, 1e-3)) ** 0.7                                   # towards the preset, detail kept
        hue0 = np.degrees(np.arctan2(lab[:, 2], lab[:, 1]))
        dev = ((hue0 - np.degrees(np.arctan2(np.median(lab[inside, 2]), np.median(lab[inside, 1]))) + 180) % 360) - 180
        hh = np.radians(h + 0.35 * np.clip(dev, -40, 40))
        C = s * L
        new = np.c_[L, C * np.cos(hh), C * np.sin(hh)]
        lab2 = lab * (1 - w[:, None]) + new * w[:, None]
        wrote = tx.write(w > 1e-3, _from_lab(lab2)[w > 1e-3].astype(np.float32))
        out["eyes"].append({"side": e.side, "texels": int(wrote), "iris_angle_deg": round(math.degrees(r_iris), 1)})
    return out


HANDLERS = {"eyes": eyes, "eye_colour": eye_colour}
