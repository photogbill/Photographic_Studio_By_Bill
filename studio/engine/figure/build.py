"""Strong sculpting of a body's build (BUILD_PLAN_MEND.md M9 ``symmetry``, M10 ``mass``, M11 ``fit_outline``).
Points only move; the pictures are untouched.

* ``symmetry``: each point and the mirror of its partner across the body's middle plane (x = the hips joint's x, the
  figure's own) are moved toward their average, by ``amount`` 0..1, region by region or all. Partners are found on
  the welded surface (the nearest point to the mirrored place, within ``reach``); a point on the middle line is its
  own partner. The joints stay.
* ``mass``: a region heavier or leaner along its own surface normals, in centimetres, fading smoothly into its
  neighbours (the rig's own weights) and to nothing at the joints at its ends, so the joints' outline is kept.
* ``fit_outline``: the figure's front outline drawn to a picture's: the picture (a photograph or drawing of the
  character found by the body finder, or a black-and-white outline) is scaled to the figure's height by its crown
  and its feet; row by row the outline's left and right edges (the run of the person holding the body's middle, or
  for the legs the runs either side of it) are read in the picture and in the figure's own front view drawn the same
  way, and the figure's points are scaled about its middle line by a smooth field so its edges meet the picture's.
  ``protect`` (head and hands by default; the arms always, since they do not lie in the rows' body runs), ``strength``
  0..1, at most ``most_cm`` per point. With a ``side`` picture the front and back are fitted the same way.

Reading taken (BUILD_PLAN_MEND.md Status): the plan names an as-rigid-as-possible field for M11; this build uses a
smooth row-by-row scale field (smoothed over 4 cm of height), which keeps the surface's own detail as well for the
widths a build changes; ARAP is left for a later build.

No Qt here.
"""
from __future__ import annotations

import numpy as np

from . import regions as RG
from . import tools as TL

METHODS = {
    "symmetry": ("A lopsided body from a generator (one shoulder higher, one leg thicker): each side brought toward "
                 "the mirror of the other by an amount, region by region or all.",
                 "Evens what is meant to be uneven too (a parting, a pose with one hip out); the joints stay where "
                 "they are, so a rig that is itself lopsided keeps its lean."),
    "mass": ("A region heavier or leaner by centimetres (thighs, arms, belly, chest made to the character), fading "
             "into its neighbours with the joints' outline kept.",
             "Moves along the surface's own normals, so it swells evenly: a belly that should hang or a chest that "
             "should lift needs grab as well. Regions given mass one after another leave a slimmer line where they "
             "meet (each fades to nothing at its joints): for the whole torso, fit_outline or one region."),
    "fit_outline": ("A body whose build is plainly not the character's: its front (and side) outline drawn to the "
                    "character's picture, row by row, head and hands kept.",
                    "Fits the outline it sees: loose clothes in the picture make the body as wide as the coat, and hair "
                    "is not judged; the arms are not fitted (pose_match and turn set them); the legs are widened about the body's "
                    "middle line, so their inner edges move with the outer ones; with a front picture alone, the "
                    "body's depth (front to back) is not changed."),
}


def _welded(st):
    P = np.zeros((st.fig.U, 3))
    P[st.fig.weld] = st.X
    return P


def _used(fig):
    u = np.zeros(fig.U, bool)
    u[fig.TU.ravel()] = True
    return u


def _region_weight(st, place, default_all=True) -> np.ndarray:
    regs = st.regions()
    if place.get("region"):
        w = np.zeros(len(st.X))
        for r in RG.resolve(place["region"], regs):
            w = np.maximum(w, regs.weight(r))
        return w
    return np.ones(len(st.X)) if default_all else np.zeros(len(st.X))


# ====================================================================================================== symmetry
def symmetry(st, step: dict) -> dict:
    from scipy.spatial import cKDTree
    fig = st.fig
    n = step.get("numbers") or {}
    place = step.get("place") or {}
    amount = TL._f(n, "amount", 1.0, 0.0, 1.0)
    reach = TL._f(n, "reach_cm", 3.0, 0.2, 20.0) / 100.0
    regs = st.regions()
    cx = float(n["middle_x"]) if "middle_x" in n else regs.centre_x
    w = _region_weight(st, place)
    if place.get("region"):                               # the mirror region goes with it
        for r in RG.resolve(place["region"], regs):
            m = RG.MIRROR.get(r)
            if m:
                w = np.maximum(w, regs.weight(m))
    P = _welded(st)
    used = _used(fig)
    ids = np.nonzero(used)[0]
    wu = np.zeros(fig.U)
    np.maximum.at(wu, fig.weld, w)
    mir = P[ids].copy()
    mir[:, 0] = 2 * cx - mir[:, 0]
    d, j = cKDTree(P[ids]).query(mir, distance_upper_bound=reach)
    ok = np.isfinite(d)
    q = ids[np.where(ok, j, 0)]
    target = P[ids].copy()
    mq = P[q].copy()
    mq[:, 0] = 2 * cx - mq[:, 0]
    target[ok] = 0.5 * (P[ids[ok]] + mq[ok])
    D = np.zeros((fig.U, 3))
    D[ids] = (target - P[ids]) * (amount * wu[ids])[:, None]
    before = float(np.percentile(d[ok], 98)) if ok.any() else None
    Dp = D[fig.weld]
    st.X += Dp
    P2 = _welded(st)
    mir2 = P2[ids].copy()
    mir2[:, 0] = 2 * cx - mir2[:, 0]
    d2, _ = cKDTree(P2[ids]).query(mir2, distance_upper_bound=reach)
    ok2 = np.isfinite(d2)
    return {"moved_points": int((np.linalg.norm(Dp, axis=1) > 0).sum()), "paired_share": round(float(ok.mean()), 3),
            "middle_x": round(cx, 4), "mirror_gap_before_mm": round(1000 * before, 2) if before is not None else None,
            "mirror_gap_after_mm": round(1000 * float(np.percentile(d2[ok2], 98)), 2) if ok2.any() else None,
            "gap_is": "the 98th percentile of each point's distance from its mirror's nearest point",
            "most_mm": round(1000 * float(np.linalg.norm(Dp, axis=1).max()), 2), "how": "measured"}


# ====================================================================================================== mass
def mass(st, step: dict) -> dict:
    from .glb import smooth_normals
    fig = st.fig
    n = step.get("numbers") or {}
    place = step.get("place") or {}
    cm = TL._f(n, "cm", 0.0, -10.0, 10.0)
    if not place.get("region"):
        raise ValueError("mass: give a region (upper_leg_l, thighs, lower_arm_r, waist, chest ...)")
    regs = st.regions()
    names = RG.resolve(place["region"], regs)
    if n.get("symmetry"):
        names += [RG.MIRROR[r] for r in names if r in RG.MIRROR and RG.MIRROR[r] not in names]
    w = np.zeros(len(st.X))
    for r in names:
        g = regs.weight(r).astype(np.float64)
        ax = regs.axes.get(r)
        if ax is not None and ax.end_joint >= 0:            # fade to nothing at both joints: their outline is kept
            t, _, _ = RG.along(ax, st.X)
            g = g * TL._smoothstep(t / 0.2) * TL._smoothstep((1.0 - t) / 0.2)
        elif ax is not None:
            t, _, _ = RG.along(ax, st.X)
            g = g * TL._smoothstep(t / 0.2)
        w = np.maximum(w, g)
    Nu = smooth_normals(st.X, fig.weld, fig.U, fig.TU)[fig.weld]
    D = (cm / 100.0) * w[:, None] * Nu
    st.X += D
    return {"regions": names, "cm": cm, "moved_points": int((w > 1e-4).sum()),
            "most_mm": round(1000 * float(np.linalg.norm(D, axis=1).max()), 2), "how": "measured"}


# ====================================================================================================== fit_outline
def _runs_edges(row: np.ndarray, mid: int):
    """The person's outline on one row: (left, right) of the run holding the middle, or of the runs either side of it
    (the legs)."""
    xs = np.nonzero(row)[0]
    if not len(xs):
        return None
    br = np.nonzero(np.diff(xs) > 1)[0]
    starts = np.r_[xs[0], xs[br + 1]]
    ends = np.r_[xs[br], xs[-1]]
    hold = np.nonzero((starts <= mid) & (ends >= mid))[0]
    if len(hold):
        k = hold[0]
        return float(starts[k]), float(ends[k])
    left = np.nonzero(ends < mid)[0]
    right = np.nonzero(starts > mid)[0]
    if not len(left) or not len(right):
        return None
    return float(starts[left[-1]]), float(ends[right[0]])


def _outline_of_mask(mask: np.ndarray, bottom: int, top: int, mid: int, heights: np.ndarray) -> np.ndarray:
    """(left, right) at each height (0 = feet, 1 = crown) in the mask's pixels, nan where not read."""
    out = np.full((len(heights), 2), np.nan)
    for i, hgt in enumerate(heights):
        y = int(round(bottom - hgt * (bottom - top)))
        if 0 <= y < mask.shape[0]:
            e = _runs_edges(mask[y], mid)
            if e is not None:
                out[i] = e
    return out


def _figure_mask(st, axis: int, px_per_m: float, keep: np.ndarray):
    """The figure's own outline from the front (axis 0: x across) or the side (axis 2: z across), drawn
    orthographically: (mask, bottom row, top row, middle column, metres of the first column, px per m)."""
    from ..scan import raster as RA
    fig = st.fig
    X = st.X
    tri = fig.T[keep[fig.T].all(1)]
    lo, hi = X[np.unique(tri)].min(0), X[np.unique(tri)].max(0)
    W = int((hi[axis] - lo[axis]) * px_per_m) + 9
    H = int((hi[1] - lo[1]) * px_per_m) + 9
    P = np.c_[(X[:, axis] - lo[axis]) * px_per_m + 4, (hi[1] - X[:, 1]) * px_per_m + 4]
    face, _, _ = RA.rasterize(P, np.zeros(len(P)), tri, H, W)
    return face >= 0, int(round((hi[1] - lo[1]) * px_per_m + 4)), 4, lo[axis], lo[1], hi[1]


def _picture_mask(path: str):
    """A picture's person outline: a black-and-white outline as it is, else the body finder's. (mask, bottom, top,
    middle column)."""
    from PIL import Image
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGBA"))
    rgb = a[..., :3].astype(np.float32)
    two_tone = len(np.unique(rgb.reshape(-1, 3)[:: max(1, rgb.size // 30000)], axis=0)) <= 4
    if two_tone or a[..., 3].min() < 250:
        mask = (a[..., 3] > 127) if a[..., 3].min() < 250 else (rgb.mean(2) > 127)
        how = "outline given"
        ys, xs = np.nonzero(mask)
        mid = int(np.median(xs))
        return mask, int(ys.max()), int(ys.min()), mid, how
    from ..check import common as C
    img = C.load(path)
    o = C.find_person(img)
    if not o.get("readable") and o.get("pts") is None:
        raise ValueError("fit_outline: the body finder could not read the picture (give a black-and-white outline)")
    mask = C.person_only(o)
    ys, xs = np.nonzero(mask)
    hips = o["pts"][[23, 24], 0].mean()
    # crown by the eye line rule when a face is found (hair above it is not the head), else the outline's top
    top = int(ys.min())
    if o.get("face") is not None:
        from ..local import faces as ff
        re_, le_ = ff.eye_centres(o["face"])
        eyes = 0.5 * (re_ + le_)
        top = int(round(eyes[1] - (o["face"][152][1] - eyes[1])))
    return mask, int(ys.max()), top, int(round(hips)), "found by the body finder"


def _own_middle(mask: np.ndarray, bottom: int, top: int, guess: int) -> int:
    """The outline's own middle: the mean of its left and right edges over the torso's rows (55 to 70 % of the
    height), starting from a guess (a joint can sit centimetres off the flesh's middle; read on a real body: 3 cm)."""
    mid = int(guess)
    for _ in range(3):
        e = _outline_of_mask(mask, bottom, top, mid, np.linspace(0.55, 0.70, 8))
        ok = np.isfinite(e).all(1)
        if not ok.any():
            break
        new = int(round(float(np.median(0.5 * (e[ok, 0] + e[ok, 1])))))
        if new == mid:
            break
        mid = new
    return mid


def fit_outline(st, step: dict) -> dict:
    from scipy.ndimage import gaussian_filter1d
    fig = st.fig
    n = step.get("numbers") or {}
    place = step.get("place") or {}
    k = TL._f(n, "strength", 1.0, 0.0, 1.0)
    most = TL._f(n, "most_cm", 4.0, 0.1, 20.0) / 100.0
    front = place.get("picture") or place.get("front") or n.get("picture")
    if not place.get("side") and n.get("side"):
        place = dict(place, side=n["side"])
    if not front:
        raise ValueError("fit_outline: give the character's front picture ('picture'), and a 'side' one if there is")
    regs = st.regions()
    protect = place.get("protect") or ["head", "hands"]
    free = np.ones(len(st.X))
    for r in list(protect) + ["arms", "shoulders"]:
        for nm in RG.resolve(r, regs):
            free -= regs.weight(nm)
    free = np.clip(free, 0.0, 1.0)
    used = np.zeros(fig.N, bool)
    used[fig.T.ravel()] = True
    out = {"protect": protect, "rows": 0}
    heights = np.linspace(0.02, 0.98, 97)
    y0, y1 = st.X[used, 1].min(), st.X[used, 1].max()
    Hm = y1 - y0
    for axis, pic in ((0, front), (2, place.get("side"))):
        if not pic:
            continue
        mask_p, bot_p, top_p, mid_p, how = _picture_mask(str(pic))
        px_per_m = (bot_p - top_p) / Hm
        mask_f, bot_f, top_f, lo_axis, _, _ = _figure_mask(st, axis, px_per_m, used)
        cx = regs.centre_x if axis == 0 else float(np.median(st.X[used, 2]))
        mid_f = int(round((cx - lo_axis) * px_per_m + 4))
        if axis == 0 and regs.front < 0:                   # drawn as seen from the front
            mask_f = mask_f[:, ::-1]
            mid_f = mask_f.shape[1] - 1 - mid_f
        mid_p = _own_middle(mask_p, bot_p, top_p, mid_p)
        mid_f2 = _own_middle(mask_f, bot_f, top_f, mid_f)
        if axis == 0:                                      # the figure's middle line in metres, as its outline has it
            off = (mid_f2 - mid_f) / px_per_m
            cx = cx + (off if regs.front > 0 else -off)
        else:
            cx = cx + (mid_f2 - mid_f) / px_per_m
        mid_f = mid_f2
        e_p = _outline_of_mask(mask_p, bot_p, top_p, mid_p, heights)
        e_f = _outline_of_mask(mask_f, bot_f, top_f, mid_f, heights)
        ok = np.isfinite(e_p).all(1) & np.isfinite(e_f).all(1)
        if ok.sum() < 10:
            raise ValueError("fit_outline: too few rows where both outlines were read")
        # each side's half-width about the middle line: picture over figure, as a scale per height
        hp_l, hp_r = mid_p - e_p[:, 0], e_p[:, 1] - mid_p
        hf_l, hf_r = mid_f - e_f[:, 0], e_f[:, 1] - mid_f
        sl = np.where(ok & (hf_l > 2), hp_l / np.maximum(hf_l, 1e-6), 1.0)
        sr = np.where(ok & (hf_r > 2), hp_r / np.maximum(hf_r, 1e-6), 1.0)
        sl, sr = np.clip(sl, 0.6, 1.6), np.clip(sr, 0.6, 1.6)
        sig = 0.04 / (Hm / len(heights))                   # smoothed over 4 cm of height
        sl = gaussian_filter1d(sl, sig, mode="nearest")
        sr = gaussian_filter1d(sr, sig, mode="nearest")
        hy = (st.X[:, 1] - y0) / Hm
        s_l = np.interp(hy, heights, sl)
        s_r = np.interp(hy, heights, sr)
        rel = st.X[:, axis] - cx
        # the picture's left on screen is the figure's right from the front (it faces the viewer): x below the
        # middle is the screen's left for a figure facing +z
        screen_left = rel * (regs.front if axis == 0 else 1) < 0
        s = np.where(screen_left, s_l, s_r)
        d = rel * (s - 1.0) * k * free
        d = np.clip(d, -most, most)
        st.X[:, axis] += d
        out["rows"] += int(ok.sum())
        key = "front" if axis == 0 else "side"
        out[key] = {"picture_outline": how, "scale_median_left": round(float(np.median(sl[ok])), 3),
                    "scale_median_right": round(float(np.median(sr[ok])), 3),
                    "most_cm": round(100 * float(np.abs(d).max()), 2), "how": "measured"}
    st.invalidate()
    return out


HANDLERS = {"symmetry": symmetry, "mass": mass, "fit_outline": fit_outline}
