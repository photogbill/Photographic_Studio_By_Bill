"""The shape tools (BUILD_PLAN_FIGURE 1.2): every one a plain function, figure in, numbers in, figure out.

Each tool works on an edit ``State`` (the figure's current points, face-shape deltas, joint moves and pictures) and
one ``step`` of the edit list:

    {"tool": "grab",    "place": {"at": [x, y, z]} | {"region": "neck", "side": "front"},
                        "numbers": {"move": [dx, dy, dz] | {"up": m, "forward": m, "left": m},
                                    "radius": m, "strength": 0..1, "soft": 0..1, "symmetry": true}}
    {"tool": "smooth" | "inflate",
                        "place": {"path": [[x, y, z], ...]} | {"at": ...} | {"region": ...},
                        "numbers": {"radius", "strength" (inflate: -1..1, below 0 deflates), "soft", "symmetry"}}
    {"tool": "length",  "place": {"region": "neck"}, "numbers": {"amount": -0.5..0.5 (a share: -0.15 = 15 % shorter),
                                                                 "symmetry": true}}
    {"tool": "width",   "place": {"region": "waist"}, "numbers": {"amount": -0.4..0.4, "which": "all|side|front",
                                                                 "symmetry": true}}

All places are in the figure's own world space, metres, +y up (glTF). Every tool is a **field in space** applied to
every point of every part, so doubled points (picture seams, a mesh split in parts) and separate meshes that meet
(head and body) move together without being welded, and clothes follow the body. The fields are capped and fade
smoothly, the way the photo body sculpting is (local/portrait.py): a grab moves at most 0.6 of its radius times its
soft edge, so the surface never folds.

Face shapes: for the field tools each shape's delta d becomes d + field(x + d) - field(x) (the shape is edited the
same way); smooth and inflate leave the deltas. Length moves joints (see glb._move_joints). Normals are made again
when the figure is written (glb.write).

No Qt here.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import regions as RG

SHAPE_TOOLS = ("grab", "smooth", "inflate", "length", "width")
FIELD_TOOLS = ("grab", "length", "width")

# rule 7: what each method is best for and weak at (shown in the view, listed by `figure info`)
METHODS = {
    "grab": ("Push and pull: drag a part of the surface where it should be (a shoulder line, a jaw, a hip).",
             "Moves everything within the radius, other limbs included when they are that close; big moves need "
             "several strokes (each is capped so the surface cannot fold)."),
    "smooth": ("Evening out lumps, steps and dents (blocky steps on a chest, a ridge left by the maker).",
               "Each mesh is smoothed on its own surface, so a gap between two meshes is not closed; strong "
               "smoothing flattens real detail (knuckles, lips)."),
    "inflate": ("Filling out or thinning a soft area along its own surface (cheeks, calves, a thin arm); below "
                "zero it deflates.",
                "Follows the surface's own direction, so it also swells what is close underneath (eyes behind a "
                "cheek); it changes volume, not proportion."),
    "length": ("Proportion along a bone: a neck too long, an arm too short, shoulders too wide (shorten the "
               "shoulders). The joints move with it, so the rig and every animation still fit.",
               "Stretches evenly along the bone; it cannot change one end more than the other. The head is "
               "lengthened from the head joint up."),
    "width": ("Proportion across a bone: a thick neck, a wide waist, narrow forearms; 'side' or 'front' for one "
              "direction only.",
              "Scales round the bone's line, so a region that is not round about its bone (a chest, the hips) "
              "changes shape as well as size; joints do not move."),
}


# ====================================================================================================== state
@dataclass
class State:
    """The figure as the edit list has left it so far."""
    fig: object
    X: np.ndarray
    joint_off: np.ndarray
    deltas: dict = field(default_factory=dict)       # morph target accessor -> (n, 3) world deltas
    images: dict = field(default_factory=dict)       # image index -> uint8 array (skin.py)
    steps: int = 0
    _regs: object = None

    def joint_pos(self) -> np.ndarray:
        if not self.fig.joints:
            return np.zeros((0, 3))
        return np.array([j.pos for j in self.fig.joints]) + self.joint_off

    def regions(self):
        if self._regs is None:
            self._regs = RG.find(self.fig, self.X, self.joint_pos())
        return self._regs

    def invalidate(self):
        self._regs = None


def new_state(fig) -> State:
    return State(fig, fig.X.copy(), np.zeros((len(fig.joints), 3)))


def target_deltas(st: State) -> dict:
    """Every face-shape delta in world space (read once, kept in the state as tools change them)."""
    from .glb import read_accessor
    fig = st.fig
    for p in fig.parts:
        L = p.to_world[:3, :3]
        for a in p.target_pos:
            if a not in st.deltas:
                st.deltas[a] = read_accessor(fig.doc, fig.bin, a) @ L.T
    return st.deltas


# ====================================================================================================== falloff
def falloff(t: np.ndarray, soft: float) -> np.ndarray:
    """1 inside the hard core, easing to 0 at the edge (t = distance / radius). ``soft`` 0..1: 1 eases from the
    centre ((1 - t^2)^2, the photo push), 0 is a hard ball with a thin eased rim."""
    soft = float(np.clip(soft, 0.05, 1.0))
    inner = 1.0 - soft
    u = np.clip((t - inner) / soft, 0.0, 1.0)
    return np.where(t >= 1.0, 0.0, (1.0 - u * u) ** 2)


def _smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _numbers(step: dict) -> dict:
    n = dict(step.get("numbers") or {})
    return n


def _f(n: dict, key: str, default: float, lo: float, hi: float) -> float:
    try:
        v = float(n.get(key, default))
    except (TypeError, ValueError):
        raise ValueError(f"{key} is a number (got {n.get(key)!r})") from None
    if not np.isfinite(v):
        raise ValueError(f"{key} is a number")
    return float(np.clip(v, lo, hi))


# ====================================================================================================== places
def resolve_point(st: State, place: dict) -> np.ndarray:
    """A place as given -> a point on the figure. ``at``: a point (snapped to the nearest point of the figure);
    ``region`` (+ ``side``: front, back, left, right, top, bottom; default front): the surface point of that region
    farthest that way from its axis, at its middle."""
    fig = st.fig
    if place.get("at") is not None:
        p = np.asarray(place["at"], float).reshape(3)
        return st.X[_nearest(st, p)]
    if place.get("region"):
        regs = st.regions()
        names = RG.resolve(place["region"], regs)
        r = names[0]
        w = regs.weight(r)
        sel = w > 0.5 * float(w.max()) if w.max() > 0 else w > 0
        if not sel.any():
            raise ValueError(f"the region {r} has no points on this figure")
        P = st.X[sel]
        side = str(place.get("side", "front")).lower()
        f = regs.front
        dirs = {"front": (0, 0, f), "back": (0, 0, -f), "left": (f, 0, 0), "right": (-f, 0, 0), "top": (0, 1, 0),
                "bottom": (0, -1, 0), "up": (0, 1, 0), "down": (0, -1, 0)}
        if side not in dirs:
            raise ValueError(f"side: one of {', '.join(dirs)}")
        d = np.asarray(dirs[side], float)
        ax = regs.axes.get(r)
        mid = 0.5 * (ax.start + ax.end) if ax is not None else P.mean(0)
        if side in ("front", "back", "left", "right") and ax is not None:
            t, _, _ = RG.along(ax, P)
            band = (t > 0.3) & (t < 0.7)
            if band.sum() > 3:
                P = P[band]
        del fig
        return P[np.argmax((P - mid) @ d)]
    raise ValueError("place: give 'at' [x, y, z] or a 'region' (head, neck, shoulder_l ...)")


def _nearest(st: State, p: np.ndarray) -> int:
    """The nearest point of the surface (a point no triangle uses is not on it)."""
    fig = st.fig
    if getattr(fig, "_used_pt", None) is None:
        u = np.zeros(fig.U, bool)
        u[fig.TU.ravel()] = True
        fig._used_pt = u[fig.weld]
    d2 = ((st.X - p) ** 2).sum(1)
    d2[~fig._used_pt] = np.inf
    return int(np.argmin(d2))


def _path(st: State, place: dict) -> np.ndarray:
    if place.get("path") is not None:
        P = np.asarray(place["path"], float).reshape(-1, 3)
        if not len(P):
            raise ValueError("path: at least one point")
        return P
    return resolve_point(st, place)[None]


def _move_vector(st: State, mv) -> np.ndarray:
    """A move as a vector [dx, dy, dz] (world) or as words {"up": m, "forward": m, "left": m} (the figure's own)."""
    if isinstance(mv, dict):
        f = st.regions().front
        v = np.zeros(3)
        for k, val in mv.items():
            k2 = str(k).lower()
            val = float(val)
            if k2 in ("up", "down"):
                v[1] += val if k2 == "up" else -val
            elif k2 in ("forward", "front", "back", "backward"):
                v[2] += f * (val if k2 in ("forward", "front") else -val)
            elif k2 in ("left", "right"):
                v[0] += f * (val if k2 == "left" else -val)
            else:
                raise ValueError(f"move: up, down, forward, back, left, right (got {k!r})")
        return v
    v = np.asarray(mv if mv is not None else (0, 0, 0), float).reshape(3)
    if not np.all(np.isfinite(v)):
        raise ValueError("move: three numbers")
    return v


def _with_mirror(st: State, path: np.ndarray, on: bool, R: float) -> np.ndarray:
    """A stroke and, with symmetry, its mirror image dab by dab (p1, m1, p2, m2 ...), so a stroke painted live one
    dab at a time gives exactly what the whole step gives when it is replayed. A dab on the middle line is not
    doubled."""
    if not on:
        return path
    out = []
    for p in path:
        out.append(p)
        m = _mirror_x(st, p)
        if abs(m[0] - p[0]) > 0.25 * R:
            out.append(m)
    return np.array(out)


def _mirror_x(st: State, P: np.ndarray) -> np.ndarray:
    m = st.regions().centre_x
    Q = np.array(P, float, copy=True)
    Q[..., 0] = 2 * m - Q[..., 0]
    return Q


# ====================================================================================================== field helpers
def _apply_field(st: State, field_fn, reach_pts: np.ndarray | None, reach: float, target_fn=None):
    """Move every point by field_fn(points, index) (displacements). Points farther than ``reach`` from all of
    ``reach_pts`` are not evaluated (they do not move). Face-shape deltas follow (d + field(x + d) - field(x))."""
    X = st.X
    if reach_pts is not None:
        from scipy.spatial import cKDTree
        tree = cKDTree(np.asarray(reach_pts).reshape(-1, 3))
        d, _ = tree.query(X, distance_upper_bound=reach)
        idx = np.nonzero(np.isfinite(d))[0]
    else:
        idx = np.arange(len(X))
    if not len(idx):
        return 0
    D = field_fn(X[idx], idx)
    if target_fn is not False:
        fig = st.fig
        deltas = target_deltas(st)
        if deltas:
            for p in fig.parts:
                if not p.target_pos:
                    continue
                inside = idx[(idx >= p.start) & (idx < p.stop)]
                if not len(inside):
                    continue
                pos = np.searchsorted(idx, inside)
                base = X[inside]
                for a in p.target_pos:
                    dd = deltas[a][inside - p.start]
                    nz = np.any(dd != 0, axis=1)
                    if not nz.any():
                        continue
                    sel = inside[nz]
                    moved = field_fn(base[nz] + dd[nz], sel)
                    deltas[a][sel - p.start] = dd[nz] + moved - D[pos[nz]]
    X[idx] = X[idx] + D
    return int((np.linalg.norm(D, axis=1) > 0).sum())


# ====================================================================================================== grab
def grab(st: State, step: dict) -> dict:
    n = _numbers(step)
    R = _f(n, "radius", 0.04, 1e-4, 5.0)
    k = _f(n, "strength", 1.0, 0.0, 1.0)
    soft = _f(n, "soft", 0.7, 0.05, 1.0)
    c = resolve_point(st, step.get("place") or {})
    mv = _move_vector(st, n.get("move")) * k
    cap = 0.6 * R * max(soft, 0.25)
    m = float(np.linalg.norm(mv))
    capped = m > cap
    if capped:
        mv *= cap / m
    dabs = [(c, mv)]
    if n.get("symmetry", False):
        c2 = _mirror_x(st, c)
        if abs(c2[0] - c[0]) > 0.25 * R:
            dabs.append((c2, mv * np.array([-1.0, 1.0, 1.0])))

    def fld(P, idx):
        D = np.zeros_like(P)
        for cc, vv in dabs:
            D += falloff(np.linalg.norm(P - cc, axis=1) / R, soft)[:, None] * vv
        return D
    moved = _apply_field(st, fld, np.array([d[0] for d in dabs]), R)
    out = {"moved_points": moved, "move_m": round(float(np.linalg.norm(mv)), 5), "at": [round(float(x), 5) for x in c]}
    if capped:
        out["note"] = (f"the move was capped at {cap:.4f} m (0.6 of the radius times the soft edge) so the surface "
                       f"cannot fold; make another stroke for more")
    return out


# ====================================================================================================== smooth, inflate
def _boundary(fig):
    """Welded points on an open edge, and each one's neighbours along that edge (made once)."""
    if getattr(fig, "_bnd", None) is None:
        T = fig.TU
        e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
        key = e[:, 0] * fig.U + e[:, 1]
        u, cnt = np.unique(key, return_counts=True)
        be = u[cnt == 1]
        a, b = be // fig.U, be % fig.U
        mask = np.zeros(fig.U, bool)
        mask[a] = True
        mask[b] = True
        from scipy.sparse import coo_matrix
        i = np.concatenate([a, b])
        j = np.concatenate([b, a])
        B = coo_matrix((np.ones(len(i), np.float32), (i, j)), shape=(fig.U, fig.U)).tocsr()
        B.data[:] = 1.0
        fig._bnd = (mask, B)
    return fig._bnd


def _within(P: np.ndarray, c: np.ndarray, R: float) -> np.ndarray:
    """Indices of the rows of P within R of c (a plain sweep: faster than building a tree for one dab)."""
    d2 = ((P - c) ** 2).sum(1)
    return np.nonzero(d2 <= R * R)[0]


def local_normals(fig, Pu: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """The welded smooth normals of the ids given (every triangle touching them is used, so they are exact)."""
    T = fig.TU
    on = np.zeros(fig.U, bool)
    on[ids] = True
    tri = T[on[T].any(1)]
    fn = np.cross(Pu[tri[:, 1]] - Pu[tri[:, 0]], Pu[tri[:, 2]] - Pu[tri[:, 0]])
    N = np.zeros((fig.U, 3))
    for k in range(3):
        np.add.at(N, tri[:, k], fn)
    n = N[ids]
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)


def _welded_positions(st: State) -> np.ndarray:
    fig = st.fig
    P = np.zeros((fig.U, 3))
    P[fig.weld] = st.X
    return P


def _scatter(st: State, Pu_new: np.ndarray, ids: np.ndarray) -> int:
    """Welded positions changed at ``ids`` -> every point that shares them."""
    fig = st.fig
    Pu_old = _welded_positions(st)
    D = np.zeros((fig.U, 3))
    D[ids] = Pu_new[ids] - Pu_old[ids]
    Dp = D[fig.weld]
    st.X += Dp
    return int((np.linalg.norm(Dp, axis=1) > 0).sum())


def smooth(st: State, step: dict) -> dict:
    """Taubin smoothing (a shrink step, then an inflate step, so the volume stays) on the welded surface, weighted
    by the brush; open edges are smoothed along themselves only, so a gap between two meshes is not pulled open."""
    fig = st.fig
    n = _numbers(step)
    R = _f(n, "radius", 0.03, 1e-4, 5.0)
    k = _f(n, "strength", 0.5, 0.0, 1.0)
    soft = _f(n, "soft", 0.8, 0.05, 1.0)
    path = _with_mirror(st, _path(st, step.get("place") or {}), n.get("symmetry", False), R)
    A = fig.adjacency()
    bmask, B = _boundary(fig)
    deg = np.asarray(A.sum(1)).ravel()
    bdeg = np.asarray(B.sum(1)).ravel()
    total = 0
    for c in path:
        Pu = _welded_positions(st)
        ids = _within(Pu, c, R)
        if not len(ids):
            continue
        ids = ids[deg[ids] > 0]                           # a point no triangle uses has no neighbours: left alone
        if not len(ids):
            continue
        w = falloff(np.linalg.norm(Pu[ids] - c, axis=1) / R, soft) * k
        Q = Pu.copy()
        for lam in (0.5, -0.53):
            mean = np.asarray(A[ids] @ Q) / np.maximum(deg[ids], 1)[:, None]
            bm = bmask[ids]
            if bm.any():
                bmean = np.asarray(B[ids[bm]] @ Q) / np.maximum(bdeg[ids[bm]], 1)[:, None]
                mean[bm] = bmean
            Q[ids] = Q[ids] + (lam * w)[:, None] * (mean - Q[ids])
        total += _scatter(st, Q, ids)
    return {"moved_points": total, "dabs": int(len(path))}


def inflate(st: State, step: dict) -> dict:
    """Each point moves along its own surface direction (the welded smooth normal), weighted by the brush and by
    how much it faces the same way as the surface under the brush."""
    fig = st.fig
    n = _numbers(step)
    R = _f(n, "radius", 0.03, 1e-4, 5.0)
    k = _f(n, "strength", 0.5, -1.0, 1.0)
    soft = _f(n, "soft", 0.8, 0.05, 1.0)
    path = _with_mirror(st, _path(st, step.get("place") or {}), n.get("symmetry", False), R)
    total = 0
    for c in path:
        Pu = _welded_positions(st)
        ids = _within(Pu, c, R)
        if not len(ids):
            continue
        Nl = local_normals(fig, Pu, ids)
        nc = Nl[np.argmin(np.linalg.norm(Pu[ids] - c, axis=1))]
        facing = np.clip(Nl @ nc, 0.0, 1.0)
        w = falloff(np.linalg.norm(Pu[ids] - c, axis=1) / R, soft) * facing
        Q = Pu.copy()
        Q[ids] += (0.08 * R * k * w)[:, None] * Nl
        total += _scatter(st, Q, ids)
    return {"moved_points": total, "dabs": int(len(path))}


# ====================================================================================================== along a bone
def _region_names(st: State, step: dict) -> list:
    place = step.get("place") or {}
    if not place.get("region"):
        raise ValueError(f"{step.get('tool')}: give a region (neck, waist, shoulders ...)")
    regs = st.regions()
    names = RG.resolve(place["region"], regs)
    if (step.get("numbers") or {}).get("symmetry", False):
        for r in list(names):
            m = RG.MIRROR.get(r)
            if m and m not in names:
                names.append(m)
    for r in names:
        if r not in regs.axes:
            raise ValueError(f"{r}: this figure's rig has no bone for it, so it cannot be changed along a bone "
                             f"(the brush still works there)")
    return names


def length(st: State, step: dict) -> dict:
    """Lengthen or shorten a region along its bone, as scaling the bone would: its own part stretches evenly between
    its start and end joints (both meshes on either side of a joint, by the rig's weights round it), everything that
    hangs below it in the skeleton moves along, and the joints move with it."""
    n = _numbers(step)
    s = _f(n, "amount", 0.0, -0.5, 0.5)
    names = _region_names(st, step)
    out = {"regions": names, "amount": s, "changes_m": {}}
    if abs(s) < 1e-6:
        return out
    for r in names:
        regs = st.regions()
        ax = regs.axes[r]
        w_below = np.zeros(len(st.X))
        J, W = st.fig.J, st.fig.W
        below = np.zeros(len(st.fig.joints) + 1, bool)
        below[ax.below] = True
        for c in range(J.shape[1]):
            w_below += np.where(below[J[:, c]] & (W[:, c] > 0), W[:, c], 0.0)
        w_below = np.clip(w_below, 0, 1)
        g = RG.gate(regs, r, ax)
        R0 = max(ax.radius, 1e-4)
        off = s * ax.length * ax.dir

        def fld(P, idx, ax=ax, g=g, wb=w_below, off=off, R0=R0):
            t, _, rad = RG.along(ax, P)
            near = 1.0 - _smoothstep((rad - R0) / R0)
            ramp = np.clip(t, 0.0, 1.0)
            share = wb[idx] + (1.0 - wb[idx]) * ramp * near * g[idx]
            return share[:, None] * off[None]
        _apply_field(st, fld, None, 0.0)
        # the joints: those below move by the whole offset, the region's own inner joints by their share
        jp = st.joint_pos()
        for k in ax.below:
            st.joint_off[k] += off
        for k in ax.joints[1:]:
            t, _, _ = RG.along(ax, jp[k][None])
            st.joint_off[k] += float(np.clip(t[0], 0, 1)) * off
        out["changes_m"][r] = round(float(s * ax.length), 5)
        st.invalidate()
    return out


def width(st: State, step: dict) -> dict:
    """Narrow or widen a region round its bone: each point's distance from the bone's line scales, fading out at
    the region's ends and beyond its reach, gated by the rig's weights so another limb is never touched."""
    n = _numbers(step)
    s = _f(n, "amount", 0.0, -0.4, 0.4)
    which = str(n.get("which", "all")).lower()
    if which not in ("all", "side", "front"):
        raise ValueError("which: all, side or front")
    names = _region_names(st, step)
    out = {"regions": names, "amount": s, "which": which}
    if abs(s) < 1e-6:
        return out
    for r in names:
        regs = st.regions()
        ax = regs.axes[r]
        g = RG.gate(regs, r, ax)
        if r == "jaw":
            g = regs.weight("jaw").astype(np.float64)
        R0 = max(ax.radius, 1e-4)
        keep = np.ones(3)
        if which == "side":
            keep = np.array([1.0, 0.0, 0.0])
        elif which == "front":
            keep = np.array([0.0, 0.0, 1.0])
        leaf = ax.end_joint < 0

        def fld(P, idx, ax=ax, g=g, R0=R0, keep=keep, leaf=leaf):
            t, perp, rad = RG.along(ax, P)
            a = _smoothstep((t + 0.1) / 0.2)
            b = 1.0 if leaf else _smoothstep((1.05 - t) / 0.2)
            near = 1.0 - _smoothstep((rad - 1.2 * R0) / R0)
            m = a * b * near * g[idx]
            return (s * m)[:, None] * perp * keep[None]
        _apply_field(st, fld, None, 0.0)
        st.invalidate()
    return out


HANDLERS = {"grab": grab, "smooth": smooth, "inflate": inflate, "length": length, "width": width}
