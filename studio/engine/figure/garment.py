"""Garment shape mends (BUILD_PLAN_MEND.md M4 ``close_seam``, M5 ``hem``, M6 ``relax``). Points only move.

* ``close_seam``: an open seam (an open loop of a garment's edge that ``figure check`` names) drawn shut: the loop
  is walked in order, each point paired with the nearest point on the other side of the opening (seams.pair_sides),
  and both moved toward each other to meet half way, the cloth behind following with a soft falloff. Nothing is
  welded, so the faces meet edge to edge; the seam then reads shut (its two sides within 2 mm).
* ``relax``: lumps in a region of a garment (or a body) relaxed by Taubin's lambda/mu smoothing (1995), which does not
  shrink; the garment's open edges are held, so a cuff or a hem keeps its line.
* ``hem``: a ragged open edge (a collar, a cuff, a hem) made clean: the loop is smoothed along itself (a 1-D
  Laplacian on the loop, Taubin's pair again so it keeps its length), each point kept on the cloth's surface, and a
  band behind it relaxed so no fold forms.

No Qt here.
"""
from __future__ import annotations

import numpy as np

from . import seams as SE
from . import tools as TL

METHODS = {
    "close_seam": ("An open seam no still should show (a garment cut open at the hips or along a sleeve): its two "
                   "sides drawn together to meet half way, the cloth behind following softly.",
                   "Nothing is welded (points only move), so the seam is shut edge to edge, not sewn; an opening "
                   "wider than 'most_cm' is left (it is a cut the maker meant, or a hole to refit)."),
    "relax": ("Lumps and bumps in a garment or a body region (a lumpy coat, a bumpy chest): relaxed without shrinking, "
              "the garment's edges held.",
              "Relaxes real folds as well as lumps; strong values flatten the cloth's own detail."),
    "hem": ("A ragged collar, cuff or hem: the edge smoothed along itself so it runs clean, kept on the cloth, the "
            "band behind it relaxed.",
            "Takes the zig-zag out of the edge's line, not out of the picture; a hem whose ragged look is painted "
            "in the picture still looks ragged."),
}


def _garment(st, place: dict) -> list:
    fig = st.fig
    names = place.get("parts")
    if names:
        from .skin import _parts_named
        return sum(_parts_named(fig, names), [])
    gp = SE.garment_parts(fig)
    if not gp:
        raise ValueError("no garment part found by its name (costume, dress ...): name it with 'parts'")
    return gp


def _welded(st) -> np.ndarray:
    P = np.zeros((st.fig.U, 3))
    P[st.fig.weld] = st.X
    return P


def _boundary(fig, parts: list) -> np.ndarray:
    TU = fig.TU[np.isin(fig.tri_part, parts)]
    E = np.sort(np.concatenate([TU[:, [0, 1]], TU[:, [1, 2]], TU[:, [2, 0]]]), axis=1)
    u, c = np.unique(E, axis=0, return_counts=True)
    return u[c == 1]


def _loop_near(st, parts: list, at) -> tuple:
    """The open loop of the garment's edge nearest a point (ordered), and the boundary edges."""
    fig = st.fig
    bnd = _boundary(fig, parts)
    if not len(bnd):
        raise ValueError("the garment has no open edge")
    P = _welded(st)
    loops = SE._loops(bnd)
    at = np.asarray(at, float).reshape(3)
    best = min(loops, key=lambda L: float(np.linalg.norm(P[np.asarray(L)] - at, axis=1).min()))
    comp = np.asarray(best)
    cset = set(int(u) for u in comp)
    sub = bnd[[int(a) in cset and int(b) in cset for a, b in bnd]]
    order, walked = SE.ordered(sub, comp)
    return order, walked, sub


def _carry(st, parts: list, ids: np.ndarray, D: np.ndarray, reach: np.ndarray) -> int:
    """Move welded points ``ids`` by ``D`` and the garment's points round them by a soft share of their moves
    (Gaussian-weighted mean of the nearby moves, fading to nothing at each move's own reach)."""
    from scipy.spatial import cKDTree
    fig = st.fig
    gar = np.isin(fig.part_of, parts)
    used = np.zeros(fig.N, bool)
    used[fig.T[np.isin(fig.tri_part, parts)].ravel()] = True
    wids = np.unique(fig.weld[gar & used])
    P = _welded(st)
    tree = cKDTree(P[ids])
    R = float(np.max(reach)) if len(reach) else 0.0
    if R <= 0:
        return 0
    near = tree.query_ball_point(P[wids], R)
    move = np.zeros((fig.U, 3))
    own = set(int(i) for i in ids)
    for w, lst in zip(wids, near):
        if not lst or int(w) in own:
            continue
        lst = np.asarray(lst)
        d = np.linalg.norm(P[w] - P[ids[lst]], axis=1)
        r = reach[lst]
        k = np.exp(-0.5 * (d / np.maximum(0.5 * r, 1e-6)) ** 2) * (d < r)
        if k.sum() <= 1e-9:
            continue
        fall = TL.falloff(np.array([float(d.min() / r[np.argmin(d)])]), 0.8)[0]
        move[w] = fall * (k[:, None] * D[lst]).sum(0) / k.sum()
    move[ids] = D
    Dp = move[fig.weld] * gar[:, None]
    st.X += Dp
    return int((np.linalg.norm(Dp, axis=1) > 0).sum())


# ====================================================================================================== close_seam
def close_seam(st, step: dict) -> dict:
    n = step.get("numbers") or {}
    place = step.get("place") or {}
    k = TL._f(n, "strength", 1.0, 0.0, 1.0)
    most = TL._f(n, "most_cm", 6.0, 0.2, 30.0) / 100.0
    parts = _garment(st, place)
    if place.get("at") is None:
        if not place.get("region"):
            raise ValueError("close_seam: give the seam's place 'at' (figure check lists each open seam's place) "
                             "or a region (its widest opening is drawn shut)")
        place = dict(place, at=_widest_opening(st, parts, place["region"], most))
        if place["at"] is None:
            return {"moved_points": 0, "note": f"no opening in the garment on the {place['region']} whose sides lie "
                                              f"within {100 * most:.0f} cm of each other"}
    passes = int(TL._f(n, "passes", 4, 1, 12))
    order, walked, _ = _loop_near(st, parts, place["at"])
    P = _welded(st)[order]
    partner, gap = SE.pair_sides(P, walked, most)
    if not (partner >= 0).any():
        return {"moved_points": 0, "note": f"no two sides of that opening lie within {100 * most:.0f} cm of each "
                                          "other: it is not a seam that can be drawn shut"}
    gap0 = gap.copy()
    moved = 0
    for it in range(passes):                              # pairs are not always mutual: a few passes meet them all
        if it:
            P = _welded(st)[order]
            partner, gap = SE.pair_sides(P, walked, most)
            if not ((partner >= 0) & (gap >= SE.CLOSED_M)).any():
                break
        moved = max(moved, _close_once(st, parts, order, P, partner, gap, k))
    P2 = _welded(st)[order]
    _, gap2 = SE.pair_sides(P2, walked, most)
    ok = partner >= 0
    f2 = gap2[np.isfinite(gap2)]
    f1 = gap0[np.isfinite(gap0)]
    return {"moved_points": moved, "loop_points": int(len(order)), "paired": int((gap0 < np.inf).sum()),
            "gap_before_mm": round(1000 * float(np.median(f1)), 1) if len(f1) else None,
            "gap_after_mm": round(1000 * float(np.median(f2)), 1) if len(f2) else None,
            "shut_share": round(float(np.mean(gap2[np.isfinite(gap0)] < SE.CLOSED_M)), 3), "how": "measured"}


def _widest_opening(st, parts: list, region, most: float):
    """Where the garment's most open seam on a region is (the middle of the loop with the most paired points
    still apart there), or None."""
    from . import regions as RG
    fig = st.fig
    regs = st.regions()
    w = sum(regs.weight(r) for r in RG.resolve(region, regs))
    wu = np.zeros(fig.U)
    np.maximum.at(wu, fig.weld, w)
    bnd = _boundary(fig, parts)
    if not len(bnd):
        return None
    P = _welded(st)
    best, score = None, 0
    for L in SE._loops(bnd):
        comp = np.asarray(L)
        if len(comp) < 6 or wu[comp].max() < 0.5:
            continue
        cset = set(int(u) for u in comp)
        sub = bnd[[int(a) in cset and int(b) in cset for a, b in bnd]]
        order, walked = SE.ordered(sub, comp)
        partner, gap = SE.pair_sides(P[order], walked, most)
        apart = (partner >= 0) & (gap >= SE.CLOSED_M) & (wu[order] > 0.5)
        if apart.sum() > score:
            score = int(apart.sum())
            best = P[order[apart]].mean(0)
    return None if best is None else [float(x) for x in best]


def _close_once(st, parts, order, P, partner, gap, k) -> int:
    ok = partner >= 0
    D = np.zeros((len(order), 3))
    D[ok] = 0.5 * k * (P[partner[ok]] - P[ok])
    # a point that is the partner of several (the far end of a fan) takes their mean
    cnt = np.zeros(len(order))
    acc = np.zeros((len(order), 3))
    for i in np.nonzero(ok)[0]:
        j = partner[i]
        acc[j] += 0.5 * k * (P[i] - P[j])
        cnt[j] += 1
    both = cnt > 0
    D[both] = (D[both] * ok[both, None] + acc[both]) / (ok[both] + cnt[both])[:, None]
    live = ok | both
    reach = np.where(live, np.maximum(3.0 * np.where(np.isfinite(gap), gap, 0.0), 0.015), 0.0)
    return _carry(st, parts, order[live], D[live], reach[live])


# ====================================================================================================== relax
def relax(st, step: dict) -> dict:
    """Taubin smoothing on the welded surface of the chosen parts in a region, open edges held."""
    from . import regions as RG
    fig = st.fig
    n = step.get("numbers") or {}
    place = step.get("place") or {}
    k = TL._f(n, "strength", 0.5, 0.0, 1.0)
    passes = int(TL._f(n, "passes", 10, 1, 100))
    parts = _garment(st, place) if place.get("parts") or not place.get("body") else \
        [i for i, p in enumerate(fig.parts) if p.mesh_name.lower() in ("body",)]
    regs = st.regions()
    if place.get("region"):
        w = sum(regs.weight(r) for r in RG.resolve(place["region"], regs))
    else:
        w = np.ones(fig.N)
    on = np.isin(fig.part_of, parts) & (w > 0.05)
    used = np.zeros(fig.N, bool)
    used[fig.T[np.isin(fig.tri_part, parts)].ravel()] = True
    on &= used
    wu = np.zeros(fig.U)
    np.maximum.at(wu, fig.weld[on], np.clip(w[on], 0, 1))
    bnd = _boundary(fig, parts)
    held = np.zeros(fig.U, bool)
    held[bnd.ravel()] = True
    TU = fig.TU[np.isin(fig.tri_part, parts)]
    from scipy.sparse import coo_matrix
    i = np.concatenate([TU[:, 0], TU[:, 1], TU[:, 2], TU[:, 1], TU[:, 2], TU[:, 0]])
    j = np.concatenate([TU[:, 1], TU[:, 2], TU[:, 0], TU[:, 0], TU[:, 1], TU[:, 2]])
    A = coo_matrix((np.ones(len(i), np.float32), (i, j)), shape=(fig.U, fig.U)).tocsr()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel()
    ids = np.nonzero((wu > 0) & ~held & (deg > 0))[0]
    if not len(ids):
        return {"moved_points": 0, "note": "nothing of the garment there"}
    Q = _welded(st)
    Q0 = Q.copy()
    wk = (wu[ids] * k)[:, None]
    for _ in range(passes):
        for lam in (0.5, -0.53):
            mean = np.asarray(A[ids] @ Q) / deg[ids][:, None]
            Q[ids] = Q[ids] + lam * wk * (mean - Q[ids])
    D = np.zeros((fig.U, 3))
    D[ids] = Q[ids] - Q0[ids]
    Dp = D[fig.weld] * np.isin(fig.part_of, parts)[:, None]
    st.X += Dp
    return {"moved_points": int((np.linalg.norm(Dp, axis=1) > 0).sum()), "passes": passes,
            "most_mm": round(1000 * float(np.linalg.norm(D, axis=1).max()), 2)}


# ====================================================================================================== hem
def raggedness(P: np.ndarray, walked: int) -> float:
    """How ragged a loop is: the mean distance of its points from the mean of their two neighbours (mm)."""
    if walked < 5:
        return 0.0
    Q = P[:walked]
    m = 0.5 * (np.roll(Q, 1, 0) + np.roll(Q, -1, 0))
    return 1000.0 * float(np.linalg.norm(Q - m, axis=1)[1:-1].mean())


def hem(st, step: dict) -> dict:
    fig = st.fig
    n = step.get("numbers") or {}
    place = step.get("place") or {}
    k = TL._f(n, "strength", 0.8, 0.0, 1.0)
    passes = int(TL._f(n, "passes", 8, 1, 60))
    band = TL._f(n, "band_cm", 1.5, 0.0, 10.0) / 100.0
    parts = _garment(st, place)
    if place.get("at") is None:
        raise ValueError("hem: give the edge's place 'at' (a point on the collar, cuff or hem)")
    order, walked, _ = _loop_near(st, parts, place["at"])
    P0 = _welded(st)[order]
    before = raggedness(P0, walked)
    Q = P0.copy()
    closed = np.linalg.norm(Q[walked - 1] - Q[0]) < 3 * np.median(np.linalg.norm(np.diff(Q[:walked], axis=0), axis=1))
    for _ in range(passes):
        for lam in (0.5, -0.53):
            prev = np.roll(Q[:walked], 1, 0)
            nxt = np.roll(Q[:walked], -1, 0)
            m = 0.5 * (prev + nxt)
            upd = lam * k * (m - Q[:walked])
            if not closed:
                upd[0] = upd[walked - 1] = 0
            Q[:walked] += upd
    # keep each point on the cloth: drop the move along the surface's normal at that point
    from .glb import smooth_normals
    Nu = smooth_normals(st.X, fig.weld, fig.U, fig.TU)[order]
    D = Q - P0
    D -= (D * Nu).sum(1, keepdims=True) * Nu
    reach = np.full(len(order), max(band, 1e-3))
    moved = _carry(st, parts, order, D, reach)
    after = raggedness(_welded(st)[order], walked)
    return {"moved_points": moved, "loop_points": int(len(order)), "ragged_before_mm": round(before, 2),
            "ragged_after_mm": round(after, 2), "how": "measured"}


HANDLERS = {"close_seam": close_seam, "relax": relax, "hem": hem}
