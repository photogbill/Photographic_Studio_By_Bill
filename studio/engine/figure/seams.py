"""Open seams and loose pieces in a figure's garments (BUILD_PLAN_CHECK.md 0.3.11). Report only: points only move in
Figure, and closing a seam adds faces, which is the maker's work.

* Open edges of a garment part (an edge with one triangle, on the welded surface) are joined into loops. A loop that
  goes round a limb, the neck or the body (its points cover most of the way round the nearest region's bone) is a
  cuff, neckline or hem; any other open loop longer than ``min_len`` is an open seam, reported with where it lies
  (the region) and its length.
* Pieces of a garment not joined to the rest (separate on the welded surface) are reported with their size and
  place, and, when the figure has animations, each is posed at sampled frames (the figure's own skin weights):
  a piece that ends up further than ``clear`` from the body at some frame swings clear.

Best for: garments cut from a picture and fitted to a body (a sleeve left open along the arm, a feather that came
loose). Weak at: garments made of many separate pieces on purpose (each is reported as loose; the swing test then
tells which matter), open edges the maker meant (a slit skirt reads as an open seam).
"""
from __future__ import annotations

import math

import numpy as np

GARMENT_WORDS = ("costume", "cloth", "dress", "shirt", "coat", "jacket", "skirt", "trouser", "pant", "leotard",
                 "garment", "cape", "gown", "robe", "sleeve", "shoe", "boot", "glove")


def garment_parts(fig, names: list | None = None) -> list:
    if names:
        return [k for k, p in enumerate(fig.parts) if p.mesh_name in names]
    return [k for k, p in enumerate(fig.parts) if any(w in p.mesh_name.lower() for w in GARMENT_WORDS)]


def _loops(edges: np.ndarray) -> list:
    """Boundary edges (welded index pairs) joined into connected chains (each a list of welded points)."""
    from collections import defaultdict
    adj = defaultdict(list)
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    seen, out = set(), []
    for s in adj:
        if s in seen:
            continue
        stack, comp = [s], []
        seen.add(s)
        while stack:
            v = stack.pop()
            comp.append(v)
            for n in adj[v]:
                if n not in seen:
                    seen.add(n)
                    stack.append(n)
        out.append(comp)
    return out


def ordered(edges: np.ndarray, comp) -> tuple:
    """A boundary loop's points in order round it and each one's distance along it (welded ids, metres later)."""
    from collections import defaultdict
    cset = set(int(u) for u in comp)
    adj = defaultdict(list)
    for a, b in edges:
        a, b = int(a), int(b)
        if a in cset and b in cset:
            adj[a].append(b)
            adj[b].append(a)
    start = next((v for v in comp if len(adj[int(v)]) == 2), int(comp[0]))
    order, seen, cur = [int(start)], {int(start)}, int(start)
    while True:
        nxt = [n for n in adj[cur] if n not in seen]
        if not nxt:
            break
        cur = nxt[0]
        seen.add(cur)
        order.append(cur)
    rest = [int(v) for v in comp if int(v) not in seen]          # pieces the walk could not reach: kept at the end
    return np.array(order + rest, np.int64), len(order)


def pair_sides(P: np.ndarray, walked: int, most: float = 0.06) -> tuple:
    """Each point of an open loop paired with the nearest point on the other side of the opening: the nearest that
    lies further along the loop than twice its distance (plus 1 cm), so a point never pairs with its own side.
    Returns (partner index or -1, gap in metres or inf)."""
    from scipy.spatial import cKDTree
    n = len(P)
    seg = np.linalg.norm(np.diff(P[:walked], axis=0), axis=1) if walked > 1 else np.zeros(0)
    s = np.zeros(n)
    s[1:walked] = np.cumsum(seg)
    total = float(s[walked - 1] + np.linalg.norm(P[walked - 1] - P[0])) if walked > 1 else 0.0
    s[walked:] = np.nan
    k = min(24, n)
    d, j = cKDTree(P).query(P, k=k, distance_upper_bound=most)
    partner = np.full(n, -1, np.int64)
    gap = np.full(n, np.inf)
    for i in range(n):
        for dist, jj in zip(np.atleast_1d(d[i]), np.atleast_1d(j[i])):
            if not np.isfinite(dist) or jj == i or jj >= n:
                continue
            if np.isfinite(s[i]) and np.isfinite(s[jj]):
                a = abs(s[i] - s[jj])
                along = min(a, total - a) if total > 0 else a
                if along <= 2 * dist + 0.01:
                    continue
            partner[i], gap[i] = jj, dist
            break
    return partner, gap


CLOSED_M = 0.002          # an open edge whose two sides lie this close is shut (points only move: never welded)


def _region_of(fig, regs, pts_idx) -> str:
    M = regs.M[pts_idx]
    k = int(np.argmax(M.sum(axis=0)))
    return regs.names[k]


def _coverage_deg(P: np.ndarray, axis_start, axis_dir) -> float:
    """How far round a bone (degrees) a set of points reaches."""
    v = P - axis_start
    v = v - np.outer(v @ axis_dir, axis_dir)
    a = np.cross(axis_dir, [0.0, 1.0, 0.0] if abs(axis_dir[1]) < 0.9 else [1.0, 0.0, 0.0])
    a /= np.linalg.norm(a)
    b = np.cross(axis_dir, a)
    ang = np.sort(np.degrees(np.arctan2(v @ b, v @ a)) % 360)
    if len(ang) < 3:
        return 0.0
    gaps = np.diff(np.r_[ang, ang[0] + 360])
    return float(360 - gaps.max())


def check(fig, parts: list | None = None, min_len: float = 0.02, clear: float = 0.04, frames: int = 6,
          X: np.ndarray | None = None) -> dict:
    """``X``: the figure's points as edits have left them (default its own)."""
    from . import regions as RG
    X = fig.X if X is None else X
    regs = RG.find(fig, X)
    gp = garment_parts(fig, parts)
    out = {"garment_parts": [fig.parts[k].mesh_name for k in gp], "open_seams": [], "openings": [], "loose": [],
           "notes": []}
    if not gp:
        out["notes"].append("no garment part found by its name (costume, dress, ...): name it with --parts")
        return out
    wX = np.zeros((fig.U, 3))
    wX[fig.weld] = X
    tri = np.isin(fig.tri_part, gp)
    TU = fig.TU[tri]
    E = np.sort(np.concatenate([TU[:, [0, 1]], TU[:, [1, 2]], TU[:, [2, 0]]]), axis=1)
    uniq, cnt = np.unique(E, axis=0, return_counts=True)
    bnd = uniq[cnt == 1]
    pt_of_weld = {}
    for i, u in enumerate(fig.weld):
        pt_of_weld.setdefault(int(u), i)
    plain_name = getattr(RG, "NAMES_PLAIN", {})
    for comp in _loops(bnd):
        comp = np.asarray(comp)
        if len(comp) < 3:
            continue
        cset = set(int(u) for u in comp)
        sub = bnd[[int(a) in cset for a in bnd[:, 0]]]
        # where the loop's two sides already touch (a seam drawn shut by moving points), it is not open
        k_shut = None
        if len(comp) >= 6:
            orde, walked = ordered(sub, comp)
            _, gp_ = pair_sides(wX[orde], walked, 0.02)
            if np.isfinite(gp_).any() and (gp_ < CLOSED_M).any():
                k_shut = np.zeros(fig.U, bool)
                k_shut[orde[gp_ < CLOSED_M]] = True
        # each region's share of the loop, judged on its own (a cuff and a slit along the sleeve often join)
        idx_all = np.array([pt_of_weld.get(int(u), -1) for u in comp])
        ok = idx_all >= 0
        reg_of = np.full(len(comp), -1)
        reg_of[ok] = np.argmax(regs.M[idx_all[ok]], axis=1)
        for rk in np.unique(reg_of[reg_of >= 0]):
            sel = comp[reg_of == rk]
            if len(sel) < 3:
                continue
            ss = set(int(u) for u in sel)
            es = sub[[int(a) in ss and int(b) in ss for a, b in sub]]
            if len(es) and k_shut is not None:            # edges whose sides were drawn together are shut
                es = es[~(k_shut[es[:, 0]] & k_shut[es[:, 1]])]
            length = float(np.linalg.norm(wX[es[:, 0]] - wX[es[:, 1]], axis=1).sum()) if len(es) else 0.0
            P = wX[sel]
            reg = regs.names[int(rk)]
            ax = regs.axes.get(reg)
            if ax is not None and ax.length > 1e-6:
                cov = _coverage_deg(P, ax.start, ax.dir)
                along = float(np.ptp((P - ax.start) @ ax.dir))
                along_share = along / ax.length
            else:
                cov = _coverage_deg(P, P.mean(axis=0), np.array([0.0, 1.0, 0.0]))
                along, along_share = float(np.ptp(P[:, 1])), 0.0
            limb = any(w in reg for w in ("arm", "leg"))
            rec = {"region": plain_name.get(reg, reg), "length_m": round(length, 3), "round_deg": round(cov, 0),
                   "along_m": round(along, 3), "points": int(len(sel)),
                   "at": [round(float(x), 3) for x in P.mean(axis=0)]}
            if limb and along_share > 0.35 and length >= min_len:
                rec["kind"] = "open seam along the limb"
                out["open_seams"].append(rec)
            elif cov >= 270:
                rec["kind"] = "cuff, neckline or hem"
                out["openings"].append(rec)
            elif length >= min_len:
                rec["kind"] = "open seam"
                out["open_seams"].append(rec)
    out["open_seams"].sort(key=lambda r: -r["length_m"])
    # loose pieces: components of the garment's welded triangles
    n = fig.U
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in np.concatenate([TU[:, [0, 1]], TU[:, [1, 2]]]):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    roots = np.array([find(x) for x in TU[:, 0]])
    labs, counts = np.unique(roots, return_counts=True)
    if len(labs) > 1:
        main = labs[np.argmax(counts)]
        body_pts = np.nonzero(~np.isin(fig.part_of, gp))[0]
        from scipy.spatial import cKDTree
        tree = cKDTree(X[body_pts]) if len(body_pts) else None
        for lab, c in zip(labs, counts):
            if lab == main:
                continue
            ws = np.unique(TU[roots == lab].ravel())
            idx = [pt_of_weld[int(u)] for u in ws if int(u) in pt_of_weld]
            P = X[idx]
            d = float(tree.query(P)[0].min()) if tree is not None else None
            out["loose"].append({"triangles": int(c), "region": _region_of(fig, regs, idx),
                                 "size_m": round(float(np.linalg.norm(np.ptp(P, axis=0))), 3),
                                 "rest_distance_m": None if d is None else round(d, 3), "_idx": idx})
        out["loose"].sort(key=lambda r: -r["triangles"])
        out["notes"].append(f"{len(out['loose'])} piece(s) of the garment are not joined to the rest")
    _swing(fig, out, gp, clear, frames)
    for r in out["loose"]:
        r.pop("_idx", None)
    return out


def _swing(fig, out, gp, clear, frames) -> None:
    """Pose the loose pieces at sampled frames of each animation (linear blend skinning with the figure's own weights)
    and report those that end further than ``clear`` from the body."""
    anims = fig.doc.get("animations", [])
    if not out["loose"] or not anims:
        if out["loose"]:
            out["notes"].append("no animations: loose pieces checked at rest only")
        return
    try:
        from . import pose as PZ
    except ImportError:
        out["notes"].append("posing for the swing test is not available in this build: loose pieces checked at "
                            "rest only")
        return
    body_pts = np.nonzero(~np.isin(fig.part_of, gp))[0]
    worst = {}
    for ai, an in enumerate(anims[:12]):
        for t in PZ.sample_times(fig, ai, frames):
            X = PZ.posed(fig, ai, t)
            from scipy.spatial import cKDTree
            tree = cKDTree(X[body_pts])
            for k, r in enumerate(out["loose"]):
                d = float(tree.query(X[r["_idx"]])[0].min())
                if d > worst.get(k, (0, "", 0))[0]:
                    worst[k] = (d, an.get("name", str(ai)), t)
    for k, r in enumerate(out["loose"]):
        d, name, t = worst.get(k, (0.0, "", 0.0))
        r["furthest_m"] = round(d, 3)
        r["swings_clear"] = d > clear
        if d > clear:
            r["in_animation"] = name
            r["at_time_s"] = round(t, 2)
