"""Skin through clothes: finding the spots where a body pokes through its garment, and covering them
(BUILD_PLAN_FIGURE section 2). The owner's rule for dressed figures: the shape under the cloth may show ("it adds
realism"), bare skin through the cloth may not.

Which parts are skin and which are cloth: by mesh name (costume, cloth, dress, shirt, garment, outfit, coat, skirt,
trousers ... are cloth; body, head, skin ... are skin), or given as place {"parts": [skin, cloth]}.

A **poke** is a skin point under the garment (its nearest cloth point is not on the cloth's edge) that is outside
the cloth or closer to it than ``margin``: measured along the cloth's own outward direction. Pokes are gathered into
spots (points within 1.5 cm of each other), each with its middle, its size and how far through it comes.

    {"tool": "cover", "place": {"at": [x, y, z]} | {} (every spot), "parts": [...]?,
     "numbers": {"which": "cloth" | "skin", "margin": m (0.002), "radius": m (0 = by the spot's size)}}

  * which = "cloth" (the default): the cloth is lifted over the skin, a smooth bump that sits ``margin`` clear of it,
    so the body keeps its shape and the shape shows through the fabric;
  * which = "skin": the skin is pressed in under the cloth instead (flatter: for a spot where the shape should not
    show).

Both are fields over the chosen points only, so the rig, the face shapes and the pictures stay as they were. No Qt.
"""
from __future__ import annotations

import numpy as np

from . import tools as TL

CLOTH_WORDS = ("costume", "cloth", "dress", "shirt", "garment", "outfit", "coat", "skirt", "trouser", "pants",
               "jacket", "gown", "robe", "top", "bra", "corset", "sleeve", "cape", "uniform", "armor", "armour")
SKIN_WORDS = ("body", "head", "skin", "torso", "face", "hand", "arm", "leg")
METHODS = {
    "cover": ("Skin poking through clothes (a nipple, a shoulder, a hip through a dress): the cloth is lifted just "
              "clear of it, so the shape still shows under the fabric; or, with 'skin', the skin is pressed under.",
              "Lifting the cloth makes a soft bump the size of the spot; a garment far too small for its body needs "
              "a refit in the 3-D tool, not spot fixes. Cloth with no thickness and normals that point inwards is "
              "turned the right way by the body's own direction."),
}


def _parts(fig, place) -> tuple:
    names = (place or {}).get("parts")
    if names:
        if len(names) != 2:
            raise ValueError("cover: parts are [skin, cloth], e.g. ['Body', 'Costume']")
        from .skin import _parts_named
        return tuple(_parts_named(fig, names))
    skin, cloth = [], []
    for k, p in enumerate(fig.parts):
        n = p.mesh_name.lower()
        if any(w in n for w in CLOTH_WORDS):
            cloth.append(k)
        elif any(w in n for w in SKIN_WORDS):
            skin.append(k)
    if not cloth:
        raise ValueError("no part of this figure is named as clothes (costume, dress, shirt ...); say which parts "
                         "are skin and which are cloth with parts")
    return skin, cloth


def _surface(fig, parts):
    """Point indices of the parts that some triangle uses."""
    used = np.zeros(fig.N, bool)
    used[fig.T[np.isin(fig.tri_part, parts)].ravel()] = True
    return np.nonzero(used & np.isin(fig.part_of, parts))[0]


def _spacing(fig, ci) -> float:
    """The cloth's typical edge length (its points' spacing)."""
    tri = fig.T[np.isin(fig.tri_part, np.unique(fig.part_of[ci]))]
    tri = tri[:: max(1, len(tri) // 5000)]
    if not len(tri):
        return 0.005
    return float(np.median(np.linalg.norm(fig.X[tri[:, 0]] - fig.X[tri[:, 1]], axis=1)))


def pokes(st: "TL.State", place: dict | None = None, margin: float = 0.002, reach: float = 0.03,
          max_through: float = 0.01) -> dict:
    """Every skin point through (or within ``margin`` of) the garment over it, and the spots they make."""
    from scipy.spatial import cKDTree
    from .tools import _boundary
    fig = st.fig
    skin, cloth = _parts(fig, place)
    si, ci = _surface(fig, skin), _surface(fig, cloth)
    if not len(si) or not len(ci):
        return {"spots": [], "points": np.zeros(0, np.int64), "push": np.zeros(0), "normal": np.zeros((0, 3)),
                "cloth": ci, "skin": si, "size": np.zeros(0)}
    from .glb import smooth_normals
    Nu = smooth_normals(st.X, fig.weld, fig.U, fig.TU)
    # which way the garment faces, decided once for all of it: most cloth lies over skin facing the same way, so a
    # garment whose normals mostly face the skin's opposite way is inside-out (thin cloth often is) and is turned
    sk_tree = cKDTree(st.X[si])
    _, k = sk_tree.query(st.X[ci])
    vote = np.einsum("ij,ij->i", Nu[fig.weld[ci]], Nu[fig.weld[si[k]]])
    cloth_sign = -1.0 if np.median(vote) < 0 else 1.0
    tree = cKDTree(st.X[ci])
    d, j = tree.query(st.X[si], distance_upper_bound=reach)
    near = np.isfinite(d)
    si, j = si[near], j[near]
    q = ci[j]
    bmask, _ = _boundary(fig)
    inside_edge = ~bmask[fig.weld[q]]                     # the cloth's own edge: skin past it is not under it
    si, q = si[inside_edge], q[inside_edge]
    if not len(si):
        return {"spots": [], "points": si, "push": np.zeros(0), "normal": np.zeros((0, 3)), "cloth": ci,
                "skin": np.zeros(0, np.int64), "size": np.zeros(0)}
    nq = Nu[fig.weld[q]] * cloth_sign
    ns = Nu[fig.weld[si]]
    rel = st.X[si] - st.X[q]
    s = np.einsum("ij,ij->i", rel, nq)                    # > 0: the skin is outside the cloth
    side = np.linalg.norm(rel - s[:, None] * nq, axis=1)  # how far along the cloth from right under it
    # under the cloth: the skin point lies right below (or above) the cloth point, not beside the garment's edge
    # or a strap; and a real poke is shallow (deeper is skin beside the cloth, not through it)
    agree = np.einsum("ij,ij->i", nq, ns)                 # skin and cloth facing the same way: the cloth lies over
    bad = ((s > -margin) & (side < max(0.008, 1.5 * _spacing(fig, ci))) & (s < max_through)
           & (agree > 0.65))                              # it (not a shoe's rim or a collar's edge beside the skin)
    pts, push, nrm = si[bad], (s[bad] + margin), nq[bad]
    spots = []
    spot_of = np.zeros(len(pts), np.int64)
    if len(pts):
        P = st.X[pts]
        t2 = cKDTree(P)
        pairs = t2.query_pairs(0.015, output_type="ndarray")
        lab = np.arange(len(P))

        def root(a):
            while lab[a] != a:
                lab[a] = lab[lab[a]]
                a = lab[a]
            return a
        for a, b in pairs:
            ra, rb = root(a), root(b)
            if ra != rb:
                lab[rb] = ra
        roots = np.array([root(a) for a in range(len(P))])
        for si_, r in enumerate(np.unique(roots)):
            m = roots == r
            spot_of[m] = si_
            c = P[m].mean(0)
            spots.append({"at": [round(float(x), 4) for x in c], "points": int(m.sum()),
                          "size_m": round(float(np.ptp(P[m], 0).max()) + 0.0, 4),
                          "through_m": round(float(push[m].max() - margin), 4),
                          "parts": sorted({fig.parts[fig.part_of[i]].mesh_name for i in pts[m]})})
    size = np.zeros(len(pts))
    for k, sp in enumerate(spots):
        size[spot_of == k] = sp["size_m"]
    spots.sort(key=lambda d: -d["through_m"])
    return {"spots": spots, "points": pts, "push": push, "normal": nrm, "cloth": ci, "skin": si, "size": size}


def cover(st: "TL.State", step: dict) -> dict:
    n = step.get("numbers") or {}
    which = str(n.get("which", "cloth")).lower()
    if which not in ("cloth", "skin"):
        raise ValueError("which: cloth (lift the cloth over the skin) or skin (press the skin under)")
    margin = TL._f(n, "margin", 0.002, 0.0, 0.02)
    R_given = TL._f(n, "radius", 0.0, 0.0, 0.2)
    place = step.get("place") or {}
    total, fixed = 0, []
    first = None
    for _ in range(2):                                    # lift, look again round the same spots only
        found = pokes(st, place, margin)
        if first is None:
            first = st.X[found["points"]].copy()
        elif len(found["points"]) and len(first):
            from scipy.spatial import cKDTree
            d, _ = cKDTree(first).query(st.X[found["points"]])
            keep = d < 0.01
            for k in ("points", "push", "normal", "size"):
                found[k] = found[k][keep]
        pts, push, nrm, size = found["points"], found["push"], found["normal"], found["size"]
        if place.get("at") is not None and len(pts):
            c = np.asarray(place["at"], float)
            keep = np.linalg.norm(st.X[pts] - c, axis=1) < max(R_given, 0.03)
            pts, push, nrm, size = pts[keep], push[keep], nrm[keep], size[keep]
        if not len(pts):
            break
        P = st.X[pts]
        # each poke reaches as far as its own spot is big (at least 1.2 cm), so the bump fits the spot
        Rp = np.full(len(pts), R_given) if R_given else np.maximum(0.012, 1.5 * size)
        R = float(Rp.max())
        movers = found["cloth"] if which == "cloth" else found["skin"]
        mask = np.zeros(len(st.X), bool)
        mask[movers] = True
        sign = 1.0 if which == "cloth" else -1.0
        from scipy.spatial import cKDTree
        tp = cKDTree(P)

        def fld(X, idx, P=P, push=push, nrm=nrm, tp=tp, R=R, Rp=Rp):
            D = np.zeros_like(X)
            m = mask[idx]
            if not m.any():
                return D
            Xm = X[m]
            lst = tp.query_ball_point(Xm, R)
            out = np.zeros_like(Xm)
            for i, ids in enumerate(lst):
                if not ids:
                    continue
                ids = np.asarray(ids)
                w = TL.falloff(np.linalg.norm(P[ids] - Xm[i], axis=1) / Rp[ids], 1.0)
                k = int(np.argmax(w * push[ids]))
                out[i] = sign * w[k] * (push[ids[k]] + 2e-4) * nrm[ids[k]]   # a hair past the margin
            D[m] = out
            return D
        total += TL._apply_field(st, fld, P, R)
        fixed.append(len(pts))
    left = pokes(st, place, margin)
    if place.get("at") is not None:
        c = np.asarray(place["at"], float)
        left["spots"] = [s for s in left["spots"] if np.linalg.norm(np.asarray(s["at"]) - c) < max(R_given, 0.03)]
    st.invalidate()
    return {"which": which, "moved_points": int(total), "poke_points_found": fixed[0] if fixed else 0,
            "spots_left": left["spots"][:10], "passes": len(fixed)}


HANDLERS = {"cover": cover}
