"""Heal with its source found by itself (BUILD_PLAN_MEND.md M2, ``heal_auto``; on the command line ``--tool
heal_auto``).

``heal`` (skin.py) covers a spot with the texture of other skin while keeping the spot's own colour, but its source
is chosen by hand. Here the source is found: the nearest stretch of the same part's skin that faces the same way
(its normal within 25 degrees), is about as light as the skin round the spot, and lies outside every hard edge the
rule finds (sheet.py), at two to six of the spot's radii away. Then ``heal`` is run there.

    {"tool": "heal_auto", "place": {"at": [x, y, z]} | {"part": "Body/Hands_skin"} (every spot the rule finds on it),
                          "numbers": {"radius": m (0: from the spot's size), "strength": 0..1}}

No Qt here.
"""
from __future__ import annotations

import numpy as np

from . import sheet as SH
from . import tools as TL

METHODS = {
    "heal_auto": ("A small mark on the skin (a pale spot on a palm, a stray mark the bake left): healed from clean "
                  "skin nearby that faces the same way and is as light, found by itself; with a part, every spot the "
                  "hard-edge rule finds on it.",
                  "Needs clean skin within a few of the spot's radii; a mark as large as the skin round it (a patch) "
                  "is even_seams's work. The healed place takes the source's texture, so a freckled source brings "
                  "freckles."),
}


def _spots_on(st, name: str) -> list:
    """Every long hard edge on a part (not along a feature): its middle on the figure and its size."""
    r = SH.measure(st, name)
    sh = r["sheet"]
    out = []
    for e in r["edges"]:
        if e["on_feature"]:
            continue
        m = (r["_chain"] == e["chain"]) & r["_edge"]
        ys, xs, pos = sh.positions(m)
        if not len(pos):
            continue
        c = pos.mean(0)
        R = max(float(np.linalg.norm(pos - c, axis=1).max()) * 1.4, 0.004)
        out.append((c, R, name))
    return out, r


def _source(st, c: np.ndarray, R: float, name: str, edges_r: dict) -> np.ndarray | None:
    from scipy import ndimage as nd
    from .skin import _frame
    sh = edges_r["sheet"]
    lab = sh.lab()
    Lb = nd.uniform_filter(lab[..., 0], 5)
    bad = nd.binary_dilation(edges_r["_edge"], iterations=6) | edges_r.get("_feature", np.zeros_like(sh.cover))
    ys, xs, pos = sh.positions(sh.inner & ~bad)
    if not len(pos):
        return None
    d = np.linalg.norm(pos - c, axis=1)
    ring = (d > 1.2 * R) & (d < 2.0 * R)
    if not ring.any():
        return None
    L_ring = float(np.median(Lb[ys[ring], xs[ring]]))
    n_c, _, _ = _frame(st, c)
    cand = np.nonzero((d >= 2.0 * R) & (d <= 6.0 * R))[0]
    if not len(cand):
        return None
    cand = cand[:: max(1, len(cand) // 400)]
    best, score = None, np.inf
    for i in cand:
        n_s, _, _ = _frame(st, pos[i])
        if float(n_s @ n_c) < 0.9:
            continue
        sc = abs(float(Lb[ys[i], xs[i]]) - L_ring) + 2.0 * d[i] / R
        if sc < score:
            best, score = pos[i], sc
    return best


def heal_auto(st, step: dict) -> dict:
    from .skin import heal
    n = step.get("numbers") or {}
    place = step.get("place") or {}
    k = TL._f(n, "strength", 0.9, 0.0, 1.0)
    R0 = TL._f(n, "radius", 0.0, 0.0, 0.2)
    spots, cache = [], {}
    if not place.get("part") and place.get("parts"):
        place = dict(place, part=place["parts"][0])
    if place.get("at") is not None:
        c = np.asarray(place["at"], float).reshape(3)
        names = [place["part"]] if place.get("part") else SH.skin_parts(st.fig)
        # the part under the point
        best = None
        for nm in names:
            tris = SH.triangles_of(st.fig, nm)
            d = float(np.linalg.norm(st.X[st.fig.T[tris]].mean(1) - c, axis=1).min())
            if best is None or d < best[0]:
                best = (d, nm)
        nm = best[1]
        r = SH.measure(st, nm)
        cache[nm] = r
        spots.append((c, R0 or 0.01, nm))
    else:
        names = [place["part"]] if place.get("part") else SH.skin_parts(st.fig)
        for nm in names:
            s, r = _spots_on(st, nm)
            cache[nm] = r
            spots += s
    healed = []
    for c, R, nm in spots:
        R = R0 or R
        src = _source(st, c, R, nm, cache[nm])
        if src is None:
            healed.append({"at": [round(float(x), 4) for x in c], "radius_m": round(R, 4),
                           "note": "no clean skin facing the same way within reach: not healed"})
            continue
        r = heal(st, {"tool": "heal", "place": {"at": [float(x) for x in c], "source": [float(x) for x in src]},
                      "numbers": {"radius": R, "strength": k, "soft": 0.7}})
        healed.append({"at": [round(float(x), 4) for x in c], "radius_m": round(R, 4),
                       "source": [round(float(x), 4) for x in src], "texels": r.get("texels", 0)})
    after = {nm: SH.measure(st, nm)["longest_mm"] for nm in cache}
    return {"spots": healed, "before": {nm: r["longest_mm"] for nm, r in cache.items()}, "after": after,
            "how": "measured"}


HANDLERS = {"heal_auto": heal_auto}
