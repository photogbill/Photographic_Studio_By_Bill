"""Even the seams of a skin picture (BUILD_PLAN_MEND.md M1, ``even_seams``).

The hard colour edges Check finds on a part's sheet (sheet.py: a step of 14 in CIELAB within 3 texels, longer than
20 mm), and the picture seams where two islands of the sheet (or two parts' sheets, the head's and the body's at the
neck) meet on the figure with different colours, are taken out by a **low-frequency correction solved in the
gradient domain** (Pérez, Gangnet and Blake 2003), with the texels on the two sides of a seam tied as one (Liu,
Ferguson, Jacobson and Gingold 2017):

    the picture O = I + C, where C is the correction, is asked to keep I's own gradients everywhere, except across
    a hard edge (only I's fine detail is kept there: its smooth step is dropped) and across a seam (the two sides'
    smooth colours are asked to agree). C is found only within ``reach`` mm of those places and is held at 0 beyond,
    so it fades out over the reach on both sides; it is smooth except where it has to jump.

C is solved at most MEND_MAX texels wide (it is smooth) and added to the picture at its own size, so pores, lines and
fine detail are kept exactly: only the correction is smooth. Hair-like features (much darker than the skin and
textured: brows, a moustache, lashes) are held as they are (sheet.features), as are the finger ends (their nails). Every number is
measured on the sheet before and after (the same rule as Check), so the step says what it changed.

No Qt here.
"""
from __future__ import annotations

import numpy as np

from . import sheet as SH

MEND_MAX = 1024          # the correction is solved at most this wide (it is smooth)
SEAM_DE = 3.0            # a picture seam whose two sides' smooth colours differ by more than this is evened
EPS = 1e-4

METHODS = {
    "even_seams": ("Hard patch edges and picture seams in a skin picture (a pale patch, a blend that tore, the line "
                   "where the head's picture meets the body's): the step is taken out by a smooth correction that "
                   "fades over the reach on both sides, the fine detail (pores, lines) kept exactly.",
                   "Evens colour, not texture: a patch whose texture differs (blurred skin beside sharp) still shows. "
                   "Features much darker than the skin (brows, a moustache) are held, so an edge along one stays; "
                   "an edge between two real colours (a lip line that is too hard) is evened too if named."),
}


# ====================================================================================================== places
def _names(st, place: dict) -> list:
    fig = st.fig
    if place.get("part"):
        return [str(place["part"])]
    if place.get("parts"):
        return [str(x) for x in place["parts"]]
    if place.get("edges"):
        return sorted({str(e.get("part")) for e in place["edges"] if e.get("part")})
    names = SH.skin_parts(fig)
    if place.get("region"):
        from . import regions as RG
        regs = st.regions()
        want = RG.resolve(place["region"], regs)
        w = sum(regs.weight(r) for r in want)
        keep = []
        for nm in names:
            tris = SH.triangles_of(fig, nm)
            if float(np.mean(w[fig.T[tris][:, 0]] > 0.3)) > 0.02:
                keep.append(nm)
        names = keep
    if not names:
        raise ValueError("even_seams: no skin part with a colour picture there (name one with 'part')")
    return names


def _region_mask(st, sh: "SH.Sheet", region) -> np.ndarray:
    if not region:
        return sh.cover
    from . import regions as RG
    regs = st.regions()
    w = sum(regs.weight(r) for r in RG.resolve(region, regs))
    out = np.zeros_like(sh.cover)
    tris = sh.tris[sh.face[sh.cover]]
    out[sh.cover] = w[st.fig.T[tris][:, 0]] > 0.3
    return out


def _pool(mask: np.ndarray, shape: tuple) -> np.ndarray:
    """A mask at the work size brought to another size (any texel set in a cell sets the cell)."""
    from PIL import Image
    im = Image.fromarray(mask.astype(np.uint8) * 255).resize((shape[1], shape[0]), Image.BOX)
    return np.asarray(im) > 0


def _grow(lab: np.ndarray, cov: np.ndarray, seed: np.ndarray) -> np.ndarray:
    """The whole of each edge the rule found: the rule's texels are only where the step passes 14 (noise breaks a real
    step into pieces), so the edge is grown along every texel stepping by more than half that, joined to it
    (hysteresis, as Canny's edge finder does)."""
    from scipy import ndimage as nd
    if not seed.any():
        return seed
    h, w = cov.shape
    r = SH.REACH
    st_ = np.zeros((h, w), np.float32)
    dx = np.zeros((h, w), np.float32)
    dy = np.zeros((h, w), np.float32)
    if w > r:
        dx[:, :w - r] = np.linalg.norm(lab[:, r:] - lab[:, :w - r], axis=2) * (cov[:, :w - r] & cov[:, r:])
    if h > r:
        dy[:h - r] = np.linalg.norm(lab[r:] - lab[:h - r], axis=2) * (cov[:h - r] & cov[r:])
    st_ = np.maximum(dx, dy)
    weak = (st_ > 0.5 * SH.STEP_DE) & cov
    weak = nd.binary_dilation(weak, iterations=1) & cov
    lab_, n = nd.label(weak | seed, structure=np.ones((3, 3), int))
    keep = np.unique(lab_[seed])
    keep = keep[keep > 0]
    return np.isin(lab_, keep) & cov


def _blur_in(lab: np.ndarray, cover: np.ndarray, sigma: float) -> np.ndarray:
    """A Gaussian blur that only mixes covered texels (normalised), so the gutter's colour never leaks in."""
    from scipy import ndimage as nd
    w = nd.gaussian_filter(cover.astype(np.float32), sigma)
    out = np.empty_like(lab)
    for c in range(3):
        out[..., c] = nd.gaussian_filter(np.where(cover, lab[..., c], 0).astype(np.float32), sigma) / np.maximum(w, 1e-6)
    return out


# ====================================================================================================== the tool
def even_seams(st, step: dict) -> dict:
    from scipy import ndimage as nd
    from scipy.sparse import coo_matrix, identity
    from scipy.sparse.linalg import splu
    from scipy.spatial import cKDTree
    from . import tools as TL
    n = step.get("numbers") or {}
    place = step.get("place") or {}
    k = TL._f(n, "strength", 1.0, 0.0, 1.0)
    reach = TL._f(n, "reach", 12.0, 1.0, 100.0)                    # mm
    do_seams = bool(n.get("seams", True))
    do_edges = bool(n.get("edges", True))
    protect = place.get("protect")
    names = _names(st, place)
    region = place.get("region")
    fig = st.fig
    # ---- the rule before, at the work size, and the long edges to take out
    before, sheets = {}, []
    for nm in names:
        r = SH.measure(st, nm, protect=protect)
        before[nm] = r
        sh_w = r["sheet"]
        long_ = r["_long"] & _region_mask(st, sh_w, region) if do_edges else np.zeros_like(r["_long"])
        if place.get("edges"):                         # only the edges a check file names (their boxes)
            keep = np.zeros_like(long_)
            for e in place["edges"]:
                if str(e.get("part")) != nm or not e.get("box_share"):
                    continue
                x0, y0, x1, y1 = e["box_share"]
                H, W = long_.shape
                keep[int(y0 * H) - 2:int(np.ceil(y1 * H)) + 2, int(x0 * W) - 2:int(np.ceil(x1 * W)) + 2] = True
            long_ &= keep
        sh = SH.Sheet(st, sh_w.tris, nm, MEND_MAX)
        sheets.append((nm, sh, long_))
    # ---- per sheet at the mend size: colour, cover, features held, the edge zones
    data = []
    off = 0
    for nm, sh, long_w in sheets:
        lab = sh.lab()
        cov = sh.cover
        skin = before[nm]["skin_lab"]
        held = sh.protect_mask(protect)
        held |= SH.features(lab, cov, skin, 3)     # hair-like features: much darker than the skin, and textured
        zone_core = _grow(lab, cov, _pool(long_w, cov.shape) & cov) & ~held
        B = _blur_in(lab, cov, 1.5)
        mm = np.where(np.isfinite(sh.mm), sh.mm, np.nan)
        mm_med = float(np.nanmedian(mm)) if np.isfinite(mm).any() else 1.0
        data.append({"name": nm, "sh": sh, "lab": lab, "cov": cov, "held": held, "core": zone_core, "B": B,
                     "mm": mm_med, "off": 0, "seam": np.zeros_like(cov)})
    # ---- seams: border texels of one island against the same place on another island or another part's sheet
    pairs_seam = []
    if do_seams:
        pts, owner, yy, xx, isl = [], [], [], [], []
        for di, d in enumerate(data):
            cov = d["cov"]
            lab_isl, _ = nd.label(cov, structure=np.ones((3, 3), int))
            d["isl"] = lab_isl
            border = cov & ~nd.binary_erosion(cov, structure=np.ones((3, 3), bool), border_value=0)
            region_m = _region_mask(st, d["sh"], region)
            ys, xs, pos = d["sh"].positions(border & region_m)
            pts.append(pos)
            owner.append(np.full(len(ys), di))
            yy.append(ys)
            xx.append(xs)
            isl.append(lab_isl[ys, xs])
        if pts and sum(len(p) for p in pts):
            P = np.concatenate(pts)
            O = np.concatenate(owner)
            Y = np.concatenate(yy)
            Xc = np.concatenate(xx)
            I = np.concatenate(isl)
            tree = cKDTree(P)
            tol = 1.6e-3 * max(d["mm"] for d in data)
            dd, jj = tree.query(P, k=8, distance_upper_bound=tol)
            for a in range(len(P)):
                for b, dist in zip(jj[a], dd[a]):
                    if not np.isfinite(dist) or b == a or b >= len(P) or b < a:
                        continue
                    if O[a] == O[b] and (I[a] == I[b] or abs(int(Y[a]) - int(Y[b])) + abs(int(Xc[a]) - int(Xc[b])) < 6):
                        continue
                    pairs_seam.append((a, b))
                    break
            # keep the seams whose two sides differ
            keep = []
            for a, b in pairs_seam:
                ca = data[O[a]]["B"][Y[a], Xc[a]]
                cb = data[O[b]]["B"][Y[b], Xc[b]]
                if float(np.linalg.norm(ca - cb)) > SEAM_DE and not data[O[a]]["held"][Y[a], Xc[a]] \
                        and not data[O[b]]["held"][Y[b], Xc[b]]:
                    keep.append((O[a], Y[a], Xc[a], O[b], Y[b], Xc[b]))
            pairs_seam = keep
            for oa, ya, xa, ob, yb, xb in pairs_seam:
                data[oa]["seam"][ya, xa] = True
                data[ob]["seam"][yb, xb] = True
    # ---- unknowns: within the reach of an edge or a seam, on the cover, not held
    total = 0
    for d in data:
        tgt = d["core"] | d["seam"]
        if tgt.any():
            dist = nd.distance_transform_edt(~tgt) * d["mm"]
            band = (dist <= reach) & d["cov"] & ~d["held"]
        else:
            band = np.zeros_like(d["cov"])
        d["band"] = band
        d["index"] = np.full(band.shape, -1, np.int64)
        d["index"][band] = np.arange(int(band.sum())) + total
        d["zone"] = nd.binary_dilation(d["core"], iterations=1) & d["cov"]
        total += int(band.sum())
    out = {"parts": names, "reach_mm": reach, "strength": k, "seam_pairs": len(pairs_seam),
           "edges_taken": {d["name"]: int(before[d["name"]].get("long_edges", 0)) for d in data},
           "solved_texels": total}
    if total == 0:
        out["note"] = "nothing to even: no hard edge over the limit and no picture seam with differing sides there"
        out["before"] = {nm: before[nm]["longest_mm"] for nm in names}
        out["after"] = out["before"]
        return out
    # ---- the equations: one per neighbour pair (and per seam pair), in C (the correction)
    rows, cols, vals, rhs = [], [], [], []
    r = 0
    for d in data:
        idx, cov, held, lab, B, zone = d["index"], d["cov"], d["held"], d["lab"], d["B"], d["zone"]
        H, W = cov.shape
        for dy, dx in ((0, 1), (1, 0)):
            pa = (slice(0, H - dy), slice(0, W - dx))
            pb = (slice(dy, H), slice(dx, W))
            ia, ib = idx[pa], idx[pb]
            use = (cov[pa] & cov[pb]) & ((ia >= 0) | (ib >= 0)) & ~held[pa] & ~held[pb]
            if not use.any():
                continue
            ya, xa = np.nonzero(use)
            a, b = ia[ya, xa], ib[ya, xa]
            inz = zone[pa][ya, xa] | zone[pb][ya, xa]
            # h = desired (C_a - C_b): 0 off the edges; across an edge, minus the step itself (the coarse picture
            # is flat across it; the fine pass below puts the detail back right up to the edge)
            h = np.zeros((len(a), 3), np.float32)
            if inz.any():
                h[inz] = -(lab[pa][ya[inz], xa[inz]] - lab[pb][ya[inz], xa[inz]])
            nr = len(a)
            ri = np.arange(r, r + nr)
            ma = a >= 0
            mb = b >= 0
            rows += [ri[ma], ri[mb]]
            cols += [a[ma], b[mb]]
            vals += [np.ones(ma.sum()), -np.ones(mb.sum())]
            rhs.append(h)
            r += nr
    if pairs_seam:
        sa, sb, hs = [], [], []
        for oa, ya, xa, ob, yb, xb in pairs_seam:
            ia, ib = data[oa]["index"][ya, xa], data[ob]["index"][yb, xb]
            if ia < 0 and ib < 0:
                continue
            sa.append(ia)
            sb.append(ib)
            hs.append(-(data[oa]["B"][ya, xa] - data[ob]["B"][yb, xb]))
        if sa:
            sa, sb = np.array(sa), np.array(sb)
            ri = np.arange(r, r + len(sa))
            w = 2.0
            rows += [ri[sa >= 0], ri[sb >= 0]]
            cols += [sa[sa >= 0], sb[sb >= 0]]
            vals += [np.full((sa >= 0).sum(), w), np.full((sb >= 0).sum(), -w)]
            rhs.append(w * np.array(hs, np.float32))
            r += len(sa)
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(r, total)).tocsr()
    h = np.concatenate(rhs).astype(np.float64)
    Nm = (A.T @ A + EPS * identity(total)).tocsc()
    lu = splu(Nm)
    C = np.stack([lu.solve(A.T @ h[:, c]) for c in range(3)], 1).astype(np.float32)
    # ---- written into each picture at its own size: the smooth correction brought up, then a fine pass in a narrow
    # strip along each edge at the picture's own size, so the step is cancelled exactly where it is
    from .skin import picture
    from PIL import Image
    changed = {}
    for d in data:
        sh = d["sh"]
        corr = np.zeros(d["cov"].shape + (3,), np.float32)
        corr[d["band"]] = C[d["index"][d["band"]]]
        if not np.abs(corr).max() > 0.05:
            continue
        _, (iy, ix) = nd.distance_transform_edt(~d["band"], return_indices=True)
        near = nd.distance_transform_edt(~d["band"]) <= 3
        spread = near & ~d["band"]
        corr[spread] = corr[iy[spread], ix[spread]]
        pic = picture(st, sh.image)
        H0, W0 = pic.shape[:2]
        up = np.stack([np.asarray(Image.fromarray(corr[..., c]).resize((W0, H0), Image.BILINEAR)) for c in range(3)], -1)
        lab0 = SH.srgb_to_lab(pic[..., :3])
        new = lab0 + up
        core_w = [x for x in sheets if x[0] == d["name"]][0][2]
        if core_w.any():
            new = _fine(st, sh, lab0, new, core_w, d["held"], protect)
        delta = (new - lab0) * k
        live = np.abs(delta).max(2) > 0.05
        ys, xs = np.nonzero(live)
        pic[ys, xs, :3] = SH.lab_to_srgb8(lab0[ys, xs] + delta[ys, xs])
        changed[d["name"]] = {"texels": int(len(ys)), "largest_change_de":
                              round(float(np.linalg.norm(delta[live], axis=1).max()), 1) if len(ys) else 0.0}
    out["changed"] = changed
    after = {nm: SH.measure(st, nm, protect=protect) for nm in names}
    out["before"] = {nm: {"longest_edge_mm": before[nm]["longest_mm"], "edges_over_limit": before[nm].get("long_edges", 0)}
                     for nm in names}
    out["after"] = {nm: {"longest_edge_mm": after[nm]["longest_mm"], "edges_over_limit": after[nm].get("long_edges", 0)}
                    for nm in names}
    out["how"] = "measured"
    return out


def _fine(st, sh, lab0, base, core_w, held_m, protect) -> np.ndarray:
    """At the picture's own size, in a strip a few texels round each long edge: the picture is asked to keep the
    gradients of ``base`` (the picture with the smooth correction) except across the edge itself, where it is asked
    to be flat; ``base`` holds at the strip's edge. Returns the new picture (CIELAB) everywhere."""
    from scipy import ndimage as nd
    from scipy.sparse import coo_matrix, identity
    from scipy.sparse.linalg import splu
    H0, W0 = lab0.shape[:2]
    full = SH.Sheet(st, sh.tris, sh.name, max(H0, W0))
    cov = full.cover
    def up(m):
        from PIL import Image
        return np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((W0, H0), Image.NEAREST)) > 0
    f = max(W0 / core_w.shape[1], 1.0)
    core = nd.binary_dilation(up(core_w), iterations=max(1, int(round(f * 1.5)))) & cov
    held = up(held_m) & cov
    strip = nd.binary_dilation(core, iterations=int(round(4 * f))) & cov & ~held
    if not strip.any():
        return base
    idx = np.full((H0, W0), -1, np.int64)
    nU = int(strip.sum())
    idx[strip] = np.arange(nU)
    rows, cols, vals, rhs = [], [], [], []
    r = 0
    for dy, dx in ((0, 1), (1, 0)):
        pa = (slice(0, H0 - dy), slice(0, W0 - dx))
        pb = (slice(dy, H0), slice(dx, W0))
        ia, ib = idx[pa], idx[pb]
        use = cov[pa] & cov[pb] & ((ia >= 0) | (ib >= 0)) & ~held[pa] & ~held[pb]
        ya, xa = np.nonzero(use)
        a, b = ia[ya, xa], ib[ya, xa]
        flat = core[pa][ya, xa] | core[pb][ya, xa]
        g = base[pa][ya, xa] - base[pb][ya, xa]
        g[flat] = 0.0
        # known ends move to the right-hand side
        ka, kb = a < 0, b < 0
        g[ka] += -base[pa][ya[ka], xa[ka]]
        g[kb] += base[pb][ya[kb], xa[kb]]
        ri = np.arange(r, r + len(a))
        rows += [ri[~ka], ri[~kb]]
        cols += [a[~ka], b[~kb]]
        vals += [np.ones((~ka).sum()), -np.ones((~kb).sum())]
        rhs.append(g)
        r += len(a)
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(r, nU)).tocsr()
    h = np.concatenate(rhs).astype(np.float64)
    lu = splu((A.T @ A + EPS * identity(nU)).tocsc())
    out = base.copy()
    ys, xs = np.nonzero(strip)
    for c in range(3):
        out[ys, xs, c] = lu.solve(A.T @ h[:, c] + EPS * base[ys, xs, c])
    return out


HANDLERS = {"even_seams": even_seams}
