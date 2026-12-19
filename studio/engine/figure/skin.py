"""Skin touch-up on a figure (BUILD_PLAN_FIGURE 1.5): heal, clone and soften painted on the surface, and one tool for
the commonest fault, blending the skin across a visible line where two parts meet (the head's mesh meeting the
body's at the neck).

Everything is worked out **on the surface**: each texel of the colour picture under the brush is given its place on
the figure (the triangles near the brush are drawn into the picture's texture space, the Studio's own rasteriser),
and the tools look for neighbours by distance on the figure, not in the picture. So a stroke that crosses a picture
seam, or the line between two meshes with two different pictures, works on both sides at once. The result is
written into a copy of the material's base-colour picture (State.images), kept in the figure when it is exported;
the original picture is not changed. Colours are mixed in linear light.

Steps (the same edit list as the shape tools):
    {"tool": "soften", "place": {"path": [...]} | {"at": ...} | {"region": ...}, "numbers": {"radius", "strength", "soft"}}
    {"tool": "clone",  "place": {"at": target, "source": [x, y, z]}, "numbers": {"radius", "strength", "soft"}}
    {"tool": "heal",   "place": {"at": target, "source": [x, y, z]}, "numbers": {...}}
    {"tool": "blend_line", "place": {"parts": ["Head", "Body"]}, "numbers": {"width": 0.02, "strength": 1}}

No Qt here.
"""
from __future__ import annotations

import math

import numpy as np

from ..scan import raster as RA
from . import tools as TL

METHODS = {
    "soften": ("Evening out blotches, harsh shading painted into the skin, a hard edge in the colour.",
               "Blurs real detail too (pores, freckles) at full strength; keep it low on the face."),
    "clone": ("Covering a fault with skin copied from another place on the figure, exactly.",
              "Copies the colour of the source too, so a source in different light leaves a patch; use heal for "
              "that."),
    "heal": ("Covering a spot or a stray mark with the texture of nearby skin while keeping this place's own "
             "colour (the Healing Brush's idea, on the surface).",
             "Needs clean skin to take from within reach; on a large area it repeats the source's detail."),
    "blend_line": ("A visible line where two parts meet (the head's skin meeting the body's at the neck): both "
                   "sides are brought to their common colour, fading out over the chosen width.",
                   "Evens colour and brightness, not texture; a line made by a step in the shape (a gap or a "
                   "ledge) needs the shape tools as well."),
}
TILE = 256


# ====================================================================================================== colour
def _lin(c8):
    c = np.asarray(c8, np.float32) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _srgb8(c):
    c = np.clip(c, 0, 1)
    s = np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)
    return np.clip(s * 255 + 0.5, 0, 255).astype(np.uint8)


def picture(st: "TL.State", image: int) -> np.ndarray:
    """The picture as the edits have left it (a copy is made the first time it is changed)."""
    if image not in st.images:
        st.images[image] = np.array(st.fig.image_array(image), copy=True)
    return st.images[image]


def _current(st, image):
    return st.images[image] if image in st.images else st.fig.image_array(image)


# ====================================================================================================== texels
def coverage(fig, image: int) -> np.ndarray:
    """Which texels of a picture some triangle uses (made once per picture): the rest is the gutter between
    islands, where a change is spread a few texels so filtering does not bring the old colour back at a seam."""
    cache = fig.__dict__.setdefault("_coverage", {})
    if image not in cache:
        H, W = fig.image_array(image).shape[:2]
        tris = np.nonzero(_tri_image(fig) == image)[0]
        cov = np.zeros((H, W), bool)
        for (y0, x0, h, w), sub in _windows(fig, tris, H, W):
            P = fig.UV[fig.T[sub]].reshape(-1, 2) * (W, H) - 0.5 - (x0, y0)
            face, _, _ = RA.rasterize(P, np.zeros(len(P)), np.arange(len(P)).reshape(-1, 3), h, w)
            cov[y0:y0 + h, x0:x0 + w] |= face >= 0
        cache[image] = cov
    return cache[image]


def _tri_image(fig) -> np.ndarray:
    """Per triangle: the image index of its material's base colour picture (-1: none)."""
    if getattr(fig, "_tri_img", None) is None:
        mats = np.unique(fig.tri_material)
        lut = {int(m): (fig.base_colour_image(int(m)) if m >= 0 else None) for m in mats}
        fig._tri_img = np.array([-1 if lut[int(m)] is None else lut[int(m)] for m in fig.tri_material], np.int64)
    return fig._tri_img


def _windows(fig, tris: np.ndarray, H: int, W: int):
    """Triangles grouped by the texture tile their corner falls in, each group with the window that holds it."""
    if not len(tris):
        return []
    uv = fig.UV[fig.T[tris]] * (W, H)                     # (n, 3, 2)
    lo = np.floor(uv.min(1)).astype(np.int64)
    hi = np.ceil(uv.max(1)).astype(np.int64)
    key = (np.clip(lo[:, 1], 0, H - 1) // TILE) * 10000 + np.clip(lo[:, 0], 0, W - 1) // TILE
    out = []
    for k in np.unique(key):
        sel = key == k
        x0, y0 = max(int(lo[sel, 0].min()) - 1, 0), max(int(lo[sel, 1].min()) - 1, 0)
        x1, y1 = min(int(hi[sel, 0].max()) + 2, W), min(int(hi[sel, 1].max()) + 2, H)
        if x1 > x0 and y1 > y0:
            out.append(((y0, x0, y1 - y0, x1 - x0), tris[sel]))
    return out


class Texels:
    """The texels of the pictures under some triangles, each with its place on the figure."""

    def __init__(self, st: "TL.State", tris: np.ndarray):
        fig = st.fig
        timg = _tri_image(fig)
        tris = tris[timg[tris] >= 0]
        self.img, self.y, self.x, self.pos, self.part = [], [], [], [], []
        for image in np.unique(timg[tris]):
            pic = fig.image_array(int(image))
            H, W = pic.shape[:2]
            sub = tris[timg[tris] == image]
            # a triangle drawn with one colour (all its corners at one place in the picture: no area) is that one
            # texel, placed at the triangle's middle
            U = fig.UV[fig.T[sub]] * (W, H)
            area = 0.5 * np.abs((U[:, 1, 0] - U[:, 0, 0]) * (U[:, 2, 1] - U[:, 0, 1])
                                - (U[:, 1, 1] - U[:, 0, 1]) * (U[:, 2, 0] - U[:, 0, 0]))
            flat = area < 0.5
            if flat.any():
                c = U[flat].mean(1)
                fs = sub[flat]
                self.img.append(np.full(len(fs), int(image)))
                self.y.append(np.clip(np.floor(c[:, 1]).astype(np.int64), 0, H - 1))
                self.x.append(np.clip(np.floor(c[:, 0]).astype(np.int64), 0, W - 1))
                self.pos.append(st.X[fig.T[fs]].mean(1))
                self.part.append(fig.tri_part[fs])
            sub = sub[~flat]
            for (y0, x0, h, w), grp in _windows(fig, sub, H, W):
                P = fig.UV[fig.T[grp]].reshape(-1, 2) * (W, H) - 0.5 - (x0, y0)
                face, bary, _ = RA.rasterize(P, np.zeros(len(P)), np.arange(len(P)).reshape(-1, 3), h, w)
                m = face >= 0
                if not m.any():
                    continue
                yy, xx = np.nonzero(m)
                f = grp[face[m]]
                b = bary[m].astype(np.float64)
                pos = (st.X[fig.T[f]] * b[..., None]).sum(1)
                self.img.append(np.full(len(yy), int(image)))
                self.y.append(yy + y0)
                self.x.append(xx + x0)
                self.pos.append(pos)
                self.part.append(fig.tri_part[f])
        cat = (lambda L, d: np.concatenate(L) if L else np.zeros((0,) + d))
        self.img = cat(self.img, ()).astype(np.int64)
        self.y = cat(self.y, ()).astype(np.int64)
        self.x = cat(self.x, ()).astype(np.int64)
        self.pos = cat(self.pos, (3,))
        self.part = cat(self.part, ()).astype(np.int64)
        # one texel used by two triangles (overlapping islands): kept once
        if len(self.img):
            key = (self.img * 1_000_003 + self.y) * 100_003 + self.x
            _, first = np.unique(key, return_index=True)
            for k in ("img", "y", "x", "pos", "part"):
                setattr(self, k, getattr(self, k)[first])
        self.st = st

    def __len__(self):
        return len(self.img)

    def colours(self) -> np.ndarray:
        """Linear RGB of each texel (from the current pictures)."""
        out = np.zeros((len(self), 3), np.float32)
        for image in np.unique(self.img):
            sel = self.img == image
            pic = _current(self.st, int(image))
            out[sel] = _lin(pic[self.y[sel], self.x[sel], :3])
        return out

    def write(self, sel: np.ndarray, lin_rgb: np.ndarray, spread: int = 2) -> int:
        """Write new colours to the selected texels, and spread each change a few texels into the gutter round its
        island so the picture's filtering shows the new colour at the edge."""
        n = 0
        idx = np.nonzero(sel)[0]
        for image in np.unique(self.img[idx]):
            k = idx[self.img[idx] == image]
            pic = picture(self.st, int(image))
            old = _lin(pic[self.y[k], self.x[k], :3])
            new8 = _srgb8(lin_rgb[np.searchsorted(idx, k)])
            pic[self.y[k], self.x[k], :3] = new8
            n += len(k)
            if spread > 0:
                _spread(self.st, int(image), self.y[k], self.x[k], (_lin(new8) - old), spread)
        return n


def _spread(st, image, ys, xs, delta, spread):
    """Carry each change into the uncovered texels (the gutter) round an island's edge, never onto another island.
    Only texels at an edge (an uncovered neighbour one texel away) can reach the gutter, so only they are spread."""
    pic = picture(st, image)
    H, W = pic.shape[:2]
    cov = coverage(st.fig, image)
    edge = np.zeros(len(ys), bool)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        edge |= ~cov[np.clip(ys + dy, 0, H - 1), np.clip(xs + dx, 0, W - 1)]
    if not edge.any():
        return
    ys, xs, delta = ys[edge], xs[edge], delta[edge]
    for dy in range(-spread, spread + 1):
        for dx in range(-spread, spread + 1):
            if dx == 0 and dy == 0:
                continue
            y2, x2 = np.clip(ys + dy, 0, H - 1), np.clip(xs + dx, 0, W - 1)
            ok = ~cov[y2, x2]
            if not ok.any():
                continue
            cur = _lin(pic[y2[ok], x2[ok], :3])
            pic[y2[ok], x2[ok], :3] = _srgb8(cur + delta[ok])


# ====================================================================================================== near
def _tris_near(st: "TL.State", pts: np.ndarray, radius: float, parts=None) -> np.ndarray:
    """Triangles that reach within ``radius`` of any of ``pts``: each judged by its own middle and size, so a dab
    on a finely made face does not drag in the body's big triangles."""
    from scipy.spatial import cKDTree
    fig = st.fig
    P = st.X[fig.T]
    c = P.mean(1)
    rad = np.sqrt(((P - c[:, None]) ** 2).sum(2).max(1))
    pts = np.asarray(pts).reshape(-1, 3)
    if len(pts) == 1:
        d = np.sqrt(((c - pts[0]) ** 2).sum(1))
    else:
        d, _ = cKDTree(pts).query(c, distance_upper_bound=radius + float(rad.max()) + 1e-9)
    sel = d <= radius + rad
    if parts is None:                                     # the parts the brush is on: those right under its middle
        core = d <= 0.5 * radius + rad
        parts = np.unique(fig.tri_part[core & _solid(fig)]) if core.any() else []
    sel &= np.isin(fig.tri_part, parts) & _solid(fig)
    return np.nonzero(sel)[0]


def _solid(fig) -> np.ndarray:
    """Triangles of skin-like materials: not see-through (eye glass, lashes, shadow cards), which map a few small
    triangles onto large pictures and are not skin."""
    if getattr(fig, "_solid", None) is None:
        mats = fig.materials()
        bad = np.array([m.get("alphaMode", "OPAQUE") in ("BLEND", "MASK") for m in mats] + [False])
        tm = np.where(fig.tri_material < 0, len(mats), fig.tri_material)
        fig._solid = ~bad[tm]
    return fig._solid


def _edge_len(fig) -> float:
    if getattr(fig, "_edge", None) is None:
        T = fig.T[:: max(1, len(fig.T) // 20000)]
        fig._edge = float(np.percentile(np.linalg.norm(fig.X[T[:, 0]] - fig.X[T[:, 1]], axis=1), 50)) if len(T) else 0.0
    return fig._edge


def blur3d(pos_q: np.ndarray, pos_s: np.ndarray, col_s: np.ndarray, sigma: float) -> np.ndarray:
    """Each query point's colour as a Gaussian mean (sigma, metres, on the figure) of the source texels round it.
    The sources are first gathered into cells of 3/4 sigma (their mean place and colour, and how many), then each
    query weighs the cells within about 1.9 sigma: linear in the number of texels, and it crosses picture seams and the
    line between two meshes because it works in the figure's space, not the picture's."""
    if not len(pos_q):
        return np.zeros((0, col_s.shape[1]), np.float32)
    cell = max(sigma * 0.75, 1e-6)
    o = pos_s.min(0) - 2 * cell
    ks = np.floor((pos_s - o) / cell).astype(np.int64)
    dims = ks.max(0) + 4
    key = (ks[:, 0] * dims[1] + ks[:, 1]) * dims[2] + ks[:, 2]
    uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    csum = np.zeros((len(uk), col_s.shape[1]))
    psum = np.zeros((len(uk), 3))
    np.add.at(csum, inv, col_s)
    np.add.at(psum, inv, pos_s)
    cmean, pmean = csum / cnt[:, None], psum / cnt[:, None]
    kq = np.floor((pos_q - o) / cell).astype(np.int64)
    num = np.zeros((len(pos_q), col_s.shape[1]))
    den = np.zeros(len(pos_q))
    r = 2
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            for dz in range(-r, r + 1):
                if dx * dx + dy * dy + dz * dz > (r + 0.5) ** 2:
                    continue
                k = ((kq[:, 0] + dx) * dims[1] + (kq[:, 1] + dy)) * dims[2] + (kq[:, 2] + dz)
                ok = (kq[:, 0] + dx >= 0) & (kq[:, 1] + dy >= 0) & (kq[:, 2] + dz >= 0)
                j = np.clip(np.searchsorted(uk, k), 0, len(uk) - 1)
                hit = ok & (uk[j] == k)
                if not hit.any():
                    continue
                jj = j[hit]
                d2 = ((pos_q[hit] - pmean[jj]) ** 2).sum(1)
                w = np.exp(-0.5 * d2 / (sigma * sigma)) * cnt[jj]
                num[hit] += w[:, None] * cmean[jj]
                den[hit] += w
    out = num / np.maximum(den, 1e-12)[:, None]
    lone = den < 1e-12                                     # nothing within reach: the nearest source texel
    if lone.any():
        from scipy.spatial import cKDTree
        _, i = cKDTree(pos_s).query(pos_q[lone])
        out[lone] = col_s[i]
    return out.astype(np.float32)


def _brush(step):
    n = step.get("numbers") or {}
    R = TL._f(n, "radius", 0.02, 1e-4, 1.0)
    k = TL._f(n, "strength", 0.6, 0.0, 1.0)
    soft = TL._f(n, "soft", 0.8, 0.05, 1.0)
    return R, k, soft


def _gauss_mean(pos_q, pos_s, col_s, sigma, k=24):
    """Each query point's colour as a Gaussian-weighted mean of the source texels near it on the surface."""
    from scipy.spatial import cKDTree
    tree = cKDTree(pos_s)
    kk = min(k, len(pos_s))
    d, i = tree.query(pos_q, kk)
    if kk == 1:
        d, i = d[:, None], i[:, None]
    w = np.exp(-0.5 * (d / max(sigma, 1e-9)) ** 2)
    w[:, 0] = np.where(w.sum(1) < 1e-8, 1.0, w[:, 0])      # nothing within reach: the nearest texel
    w /= np.maximum(w.sum(1, keepdims=True), 1e-12)
    return (col_s[i] * w[..., None]).sum(1)


# ====================================================================================================== tools
def soften(st: "TL.State", step: dict) -> dict:
    R, k, soft = _brush(step)
    path = TL._path(st, step.get("place") or {})
    total = 0
    for c in path:
        tx = Texels(st, _tris_near(st, c[None], R * 1.3))         # the blur reaches 0.3 R past the brush
        if not len(tx):
            continue
        d = np.linalg.norm(tx.pos - c, axis=1)
        f = TL.falloff(d / R, soft) * k
        sel = f > 1e-4
        if not sel.any():
            continue
        col = tx.colours()
        blur = blur3d(tx.pos[sel], tx.pos, col, 0.2 * R)
        new = col[sel] * (1 - f[sel, None]) + blur * f[sel, None]
        total += tx.write(sel, new)
    return {"texels": int(total), "dabs": int(len(path))}


def _frame(st, p):
    """(normal, u, v) of the surface at p: its welded smooth normal and two directions along it."""
    from .tools import _welded_positions, local_normals
    fig = st.fig
    Pu = _welded_positions(st)
    used = _used(fig)
    d2 = ((Pu - p) ** 2).sum(1)
    d2[~used] = np.inf                                    # a point no triangle uses has no surface round it
    i = int(np.argmin(d2))
    n = local_normals(fig, Pu, np.array([i]))[0]
    u = np.cross(n, [0.0, 1.0, 0.0])
    if np.linalg.norm(u) < 1e-6:
        u = np.cross(n, [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    return n, u, np.cross(n, u)


def _used(fig) -> np.ndarray:
    """Welded places that some triangle uses."""
    if getattr(fig, "_used_u", None) is None:
        u = np.zeros(fig.U, bool)
        u[fig.TU.ravel()] = True
        fig._used_u = u
    return fig._used_u


def _clone_or_heal(st, step, heal: bool) -> dict:
    """Skin taken from the source and laid on the target along the surface: both places are laid flat on their own
    tangent planes (the same up and side), so a stroke across a curved face takes the source's skin as it lies,
    and the source is looked up in two dimensions (exact and fast; a shifted place in space would fall just off a
    curved surface)."""
    from scipy.spatial import cKDTree
    R, k, soft = _brush(step)
    place = step.get("place") or {}
    if place.get("source") is None:
        raise ValueError(f"{step.get('tool')}: give the source, the place the skin is taken from")
    src0 = np.asarray(place["source"], float).reshape(3)
    path = TL._path(st, {kk: v for kk, v in place.items() if kk != "source"})
    off = src0 - path[0]
    total = 0
    for c in path:
        s = c + off
        tx_t = Texels(st, _tris_near(st, c[None], R * (1.45 if heal else 1.0)))
        tx_s = Texels(st, _tris_near(st, s[None], R * (1.45 if heal else 1.1)))
        if not len(tx_t) or not len(tx_s):
            continue
        d = np.linalg.norm(tx_t.pos - c, axis=1)
        f = TL.falloff(d / R, soft) * k
        sel = f > 1e-4
        if not sel.any():
            continue
        col_t, col_s = tx_t.colours(), tx_s.colours()
        _, ut, vt = _frame(st, c)
        ns, _, _ = _frame(st, s)
        us = ut - (ut @ ns) * ns
        us /= max(np.linalg.norm(us), 1e-12)
        vs = np.cross(ns, us)
        if vs @ vt < 0:
            vs = -vs
        qt = np.c_[(tx_t.pos - c) @ ut, (tx_t.pos - c) @ vt]             # the target laid flat
        qs = np.c_[(tx_s.pos - s) @ us, (tx_s.pos - s) @ vs]             # the source laid flat, the same way
        _, near = cKDTree(qs).query(qt[sel])
        took = col_s[near]
        if heal:                                          # the source's detail on this place's own colour
            z = np.zeros((len(qt), 1))
            low_t = blur3d(np.c_[qt[sel], z[sel]], np.c_[qt, z], col_t, 0.3 * R)
            low_s = blur3d(np.c_[qt[sel], z[sel]], np.c_[qs, np.zeros((len(qs), 1))], col_s, 0.3 * R)
            took = np.clip(low_t * (took / np.maximum(low_s, 1e-4)), 0, 1)
        new = col_t[sel] * (1 - f[sel, None]) + took * f[sel, None]
        total += tx_t.write(sel, new)
    return {"texels": int(total), "dabs": int(len(path)), "offset_m": [round(float(x), 4) for x in off]}


def clone(st, step):
    return _clone_or_heal(st, step, False)


def heal(st, step):
    return _clone_or_heal(st, step, True)


def _parts_named(fig, names) -> list:
    out = []
    for nm in names:
        n = str(nm).lower()
        ks = [k for k, p in enumerate(fig.parts) if p.mesh_name.lower() == n]
        if not ks:
            ks = [k for k, p in enumerate(fig.parts) if n in p.mesh_name.lower()]
        if not ks:
            raise ValueError(f"no part named {nm!r} (parts: {', '.join(sorted({p.mesh_name for p in fig.parts}))})")
        out.append(ks)
    return out


def meeting_line(st, parts_a: list, parts_b: list, reach: float) -> np.ndarray:
    """Where two parts meet: the open edge of each that lies within ``reach`` of the other part's points."""
    from scipy.spatial import cKDTree
    from .tools import _boundary
    fig = st.fig
    bmask, _ = _boundary(fig)
    out = []
    for A, B in ((parts_a, parts_b), (parts_b, parts_a)):
        inA = np.isin(fig.part_of, A)
        inB = np.isin(fig.part_of, B)
        if not inA.any() or not inB.any():
            continue
        # points of A on an open edge that a triangle of A uses
        used = np.zeros(fig.N, bool)
        used[fig.T[np.isin(fig.tri_part, A)].ravel()] = True
        edge = inA & used & bmask[fig.weld]
        if not edge.any():
            continue
        tb = cKDTree(st.X[inB & np.isin(np.arange(fig.N), np.unique(fig.T[np.isin(fig.tri_part, B)]))])
        d, _ = tb.query(st.X[edge], distance_upper_bound=reach)
        out.append(st.X[edge][np.isfinite(d)])
    return np.concatenate(out) if out else np.zeros((0, 3))


def blend_line(st: "TL.State", step: dict) -> dict:
    """Both sides of the line where two parts meet brought to their common colour: along the line, each side's
    colour next to the line is measured (and smoothed along the line), the target is their mean, and each texel
    within ``width`` of the line is multiplied towards it, fully at the line, fading to nothing at ``width``."""
    from scipy.spatial import cKDTree
    fig = st.fig
    n = step.get("numbers") or {}
    w = TL._f(n, "width", 0.04, 0.002, 0.2)
    k = TL._f(n, "strength", 1.0, 0.0, 1.0)
    names = (step.get("place") or {}).get("parts") or ["head", "body"]
    if len(names) != 2:
        raise ValueError("blend_line: two parts, e.g. ['Head', 'Body']")
    A, B = _parts_named(fig, names)
    line = meeting_line(st, A, B, max(0.75 * w, 0.01))
    if len(line) < 3:
        raise ValueError(f"blend_line: {names[0]} and {names[1]} do not meet on this figure (no open edge of one "
                         f"lies near the other)")
    tx = Texels(st, _tris_near(st, line, w, A + B))
    if not len(tx):
        raise ValueError("blend_line: the parts that meet there have no colour picture")
    tl = cKDTree(line)
    d, near = tl.query(tx.pos)
    side_a = np.isin(tx.part, A)
    col = tx.colours()
    # each side's colour beside the line, per line point (texels within w/3 of it), then smoothed along the line
    close = d < max(w / 3, 1.5 * _edge_len(fig))
    cA = np.full((len(line), 3), np.nan)
    cB = np.full((len(line), 3), np.nan)
    for side, C in ((side_a, cA), (~side_a, cB)):
        sel = close & side
        if sel.sum() < 3:
            raise ValueError("blend_line: too few texels on one side of the line to measure its colour")
        tree = cKDTree(tx.pos[sel])
        nb = tree.query_ball_point(line, max(1.5 * w, 0.01))
        cs = col[sel]
        for i, lst in enumerate(nb):
            if lst:
                C[i] = cs[lst].mean(0)
    for C in (cA, cB):                                    # gaps along the line: the nearest measured point's
        bad = np.isnan(C[:, 0])
        if bad.all():
            raise ValueError("blend_line: one side's colour could not be measured")
        if bad.any():
            t2 = cKDTree(line[~bad])
            _, j = t2.query(line[bad])
            C[bad] = C[~bad][j]
    target = 0.5 * (cA + cB)
    fall = (1.0 - TL._smoothstep(d / w)) * k
    sel = fall > 1e-4
    own = np.where(side_a[:, None], cA[near], cB[near])
    gain = np.clip(target[near] / np.maximum(own, 1e-4), 0.5, 2.0)
    new = col * (1.0 + fall[:, None] * (gain - 1.0))
    wrote = tx.write(sel, new[sel])
    before = float(np.abs(cA - cB).mean())
    return {"texels": int(wrote), "line_points": int(len(line)), "width_m": w,
            "difference_before": round(before, 4), "parts": list(names)}


HANDLERS = {"heal": heal, "clone": clone, "soften": soften, "blend_line": blend_line}
