"""Stills of a figure from fixed views, drawn without a window or a graphics card (BUILD_PLAN_FIGURE 0.4 item 11):
the Studio's own rasteriser (scan/raster.py), the figure's base-colour pictures, and a simple key, fill and rim
light, so the command line, the MCP connector and the job queue can always show what an edit did.

    VIEWS     front, side (the figure's left), back, three-quarter, and "close" on a region (its front three-quarter)
    sheet()   several views in one picture, each labelled
    pair()    the same view before and after, with a third panel showing what moved (cyan, brighter = moved more)

Clear and see-through materials (glass of the eyes, eyelashes, shadows painted on cards) are left out of a still:
they need a blending renderer and add nothing to judging a shape. No Qt here.
"""
from __future__ import annotations

import numpy as np

from ..scan import raster as RA
from . import regions as RG

VIEWS = ("front", "side", "back", "three_quarter", "close")
LABELS = {"front": "Front", "side": "Side", "back": "Back", "three_quarter": "Three-quarter", "close": "Close"}
BG_TOP = np.array([0.105, 0.115, 0.135])
BG_BOT = np.array([0.045, 0.05, 0.06])
CYAN = np.array([0x22, 0xD3, 0xEE]) / 255.0


def _srgb_to_lin(c):
    c = np.asarray(c, np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _lin_to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def _opaque_triangles(fig) -> np.ndarray:
    """Triangles of opaque materials (and of none)."""
    mats = fig.materials()
    skip = np.zeros(len(mats) + 1, bool)
    for i, m in enumerate(mats):
        mode = m.get("alphaMode", "OPAQUE")
        f = (m.get("pbrMetallicRoughness") or {}).get("baseColorFactor", [1, 1, 1, 1])
        if mode == "BLEND" or mode == "MASK" or (len(f) > 3 and f[3] < 0.99):
            skip[i] = True
    tm = np.where(fig.tri_material < 0, len(mats), fig.tri_material)
    return ~skip[tm]


def camera(view: str, lo: np.ndarray, hi: np.ndarray, front: int, size: int, margin: float = 1.12,
           fov_deg: float = 18.0):
    """(R, t, f, cx, cy) framing a box from a named view. The eye looks at the box from far enough that the box
    fits with a margin."""
    c = 0.5 * (lo + hi)
    ang = {"front": 0.0, "side": 90.0, "back": 180.0, "three_quarter": 40.0, "close": 30.0}[view]
    a = np.radians(ang)
    fwd = np.array([0.0, 0.0, float(front)])
    left = np.array([float(front), 0.0, 0.0])            # the figure's own left
    d = np.cos(a) * fwd + np.sin(a) * left
    elev = np.radians(6.0 if view != "close" else 4.0)
    d = np.cos(elev) * d + np.sin(elev) * np.array([0.0, 1.0, 0.0])
    ext = hi - lo
    half = 0.5 * max(ext[1], np.hypot(ext[0], ext[2])) * margin
    f = size / (2 * np.tan(np.radians(fov_deg) / 2))
    dist = half / np.tan(np.radians(fov_deg) / 2) + 0.5 * float(np.linalg.norm(ext))
    eye = c + d * dist
    zc = (c - eye) / np.linalg.norm(c - eye)
    up = np.array([0.0, 1.0, 0.0])
    xc = np.cross(zc, up)
    xc /= np.linalg.norm(xc)
    yc = np.cross(zc, xc)
    R = np.stack([xc, yc, zc])
    return R, -R @ eye, f, (size - 1) / 2, (size - 1) / 2


def _normals(fig, X):
    from .glb import smooth_normals
    Nu = smooth_normals(X, fig.weld, fig.U, fig.TU)
    return Nu[fig.weld]


def draw(fig, X: np.ndarray, view: str = "front", size: int = 640, box=None, front: int = 1, tint=None,
         textured: bool = True, images: dict | None = None) -> np.ndarray:
    """One still (size x size x 3 uint8). ``box``: (lo, hi) to frame (default the whole figure). ``tint``: per
    point 0..1, shown as cyan over the colour (what moved). ``images``: edited pictures (image index -> array) to
    draw with instead of the figure's own."""
    keep = _opaque_triangles(fig)
    T = fig.T[keep]
    tmat = fig.tri_material[keep]
    lo, hi = (X.min(0), X.max(0)) if box is None else box
    R, t, f, cx, cy = camera(view, np.asarray(lo, float), np.asarray(hi, float), front, size)
    P, z = RA.project(X, R, t, f, cx, cy)
    face, bary, _ = RA.rasterize(P, z, T, size, size)
    yy = np.linspace(0, 1, size)[:, None, None]
    img = (BG_TOP * (1 - yy) + BG_BOT * yy) * np.ones((1, size, 1))
    m = face >= 0
    if not m.any():
        return (np.clip(img, 0, 1) * 255).astype(np.uint8)
    fi = face[m]
    tri = T[fi]
    w = bary[m].astype(np.float64)
    N = _normals(fig, X)
    n = (N[tri] * w[..., None]).sum(1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    # albedo: the material's base colour picture at the texture coordinates, else its factor, else clay
    alb = np.full((len(fi), 3), 0.72)
    mats = fig.materials()
    tm = tmat[fi]
    if textured:
        uv = (fig.UV[tri] * w[..., None]).sum(1)
        for mi in np.unique(tm):
            sel = tm == mi
            if mi < 0:
                continue
            pbr = mats[mi].get("pbrMetallicRoughness") or {}
            fac = np.asarray((pbr.get("baseColorFactor") or [1, 1, 1, 1])[:3], float)
            im = fig.base_colour_image(int(mi))
            if im is not None:
                try:
                    pic = images[im] if images and im in images else fig.image_array(im)
                except Exception:                         # noqa: BLE001  (a picture that will not open: clay)
                    pic = None
                if pic is not None:
                    h, wd = pic.shape[:2]
                    u = np.mod(uv[sel, 0], 1.0) * (wd - 1)
                    v = np.mod(uv[sel, 1], 1.0) * (h - 1)
                    px = pic[np.clip(np.round(v).astype(int), 0, h - 1), np.clip(np.round(u).astype(int), 0, wd - 1),
                             :3].astype(np.float32) / 255.0
                    alb[sel] = _srgb_to_lin(px) * fac
                    continue
            alb[sel] = fac if pbr.get("baseColorFactor") else 0.72
    else:
        alb[:] = 0.6
    # light: a warm key from above front-left, a cool fill, a rim from behind, a little ambient
    fwd = np.array([0.0, 0.0, float(front)])
    left = np.array([float(front), 0.0, 0.0])
    up = np.array([0.0, 1.0, 0.0])

    def unit(v):
        return v / np.linalg.norm(v)
    key = unit(0.55 * fwd + 0.45 * left + 0.6 * up)
    fill = unit(0.7 * fwd - 0.6 * left + 0.1 * up)
    view_dir = -R[2]                                      # towards the eye
    nd = np.where((n @ view_dir)[:, None] < 0, -n, n)     # see both faces of thin, open surfaces
    lit = (0.22 + 0.85 * np.clip(nd @ key, 0, 1)[:, None] * np.array([1.0, 0.96, 0.9])
           + 0.25 * np.clip(nd @ fill, 0, 1)[:, None] * np.array([0.85, 0.9, 1.0]))
    rim = np.clip(1.0 - np.abs(nd @ view_dir), 0, 1) ** 3
    col = alb * lit + 0.18 * rim[:, None]
    if tint is not None:
        tv = (np.asarray(tint, float)[tri] * w).sum(1)
        a = np.clip(tv, 0, 1)[:, None] * 0.75
        col = col * (1 - a) + _srgb_to_lin(CYAN)[None] * a
    out = _lin_to_srgb(col)
    img[m] = out
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def region_box(fig, X, regs, region: str, pad: float = 0.35):
    """The box round a region's points (padded by ``pad`` of its size, at least 6 cm across)."""
    names = RG.resolve(region, regs)
    w = np.zeros(len(X))
    for r in names:
        w = np.maximum(w, regs.weight(r))
    sel = w > 0.5 * max(float(w.max()), 1e-6)
    if not sel.any():
        raise ValueError(f"the region {region} has no points on this figure")
    lo, hi = X[sel].min(0), X[sel].max(0)
    c = 0.5 * (lo + hi)
    half = np.maximum(0.5 * (hi - lo) * (1 + pad), 0.03)
    return c - half, c + half


def label(img: np.ndarray, text: str, colour=(230, 232, 236)) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont
    pic = Image.fromarray(img)
    d = ImageDraw.Draw(pic)
    try:
        font = ImageFont.load_default(size=max(12, img.shape[0] // 34))
    except TypeError:                                     # older Pillow: one size
        font = ImageFont.load_default()
    d.rectangle([0, 0, img.shape[1], max(18, img.shape[0] // 22)], fill=(10, 11, 14))
    d.text((8, 3), text, fill=colour, font=font)
    return np.asarray(pic)


def sheet(fig, X, views=("front", "side", "three_quarter", "close"), size: int = 512, regs=None,
          region: str | None = None, images: dict | None = None, title: str = "") -> np.ndarray:
    """Several views side by side, labelled."""
    regs = regs or RG.find(fig, X)
    tiles = []
    for v in views:
        if v == "close":
            box = region_box(fig, X, regs, region or "head")
            img = draw(fig, X, "close", size, box, regs.front, images=images)
            img = label(img, f"Close: {RG.NAMES_PLAIN.get(region or 'head', region or 'head')}")
        else:
            img = label(draw(fig, X, v, size, None, regs.front, images=images), LABELS[v])
        tiles.append(img)
    out = np.concatenate(tiles, 1)
    if title:
        out = label(out, title)
    return out


def pair(fig, X0, X1, view: str = "front", size: int = 512, regs=None, region: str | None = None,
         images0: dict | None = None, images1: dict | None = None) -> np.ndarray:
    """Before | after | what moved, from one view (``region``: close on it)."""
    regs = regs or RG.find(fig, X0)
    if region:
        b0 = region_box(fig, X0, regs, region)
        b1 = region_box(fig, X1, regs, region)
        box = (np.minimum(b0[0], b1[0]), np.maximum(b0[1], b1[1]))
        v = "close" if view == "close" else view
    else:
        box = (np.minimum(X0.min(0), X1.min(0)), np.maximum(X0.max(0), X1.max(0)))
        v = view
    moved = np.linalg.norm(X1 - X0, axis=1)
    top = float(np.percentile(moved[moved > 0], 98)) if (moved > 0).any() else 0.0
    tint = moved / top if top > 0 else None
    a = label(draw(fig, X0, v, size, box, regs.front, images=images0), "Before")
    b = label(draw(fig, X1, v, size, box, regs.front, images=images1), "After")
    c = label(draw(fig, X1, v, size, box, regs.front, tint=tint, textured=False, images=images1),
              f"What moved (cyan; most {1000 * top:.1f} mm)" if top > 0 else "Nothing moved")
    return np.concatenate([a, b, c], 1)


def save_jpeg(img: np.ndarray, path: str, quality: int = 90) -> str:
    from PIL import Image
    from ..io.export import OWN_MARK
    pic = Image.fromarray(img)
    ex = pic.getexif()
    ex[305] = OWN_MARK                                    # Software: so the Studio may replace its own still later
    tmp = path + ".partial.jpg"
    pic.save(tmp, "JPEG", quality=quality, exif=ex.tobytes())
    import os
    os.replace(tmp, path)
    return path


def pick(X: np.ndarray, T: np.ndarray, origin, direction):
    """The first triangle a ray hits (Moller-Trumbore, all triangles at once): (triangle index, point) or None.
    For the view's brush: where the pointer is on the figure."""
    o = np.asarray(origin, np.float64)
    d = np.asarray(direction, np.float64)
    d = d / max(np.linalg.norm(d), 1e-12)
    a, b, c = X[T[:, 0]], X[T[:, 1]], X[T[:, 2]]
    e1, e2 = b - a, c - a
    p = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, p)
    ok = np.abs(det) > 1e-14
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = o - a
    u = np.einsum("ij,ij->i", s, p) * inv
    q = np.cross(s, e1)
    v = (q @ d) * inv
    t = np.einsum("ij,ij->i", e2, q) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-9)
    if not hit.any():
        return None
    i = np.nonzero(hit)[0]
    k = i[np.argmin(t[i])]
    return int(k), o + d * float(t[k])
