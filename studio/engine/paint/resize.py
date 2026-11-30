"""Changing the size of an open painting (BUILD_PLAN_PAINT A.3.7).

Two different things, said plainly in the window:

- ``canvas_size``: the paper gets larger or smaller and the paint stays the size it is. Room is added or paint is
  cut off at the edges; ``anchor`` says which part of the painting stays put (0 = left / top, 0.5 = middle,
  1 = right / bottom). Best for: more room for a composition, trimming edges. Weak at: nothing is resampled, so
  it cannot make a painting bigger for print.
- ``image_size``: the whole painting is stretched to a new size, paint and all (resampled once, Lanczos when
  shrinking, bicubic when growing). Best for: a smaller copy for the web, a larger one for print. Weak at: every
  resampling softens a little; growing adds no detail.

Both change every layer (paint, thickness, masks), move fill gradients and file layers with the paint, and drop the
selection (it has the old canvas's size). The caller wraps them in ``undo.layers_changing`` / ``layers_changed``,
which also keeps the old width and height, so Ctrl+Z brings the painting back exactly.
"""
from __future__ import annotations

import numpy as np

from .tiles import TILE, Document, Layer, read_tiles

MAX_SIDE = 12000


def _retile(a: np.ndarray, x0: int, y0: int, w: int, h: int, empty: float = 0.0) -> dict:
    """An array placed at (x0, y0) cut to the canvas (0, 0, w, h) and stored as tiles; tiles that hold only
    ``empty`` are left out."""
    out: dict = {}
    ah, aw = a.shape[:2]
    cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(w, x0 + aw), min(h, y0 + ah)
    if cx1 <= cx0 or cy1 <= cy0:
        return out
    for ty in range(cy0 // TILE, (cy1 - 1) // TILE + 1):
        for tx in range(cx0 // TILE, (cx1 - 1) // TILE + 1):
            ox, oy = tx * TILE, ty * TILE
            bx0, by0, bx1, by1 = max(cx0, ox), max(cy0, oy), min(cx1, ox + TILE), min(cy1, oy + TILE)
            src = a[by0 - y0:by1 - y0, bx0 - x0:bx1 - x0]
            if not (src != empty).any():
                continue
            t = np.full((TILE, TILE) + a.shape[2:], empty, np.float32)
            t[by0 - oy:by1 - oy, bx0 - ox:bx1 - ox] = src
            out[(tx, ty)] = t
    return out


def _bounds(tiles: dict):
    xs = [k[0] for k in tiles]
    ys = [k[1] for k in tiles]
    return min(xs) * TILE, min(ys) * TILE, (max(xs) + 1) * TILE, (max(ys) + 1) * TILE


def _read(tiles: dict, x0, y0, w, h, ch, empty=0.0) -> np.ndarray:
    a = read_tiles(tiles, x0, y0, w, h, ch)
    if empty:                                            # masks: where there is no tile the mask shows (1)
        have = np.zeros((h, w), bool)
        for (tx, ty) in tiles:
            ox, oy = tx * TILE, ty * TILE
            bx0, by0, bx1, by1 = max(x0, ox), max(y0, oy), min(x0 + w, ox + TILE), min(y0 + h, oy + TILE)
            if bx1 > bx0 and by1 > by0:
                have[by0 - y0:by1 - y0, bx0 - x0:bx1 - x0] = True
        a[~have] = empty
    return a if ch > 1 else a[..., 0]


def _each(lay: Layer):
    """(name of the tile dict, channels, value of an empty place) for everything a layer stores in tiles."""
    if lay.tiles:
        yield "tiles", 4, 0.0
    if lay.height:
        yield "height", 1, 0.0
    if lay.mask:
        yield "mask", 1, 1.0


def _check(w: int, h: int) -> tuple[int, int]:
    w, h = int(round(w)), int(round(h))
    if w < 16 or h < 16 or w > MAX_SIDE or h > MAX_SIDE:
        raise ValueError(f"A painting is between 16 and {MAX_SIDE} pixels on each side.")
    return w, h


def canvas_size(doc: Document, w: int, h: int, anchor=(0.5, 0.5)) -> tuple[int, int]:
    """Change the paper's size, the paint staying as large as it is. Returns how far the paint moved (dx, dy)."""
    w, h = _check(w, h)
    dx = int(round((w - doc.width) * float(anchor[0])))
    dy = int(round((h - doc.height) * float(anchor[1])))
    for lay in doc.layers:
        for name, ch, empty in _each(lay):
            tiles = getattr(lay, name)
            x0, y0, x1, y1 = _bounds(tiles)
            a = _read(tiles, x0, y0, x1 - x0, y1 - y0, ch, empty)
            setattr(lay, name, _retile(a, x0 + dx, y0 + dy, w, h, empty))
        _move_special(lay, lambda x, y: (x + dx, y + dy))
        lay.wet = None
    doc.width, doc.height, doc.selection = w, h, None
    return dx, dy


def image_size(doc: Document, w: int, h: int) -> tuple[float, float]:
    """Stretch the whole painting to a new size. Returns the scale (sx, sy)."""
    from PIL import Image
    w, h = _check(w, h)
    sx, sy = w / doc.width, h / doc.height
    how = Image.LANCZOS if (sx < 1 or sy < 1) else Image.BICUBIC
    for lay in doc.layers:
        for name, ch, empty in _each(lay):
            tiles = getattr(lay, name)
            x0, y0, x1, y1 = _bounds(tiles)
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(doc.width, x1), min(doc.height, y1)
            if x1 <= x0 or y1 <= y0:
                setattr(lay, name, {})
                continue
            a = _read(tiles, x0, y0, x1 - x0, y1 - y0, ch, empty)
            nx0, ny0 = int(np.floor(x0 * sx)), int(np.floor(y0 * sy))
            nx1, ny1 = max(nx0 + 1, int(np.ceil(x1 * sx))), max(ny0 + 1, int(np.ceil(y1 * sy)))
            planes = [a] if a.ndim == 2 else [a[..., k] for k in range(a.shape[2])]
            out = [np.asarray(Image.fromarray(np.ascontiguousarray(p, np.float32), "F")
                              .resize((nx1 - nx0, ny1 - ny0), how), np.float32) for p in planes]
            b = out[0] if a.ndim == 2 else np.stack(out, -1)
            if name == "tiles":                          # resampling may ring: keep premultiplied paint valid
                b[..., 3] = np.clip(b[..., 3], 0, 1)
                b[..., :3] = np.clip(b[..., :3], 0, b[..., 3:4])
                b[b[..., 3] < 1e-4] = 0
            elif name == "mask":
                b = np.clip(b, 0, 1)
            else:
                b = np.maximum(b, 0)
            setattr(lay, name, _retile(b, nx0, ny0, w, h, empty))
        _move_special(lay, lambda x, y: (x * sx, y * sy))
        lay.wet = None
    doc.width, doc.height, doc.selection = w, h, None
    return sx, sy


def _move_special(lay: Layer, f) -> None:
    """Fill gradients and file layers keep their place in the picture."""
    adj = lay.adj
    if not isinstance(adj, dict):
        return
    g = adj.get("gradient")
    if isinstance(g, dict):
        for k in ("p0", "p1"):
            if k in g:
                g[k] = tuple(float(v) for v in f(*g[k]))
    if lay.kind == "file" and "x" in adj and "y" in adj:
        x, y = f(adj["x"], adj["y"])
        adj["x"], adj["y"] = int(round(x)), int(round(y))
