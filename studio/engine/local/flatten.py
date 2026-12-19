"""Flatten light: the baked shading taken out of a colour picture (skin or cloth), so it can serve as a surface
colour (BUILD_PLAN_CHECK.md 1.5; docs/CLI.md "asked for, not built": flatten light).

The light is read as the smooth, large-scale part of the picture's log-lightness (Land's retinex idea, 1971: light
changes slowly, surface colour changes in steps), taken robustly: a median on a small copy, so a dark stripe or a
pattern in the cloth is not mistaken for a shadow, then smoothed; only where the mask says there is surface (an
alpha channel, a texture's islands), so the empty gutter between islands does not darken their edges. The picture
is divided by that light, brought back to its own middle brightness, colour kept. On skin, the skin model's own
shading map can be used instead (``how="skin"``).

Always an estimate (amber): the light and the surface cannot be told apart for certain from one picture. The original
is never changed. Best for: soft baked shading and ambient occlusion in a generated colour picture or texture, a
gradient of light across a garment. Weak at: hard cast shadows (their edges stay), shading at the scale of the
pattern (a pleat as wide as the stripes), pictures that are mostly one dark colour.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, median_filter, zoom

from . import skinmodel as SM

METHOD = {"best_for": "soft baked shading and ambient occlusion in a generated colour picture or texture",
          "weak_at": "hard cast shadows (their edges stay), shading as fine as the pattern, mostly dark pictures"}


def light_field(img: np.ndarray, mask: np.ndarray | None = None, scale: float = 0.04) -> np.ndarray:
    """The smooth light over the picture (linear, 1 = the picture's own median), from its log-lightness."""
    lin = SM.to_linear(img)
    Y = np.clip(lin @ np.array([0.2126, 0.7152, 0.0722]), 1e-4, None)
    L = np.log(Y)
    H, W = L.shape
    m = np.ones((H, W), bool) if mask is None else mask.astype(bool)
    f = min(1.0, 256.0 / max(H, W))
    Ls = zoom(np.where(m, L, np.nan), f, order=0) if f < 1 else np.where(m, L, np.nan)
    ms = ~np.isnan(Ls)
    if not ms.any():
        return np.ones((H, W))
    med = float(np.nanmedian(Ls))
    filled = np.where(ms, Ls, med)
    size = max(5, int(scale * max(Ls.shape)) | 1)
    rob = median_filter(filled, size)
    sig = 0.6 * size
    num = gaussian_filter(np.where(ms, rob, 0.0), sig)
    den = gaussian_filter(ms.astype(float), sig)
    sm = np.where(den > 1e-3, num / np.maximum(den, 1e-3), med)
    big = zoom(sm, (H / sm.shape[0], W / sm.shape[1]), order=1) if f < 1 else sm
    big = big[:H, :W]
    return np.exp(big - med)


def flatten(img: np.ndarray, mask: np.ndarray | None = None, strength: float = 1.0, light: np.ndarray | None = None,
            scale: float = 0.04) -> tuple[np.ndarray, np.ndarray, dict]:
    """(flat picture in display RGB, the light taken out (1 = unchanged), report). ``light`` replaces the estimate
    (e.g. the skin model's shading, as linear gain)."""
    Lf = light_field(img, mask, scale) if light is None else np.asarray(light, float)
    k = float(np.clip(strength, 0.0, 1.0))
    gain = np.power(np.clip(Lf, 0.05, 20.0), k)
    lin = SM.to_linear(img)
    out = lin / gain[..., None]
    if mask is not None:
        w = np.clip(gaussian_filter(mask.astype(float), 1.0), 0, 1)[..., None]
        out = out * w + lin * (1 - w)
    m = np.ones(img.shape[:2], bool) if mask is None else mask.astype(bool)

    def spread(x):
        Y = np.log2(np.clip(x @ np.array([0.2126, 0.7152, 0.0722]), 1e-4, None))[m]
        return float(np.percentile(Y, 95) - np.percentile(Y, 5)) if Y.size else 0.0

    def light_spread(g):
        q = np.log2(np.clip(g, 1e-4, None))[m]
        return float(np.percentile(q, 95) - np.percentile(q, 5)) if q.size else 0.0
    rep = {"light_spread_stops": round(light_spread(gain), 3), "lightness_spread_before_stops": round(spread(lin), 3),
           "lightness_spread_after_stops": round(spread(out), 3), "strength": k, "how": "estimated",
           "colour": "amber", "method": METHOD}
    return SM.to_display(np.clip(out, 0, 1)), gain, rep
