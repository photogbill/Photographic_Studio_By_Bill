"""The skin model (BUILD_PLAN_SKIN_MODEL.md K1 and K2; BUILD_PLAN_PORTRAIT.md C.1 to C.4 and D.1's solver).

Skin's colour, white-balanced and in linear light, is written as optical density (minus the log of each channel):

    density = melanin x (melanin's direction) + haemoglobin x (haemoglobin's direction) + shading x (1, 1, 1)

Melanin browns (it absorbs more toward blue), haemoglobin reddens (it absorbs green, some blue, little red), shading
darkens all three channels alike (Tsumura et al., "Image-based skin color and texture analysis/synthesis by
extracting hemoglobin and melanin information in the skin", SIGGRAPH 2003, after their 1999-2001 work; the
independent-component idea is theirs). Shine is light reflected at the surface before it enters the skin, so it
carries the light's colour, not the skin's: a pixel = its skin colour + shine x the light's colour (the dichromatic
reflection model, Shafer 1985), solved per pixel with the pigments said by the pixel's neighbours (D.1's solver).

* The two directions start from shared defaults (violet) and are refined on this picture's own skin by a small
  FastICA in the plane that the shading direction leaves (Hyvarinen 1999); a refined direction that turns more than
  20 degrees from its default is refused, and the default kept (amber).
* Coloured light (C.3): until block G is built, the skin is solved on a copy neutralised by the Studio's own
  estimates (grey edge and the grayness index, color/autowb); how far they disagree lowers the confidence. The hook
  for G.1's estimate from the skin itself is ``light=`` (marked G.1 below).
* A picture that is not scene-linear (PNG, JPEG, a texture) is brought to linear light by the sRGB curve, its tone
  curve unknown: its confidence is capped lower, and the result says ``from: display-referred``.
* Never confident nonsense: under the confidence limit the maps are still made, marked low, with the reasons.

No GUI imports. NumPy and SciPy only.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import median_filter, uniform_filter

from ... import log as slog

log = slog.get("engine.skinmodel")

# shared defaults (optical density per unit, R, G, B): violet, "shared"
MELANIN = np.array([0.39, 0.56, 1.00])
HAEMOGLOBIN = np.array([0.12, 0.92, 0.55])
SHADE = np.ones(3)
MAX_TURN_DEG = 20.0
CONFIDENT = 0.5
CEILING = {"scene-linear": 1.0, "display-referred": 0.75}
EPS = 1e-4

METHOD = {"best_for": "skin in soft, even light: raws best, plain PNG and JPEG pictures and the 3-D tool's colour "
                      "pictures well",
          "weak_at": "heavily processed JPEGs, make-up (it reads as pigment), coloured or mixed light, beards and "
                     "stubble, skin that is clipped white"}


def to_linear(display: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(display, np.float64), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_display(lin: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(lin, np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def _plane(v):
    """v with its shading part (along (1, 1, 1)) taken off."""
    v = np.asarray(v, float)
    return v - v.mean(axis=-1, keepdims=True)


def _angle(a, b) -> float:
    c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def fastica2(X: np.ndarray, iters: int = 200, seed: int = 0) -> np.ndarray | None:
    """Two independent directions of 2-D data (rows), as the columns of the mixing matrix; None if it fails."""
    X = X - X.mean(axis=0)
    C = np.cov(X.T)
    d, E = np.linalg.eigh(C)
    if d.min() <= 1e-12:
        return None
    Wh = E @ np.diag(d ** -0.5) @ E.T
    Z = X @ Wh.T
    rng = np.random.default_rng(seed)
    W = np.linalg.qr(rng.normal(size=(2, 2)))[0]
    for _ in range(iters):
        G = np.tanh(Z @ W.T)
        Wn = (G.T @ Z) / len(Z) - np.diag((1 - G ** 2).mean(axis=0)) @ W
        u, s, vt = np.linalg.svd(Wn)
        Wn = u @ vt
        if np.max(np.abs(np.abs(np.diag(Wn @ W.T)) - 1)) < 1e-6:
            W = Wn
            break
        W = Wn
    A = np.linalg.inv(W @ Wh)                           # mixing: X = A s
    return A


class Directions:
    """The melanin and haemoglobin directions for one picture, and where they came from."""

    def __init__(self, melanin=MELANIN, haemoglobin=HAEMOGLOBIN, source: str = "defaults"):
        self.mel = np.asarray(melanin, float)
        self.hae = np.asarray(haemoglobin, float)
        self.source = source
        self.notes: list = []
        M = np.stack([self.mel, self.hae, SHADE], 1)
        self.inv = np.linalg.inv(M)

    def as_dict(self) -> dict:
        return {"melanin": [round(float(x), 4) for x in self.mel],
                "haemoglobin": [round(float(x), 4) for x in self.hae], "from": self.source,
                "colour": {"defaults": "violet", "refined": "cyan", "profile": "cyan"}.get(self.source, "amber")}

    def split(self, od: np.ndarray):
        """(melanin, haemoglobin, shading) per pixel from optical density (..., 3)."""
        q = od @ self.inv.T
        return q[..., 0], q[..., 1], q[..., 2]

    def join(self, m, h, s) -> np.ndarray:
        return m[..., None] * self.mel + h[..., None] * self.hae + s[..., None] * SHADE


def refine(od_skin: np.ndarray, base: Directions | None = None) -> Directions:
    """The directions refined on this skin's own pixels (K1); refused past MAX_TURN_DEG (the defaults kept)."""
    base = base or Directions()
    if len(od_skin) < 400:
        base.notes.append("too little skin to refine the directions: shared defaults used")
        return base
    rng = np.random.default_rng(1)
    X = od_skin[rng.choice(len(od_skin), min(len(od_skin), 20000), replace=False)]
    P = _plane(X)
    u = np.array([1.0, -1.0, 0.0]) / math.sqrt(2)
    v = np.array([1.0, 1.0, -2.0]) / math.sqrt(6)
    Y = np.stack([P @ u, P @ v], 1)
    A = fastica2(Y)
    if A is None:
        base.notes.append("the refinement did not converge: shared defaults used")
        return base
    cands = [A[0, k] * u + A[1, k] * v for k in range(2)]
    pm, ph = _plane(base.mel), _plane(base.hae)
    best = None
    for i, j in ((0, 1), (1, 0)):
        cm, ch = cands[i] * np.sign(cands[i] @ pm), cands[j] * np.sign(cands[j] @ ph)
        tm, th = _angle(cm, pm), _angle(ch, ph)
        if best is None or tm + th < best[0]:
            best = (tm + th, cm, ch, tm, th)
    _, cm, ch, tm, th = best
    if max(tm, th) > MAX_TURN_DEG:
        base.notes.append(f"the refined directions turned {max(tm, th):.0f} degrees from the defaults (limit "
                          f"{MAX_TURN_DEG:.0f}): refused, shared defaults used")
        base.source = "defaults"
        return base
    # keep the defaults' length in the plane and their shading part
    mel = cm / np.linalg.norm(cm) * np.linalg.norm(pm) + base.mel.mean()
    hae = ch / np.linalg.norm(ch) * np.linalg.norm(ph) + base.hae.mean()
    d = Directions(mel, hae, "refined")
    d.notes.append(f"directions refined on this skin (turned {tm:.0f} and {th:.0f} degrees from the defaults)")
    return d


def light_estimate(lin: np.ndarray) -> tuple[np.ndarray, float, list]:
    """The light's colour (R, G, B, green 1) to neutralise, how far the Studio's two estimates disagree (degrees),
    and notes. The hook for G.1's estimate from the skin itself goes here."""
    notes = []
    est = []
    try:
        from ..color import autowb as AW
        ge = AW.grey_edge(lin.astype(np.float32))
        gi, _ = AW.grayness_index(lin.astype(np.float32))
        est = [e for e in (ge, gi) if e is not None]
    except Exception as e:                              # noqa: BLE001  (an estimate failing is not a fault here)
        notes.append(f"light estimate failed ({e}); taken as white")
    if not est:
        return np.ones(3), 0.0, notes + ["no light estimate: the light is taken as white"]
    dis = 0.0
    if len(est) == 2:
        from ..color.autowb import angle_deg
        dis = angle_deg(est[0], est[1])
    e = np.mean([x / x[1] for x in est], axis=0)
    # G.1: the skin's own estimate of the light belongs here, once block G is built
    return e / e[1], dis, notes


def _neighbours(m0, h0, fit, frac: float = 0.06):
    """What the neighbours say each pixel's pigments are: a wide median over the skin (a highlight smaller than
    half the window does not move it), worked on a quarter-size copy for speed."""
    from scipy.ndimage import zoom
    H, W = m0.shape
    f = min(1.0, 256.0 / max(H, W))
    def med(v):
        small = zoom(np.where(fit, v, np.nan), f, order=0) if f < 1 else np.where(fit, v, np.nan)
        ok = ~np.isnan(small)
        fill = float(np.nanmedian(small)) if ok.any() else 0.0
        size = max(5, int(frac * max(small.shape)) | 1)
        # fill what is not skin by the nearest skin, so the median sees skin only at the skin's edge
        from scipy.ndimage import distance_transform_edt
        if ok.any() and not ok.all():
            idx = distance_transform_edt(~ok, return_distances=False, return_indices=True)
            small = small[tuple(idx)]
        else:
            small = np.where(ok, small, fill)
        out = median_filter(small, size)
        return zoom(out, (H / out.shape[0], W / out.shape[1]), order=1) if f < 1 else out
    return med(m0), med(h0)


def split(img: np.ndarray, skin: np.ndarray, referred: str = "display-referred", light=None,
          features: np.ndarray | None = None, refine_dirs: bool = True) -> dict:
    """K1 and K2 on one picture. ``img``: RGB (display-referred 0..1, or scene-linear when ``referred`` says so);
    ``skin``: 0..1 skin weight; ``features``: pixels left out of the fit (eyes, brows, lips, nostrils). Returns
    the maps (melanin, haemoglobin, shading, shine, blown, confidence, albedo in display RGB), the directions, the
    tone, the light and a confidence with notes."""
    notes = []
    lin = to_linear(img) if referred == "display-referred" else np.clip(np.asarray(img, np.float64), 0, None)
    disp = img if referred == "display-referred" else to_display(lin)
    if light is None:
        L, dis, ln = light_estimate(lin)
        notes += ln
    else:
        L, dis = np.asarray(light, float) / float(light[1]), 0.0
    neutral = lin / L
    clipped = disp >= 0.985
    blown = clipped.all(axis=-1)
    sk = np.clip(skin, 0, 1) > 0.5
    fit = sk & ~clipped.any(axis=-1)
    if features is not None:
        fit &= ~features
    od = -np.log(np.clip(neutral, EPS, None))
    dirs = refine(od[fit]) if refine_dirs else Directions()
    notes += dirs.notes
    # K2: shine. Pigments said by the neighbours (median over the skin), then per pixel:
    #     neutral = a * colour(pigments) + k * white
    m0, h0, s0 = dirs.split(od)
    mN, hN = _neighbours(m0, h0, fit)
    chroma = np.exp(-(mN[..., None] * dirs.mel + hN[..., None] * dirs.hae))       # the skin's colour, unit light
    use = ~clipped                                                                    # partly clipped: drop those
    a_num = np.zeros(img.shape[:2])
    shine = np.zeros(img.shape[:2])
    # least squares for (a, k) >= 0 per pixel over the channels that are not clipped
    c, y, u = chroma, neutral, use.astype(np.float64)
    S_cc = (u * c * c).sum(-1)
    S_c1 = (u * c).sum(-1)
    S_11 = u.sum(-1)
    S_cy = (u * c * y).sum(-1)
    S_1y = (u * y).sum(-1)
    det = S_cc * S_11 - S_c1 * S_c1
    ok = sk & (det > 1e-9) & (S_11 >= 2)
    a_num[ok] = (S_cy[ok] * S_11[ok] - S_c1[ok] * S_1y[ok]) / det[ok]
    shine[ok] = (S_cc[ok] * S_1y[ok] - S_c1[ok] * S_cy[ok]) / det[ok]
    shine = np.clip(shine, 0, None)
    # a pixel only counts as shiny when it is brighter than its pigments explain, toward the light
    shine[~sk] = 0.0
    shine = np.where(shine < 0.02, 0.0, shine)
    deshined = np.clip(neutral - shine[..., None], EPS, None)
    od2 = -np.log(deshined)
    m, h, s = dirs.split(od2)
    blown_skin = blown & sk
    # tone and the albedo: pigments at the skin's median shading
    tone = {}
    if fit.any():
        for k, v in (("melanin", m), ("haemoglobin", h), ("shading", s)):
            q = v[fit]
            tone[k] = {"median": round(float(np.median(q)), 4),
                       "spread": round(float(np.percentile(q, 84) - np.percentile(q, 16)), 4)}
    s_med = float(np.median(s[fit])) if fit.any() else 0.0
    alb_lin = np.exp(-dirs.join(m, h, np.full_like(s, s_med))) * L
    alb = to_display(alb_lin)
    wsk = np.clip(skin, 0, 1)[..., None]
    albedo = alb * wsk + disp * (1 - wsk)
    # confidence: the ceiling, the amount of skin, the light's agreement, how much is blown, the fit's spread
    share = float(fit.mean())
    conf = CEILING.get(referred, 0.75)
    reasons = []
    if fit.sum() < 2000:
        conf *= 0.5
        reasons.append(f"little skin to read ({int(fit.sum())} pixels)")
    if dis > 3.0:
        conf *= max(0.3, 1.0 - (dis - 3.0) / 15.0)
        reasons.append(f"the light's two estimates disagree by {dis:.0f} degrees (coloured or mixed light?)")
    bshare = float(blown_skin.sum() / max(sk.sum(), 1))
    if bshare > 0.02:
        conf *= max(0.3, 1.0 - 4 * bshare)
        reasons.append(f"{bshare:.0%} of the skin is clipped white (nothing to recover there)")
    if dirs.source == "defaults" and refine_dirs:
        conf *= 0.85
    if referred == "display-referred":
        reasons.append("display-referred picture: its tone curve is unknown, so the confidence is capped at "
                       f"{CEILING['display-referred']}")
    conf_map = np.clip(conf * np.where(sk, 1.0, 0.0) * np.where(blown, 0.0, 1.0), 0, 1)
    return {"melanin": m, "haemoglobin": h, "shading": s, "shine": shine, "blown": blown_skin,
            "confidence_map": conf_map, "albedo": albedo, "fit": fit, "directions": dirs, "tone": tone,
            "light": {"balance": [round(float(x), 4) for x in L], "disagreement_deg": round(dis, 1)},
            "confidence": round(float(conf), 3), "confident": conf >= CONFIDENT, "skin_share": round(share, 4),
            "blown_share": round(bshare, 4), "notes": notes + reasons, "from": referred,
            "how": "estimated", "colour": "amber"}


def match_pigments(img: np.ndarray, skin: np.ndarray, d_mel: float, d_hae: float, dirs: Directions | None = None,
                   referred: str = "display-referred") -> np.ndarray:
    """The skin moved by d_mel melanin and d_hae haemoglobin (per pixel, in density), shading and shine left alone;
    what is not skin untouched (``skin`` is a soft weight)."""
    dirs = dirs or Directions()
    lin = to_linear(img) if referred == "display-referred" else np.asarray(img, np.float64)
    shift = np.exp(-(d_mel * dirs.mel + d_hae * dirs.hae))
    w = np.clip(skin, 0, 1)[..., None]
    out = lin * (shift ** w)
    return to_display(out) if referred == "display-referred" else out


def tone_of(img: np.ndarray, mask: np.ndarray, dirs: Directions | None = None, light=None,
            referred: str = "display-referred") -> dict | None:
    """The tone of the skin under a mask: pigments (median), lightness and colour (OKLab median); None if empty."""
    if mask.sum() < 25:
        return None
    dirs = dirs or Directions()
    lin = to_linear(img) if referred == "display-referred" else np.asarray(img, np.float64)
    if light is not None:
        lin = lin / (np.asarray(light, float) / float(light[1]))
    px = lin[mask]
    px = px[(px.max(axis=1) < 0.97) & (px.min(axis=1) > 0.002)]
    if len(px) < 25:
        return None
    m, h, s = dirs.split(-np.log(np.clip(px, EPS, None)))
    from ..check.common import srgb_to_oklab
    lab = srgb_to_oklab(to_display(np.median(px, axis=0)))
    return {"melanin": round(float(np.median(m)), 4), "haemoglobin": round(float(np.median(h)), 4),
            "shading": round(float(np.median(s)), 4), "oklab": [round(float(x), 4) for x in lab],
            "pixels": int(len(px))}
