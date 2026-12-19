"""A colour cast taken out of dark cloth (BUILD_PLAN_MEND.md M3, ``decast``).

In OKLab (Ottosson 2020) the chroma toward one hue is taken out of the cloth parts' texels darker than a lightness,
by an amount that fades with the texel's own chroma (a texel truly that colour keeps it): the hue is the key's when
it is named (green by default, blue, magenta, or degrees), or, asked, measured as the cast's hue in the cloth's dark texels (the mean
of their chroma). Only the part of each texel's chroma that points toward the hue is removed, so other colours are
not greyed. Skin parts are never touched.

    {"tool": "decast", "place": {"parts": ["Costume"]} (default: the garment parts by name),
                       "numbers": {"key": "green" (default) | "blue" | "magenta" | degrees | "measured",
                                   "dark": 0.45 (OKLab L), "strength": 1}}

No Qt here.
"""
from __future__ import annotations

import numpy as np

from . import tools as TL

METHODS = {
    "decast": ("Dark cloth tinted toward the key's colour (green, rose, teal or purple in black or navy cloth): the "
               "chroma toward that hue taken out of the dark texels only, other colours left as they are.",
               "A dark garment that is meant to be that colour (a bottle-green coat) loses it: name the parts. Bright "
               "cloth is not touched (the lightness limit). With the hue 'measured' it takes out the cloth's own "
               "commonest tint, which on sheer tights is their real warm brown: name the key instead."),
}
KEY_RGB = {"green": (0, 177, 64), "blue": (0, 71, 187), "magenta": (255, 0, 255)}


def _oklab(rgb01):
    from ..check.common import srgb_to_oklab
    return srgb_to_oklab(rgb01)


def _srgb(lab):
    M2i = np.linalg.inv(np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                                  [0.0259040371, 0.7827717662, -0.8086757660]]))
    M1i = np.linalg.inv(np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                                  [0.0883024619, 0.2817188376, 0.6299787005]]))
    lms = (lab @ M2i.T) ** 3
    lin = np.clip(lms @ M1i.T, 0, 1)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1 / 2.4) - 0.055)


def decast_picture(rgb8: np.ndarray, key, dark: float = 0.45, k: float = 1.0, cover: np.ndarray | None = None):
    """One picture's cast taken out: (new uint8 RGB, what it did) or (picture, None) when it has no dark texels.
    ``cover``: the texels some triangle uses (the gutter's fill is not cloth: it is not measured)."""
    rgb = rgb8.astype(np.float64) / 255.0
    lab = _oklab(rgb.reshape(-1, 3)).reshape(rgb.shape)
    L = lab[..., 0]
    ab = lab[..., 1:]
    dk = L < dark
    if cover is not None:
        dk &= cover
    if dk.sum() < 100:
        return rgb8, None
    if key is None:
        m = ab[dk].mean(0)
        hue = np.arctan2(m[1], m[0])
        how = "measured"
    elif str(key) in KEY_RGB:
        kl = _oklab(np.array([KEY_RGB[str(key)]], float) / 255.0)[0]
        hue = np.arctan2(kl[2], kl[1])
        how = "named"
    else:
        hue = np.radians(float(key))
        how = "named"
    u = np.array([np.cos(hue), np.sin(hue)])
    along = ab @ u                                          # chroma toward the hue
    chroma = np.hypot(ab[..., 0], ab[..., 1])
    # full on dark texels with little chroma of their own; none on bright or strongly coloured ones
    fade = np.clip((dark - L) / (0.25 * dark), 0, 1) * np.clip(1.0 - (chroma - 0.04) / 0.08, 0, 1)
    take = np.clip(along, 0, None) * fade * k
    ab2 = ab - take[..., None] * u
    new = _srgb(np.concatenate([L[..., None], ab2], -1).reshape(-1, 3)).reshape(rgb.shape)
    out8 = rgb8.copy()
    live = take > 1e-4
    out8[live] = np.clip(new[live] * 255.0 + 0.5, 0, 255).astype(np.uint8)
    a2 = ab2 @ u
    rep = {"hue_deg": round(float(np.degrees(hue)), 1), "hue_how": how,
           "toward_hue_before": round(float(np.median(along[dk])), 4), "toward_hue_after": round(float(np.median(a2[dk])), 4),
           "dark_share": round(float(dk.mean()), 3), "tinted_share_before": round(float(np.mean(along[dk] > 0.01)), 3),
           "tinted_share_after": round(float(np.mean(a2[dk] > 0.01)), 3), "texels": int(live.sum()), "how": "measured"}
    return out8, rep


def decast(st, step: dict) -> dict:
    from . import seams as SE
    from .skin import _parts_named, _tri_image, picture
    fig = st.fig
    n = step.get("numbers") or {}
    place = step.get("place") or {}
    k = TL._f(n, "strength", 1.0, 0.0, 1.0)
    dark = TL._f(n, "dark", 0.45, 0.05, 1.0)
    parts = sum(_parts_named(fig, place["parts"]), []) if place.get("parts") else SE.garment_parts(fig)
    if not parts:
        raise ValueError("decast: no garment part found by its name: name the cloth parts with 'parts'")
    timg = _tri_image(fig)
    imgs = np.unique(timg[np.isin(fig.tri_part, parts)])
    imgs = [int(i) for i in imgs if i >= 0]
    # pictures a skin part uses too are not touched (a shared sheet would grey the skin)
    skin_parts = [i for i in range(len(fig.parts)) if i not in parts]
    skin_imgs = set(int(i) for i in np.unique(timg[np.isin(fig.tri_part, skin_parts)]) if i >= 0)
    out = {"pictures": [], "skipped_shared_with_skin": sorted(set(imgs) & skin_imgs)}
    key = n.get("key", "green")                             # green: the only key the 3-D tool keeps
    if str(key).lower() in ("measured", "auto", "none"):
        key = None
    for im in imgs:
        if im in skin_imgs:
            continue
        pic = picture(st, im)
        from .skin import coverage
        new, rep = decast_picture(pic[..., :3], key, dark, k, coverage(fig, im))
        if rep is None:
            continue
        pic[..., :3] = new
        rep["image"] = im
        out["pictures"].append(rep)
    return out


def cast_share(st, key="green", dark: float = 0.45, parts: list | None = None) -> float:
    """The share of the garment pictures' dark covered texels that lean toward the key's hue (as decast reads it)."""
    from . import seams as SE
    from .skin import _parts_named, _tri_image, coverage, picture
    fig = st.fig
    ps = sum(_parts_named(fig, parts), []) if parts else SE.garment_parts(fig)
    timg = _tri_image(fig)
    skin_imgs = set(int(i) for i in np.unique(timg[~np.isin(fig.tri_part, ps)]) if i >= 0)
    tot = n = 0.0
    for im in sorted(set(int(i) for i in np.unique(timg[np.isin(fig.tri_part, ps)]) if i >= 0) - skin_imgs):
        _, rep = decast_picture(picture(st, im)[..., :3], key, dark, 0.0, coverage(fig, im))
        if rep:
            w = rep["dark_share"]
            tot += w * rep["tinted_share_before"]
            n += w
    return tot / n if n else 0.0


HANDLERS = {"decast": decast}
