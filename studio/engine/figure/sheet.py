"""A part's colour sheet laid out texel by texel, and the hard colour edge rule (BUILD_PLAN_MEND.md M1, M2, M12).

The rule is Check's own (the 3-D tool's gate measures it the same way): a texel where the colour (CIE76, CIELAB)
steps by more than 14 between it and the texel three further on, thinned to a line, joined into chains (eight
neighbours, gaps of up to two texels bridged), measured in millimetres on the figure (each texel at its own size,
from its triangle's area in 3-D against its area on the sheet). A chain longer than 20 mm on skin is a fault. Only
texels within 35 of the part's own skin tone count, so a brow, a hairline or a nail (a step to something that is not
skin) is not a seam; a pale patch or a torn blend (skin to other skin) is.

A ``Sheet`` is one picture as one set of triangles (a mesh and its material: ``Head/Skin``) uses it, at most
``WORK_MAX`` texels wide (its texel size in mm scaled with it): which texel is which triangle's, where each texel lies
on the figure, and its size. The mends work on it (even.py, heal --auto) and write back at the picture's full size.

No Qt here.
"""
from __future__ import annotations

import numpy as np

from ..scan import raster as RA

STEP_DE = 14.0            # CIE76 across REACH texels: a hard step
REACH = 3                 # texels
EDGE_MM = 20.0            # a hard edge longer than this on skin is a fault
LINK = 2                  # texels: a torn outline's pieces are joined across gaps this wide
SKIN_DE = 35.0            # CIE76 from the part's own skin tone: what counts as skin for the edges
WORK_MAX = 2048           # sheets are measured at most this wide
FEATURE_DL = 18.0         # texels this much darker (CIELAB L) than the part's skin, and textured (hairs: brows, a
FEATURE_TEXTURE = 0.6     # moustache, lashes) are features: an edge along one is not a seam, and no mend changes it
SKIN_WORDS = ("skin", "hand", "face", "body")
NOT_SKIN = ("eye", "iris", "sclera", "cornea", "lash", "brow", "teeth", "tooth", "tongue", "gum", "mouth", "lid",
            "lacrimal", "occlusion", "blend", "hair", "nail", "cloth", "leather", "costume")


# ====================================================================================================== colour
_M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750],
               [0.0193339, 0.1191920, 0.9503041]], np.float32)
_WHITE = np.array([0.95047, 1.0, 1.08883], np.float32)


def srgb_to_lab(rgb) -> np.ndarray:
    """uint8 sRGB (... x 3) to CIELAB (D65), float32."""
    c = np.asarray(rgb, np.float32) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = c @ _M.T / _WHITE
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    return np.stack([116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])], -1)


def lab_to_srgb8(lab) -> np.ndarray:
    lab = np.asarray(lab, np.float32)
    fy = (lab[..., 0] + 16.0) / 116.0
    fx = fy + lab[..., 1] / 500.0
    fz = fy - lab[..., 2] / 200.0
    f = np.stack([fx, fy, fz], -1)
    xyz = np.where(f > 0.2068966, f ** 3, (f - 16.0 / 116.0) / 7.787) * _WHITE
    c = xyz @ np.linalg.inv(_M).T.astype(np.float32)
    c = np.clip(c, 0, 1)
    s = np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)
    return np.clip(s * 255 + 0.5, 0, 255).astype(np.uint8)


# ====================================================================================================== parts
def part_names(fig) -> list:
    """Every (mesh, material) pair with a colour picture, as 'Mesh/Material'."""
    out = []
    mats = fig.materials()
    for k, p in enumerate(fig.parts):
        for m in np.unique(fig.tri_material[fig.tri_part == k]):
            if m < 0 or fig.base_colour_image(int(m)) is None:
                continue
            nm = f"{p.mesh_name}/{mats[int(m)].get('name', m)}"
            if nm not in out:
                out.append(nm)
    return out


def is_skin(name: str) -> bool:
    low = name.lower()
    mat = low.split("/")[-1]
    if any(w in mat for w in NOT_SKIN):
        return False
    return any(w in mat for w in SKIN_WORDS) or (low.startswith("head/") and mat == "skin")


def skin_parts(fig) -> list:
    return [n for n in part_names(fig) if is_skin(n)]


def triangles_of(fig, name: str) -> np.ndarray:
    """The triangles of 'Mesh/Material', 'Material' or 'Mesh' (names as written, any case)."""
    mats = fig.materials()
    mesh, _, mat = str(name).partition("/")
    mesh, mat = mesh.strip().lower(), mat.strip().lower()
    mesh_of = np.array([p.mesh_name.lower() for p in fig.parts] + [""])[fig.tri_part]
    mat_of = np.array([str(m.get("name", "")).lower() for m in mats] + [""])[
        np.where(fig.tri_material < 0, len(mats), fig.tri_material)]
    if mat:
        sel = (mesh_of == mesh) & (mat_of == mat)
    else:
        sel = (mat_of == mesh) | (mesh_of == mesh)
        if (mat_of == mesh).any():
            sel = mat_of == mesh
    tris = np.nonzero(sel)[0]
    if not len(tris):
        raise ValueError(f"no part {name!r} (parts with a picture: {', '.join(part_names(fig))})")
    return tris


# ====================================================================================================== sheet
class Sheet:
    """One picture as some triangles use it, at most WORK_MAX wide."""

    def __init__(self, st, tris: np.ndarray, name: str = "", work_max: int = WORK_MAX):
        from .skin import _tri_image
        fig = st.fig
        timg = _tri_image(fig)
        imgs = np.unique(timg[tris])
        imgs = imgs[imgs >= 0]
        if len(imgs) != 1:
            raise ValueError(f"{name or 'the part'}: its triangles use {len(imgs)} colour pictures (one is needed)")
        self.st, self.name, self.image = st, name, int(imgs[0])
        self.tris = tris[timg[tris] == self.image]
        full = fig.image_array(self.image)
        self.H0, self.W0 = full.shape[:2]
        s = min(1.0, work_max / max(self.W0, self.H0))
        self.scale = s
        self.H, self.W = max(1, int(round(self.H0 * s))), max(1, int(round(self.W0 * s)))
        UV = fig.UV[fig.T[self.tris]] * (self.W, self.H) - 0.5                     # (n, 3, 2)
        face, bary, _ = RA.rasterize(UV.reshape(-1, 2), np.zeros(len(self.tris) * 3),
                                     np.arange(len(self.tris) * 3).reshape(-1, 3), self.H, self.W)
        self.face = face                                                           # index into self.tris, -1 none
        self.bary = bary
        # each triangle's texel size in mm
        P = st.X[fig.T[self.tris]]
        a3 = 0.5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1) * 1e6
        e1, e2 = UV[:, 1] - UV[:, 0], UV[:, 2] - UV[:, 0]
        a2 = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
        self.tri_mm = np.sqrt(np.where(a2 > 1e-9, a3 / np.maximum(a2, 1e-9), np.nan))
        self.cover = face >= 0
        mm = np.full((self.H, self.W), np.nan, np.float32)
        mm[self.cover] = self.tri_mm[face[self.cover]]
        self.mm = mm
        # judged: one texel in from the footprint's edge (the bleed is not counted)
        c = self.cover
        inner = c.copy()
        inner[1:] &= c[:-1]
        inner[:-1] &= c[1:]
        inner[:, 1:] &= c[:, :-1]
        inner[:, :-1] &= c[:, 1:]
        self.inner = inner & np.isfinite(mm) & (mm > 0)

    # -------------------------------------------------------------------------------------------- texels
    def positions(self, mask: np.ndarray | None = None) -> tuple:
        """(ys, xs, places on the figure) of the covered texels (or those of ``mask``)."""
        fig = self.st.fig
        m = self.cover if mask is None else (mask & self.cover)
        ys, xs = np.nonzero(m)
        f = self.tris[self.face[ys, xs]]
        b = self.bary[ys, xs].astype(np.float64)
        pos = (self.st.X[fig.T[f]] * b[..., None]).sum(1)
        return ys, xs, pos

    def colour(self) -> np.ndarray:
        """The picture as the edits have left it, at the work size, uint8 RGB."""
        from .skin import _current
        pic = _current(self.st, self.image)[..., :3]
        if self.scale >= 0.999:
            return np.ascontiguousarray(pic)
        from PIL import Image
        return np.asarray(Image.fromarray(np.ascontiguousarray(pic)).resize((self.W, self.H), Image.BOX))

    def lab(self) -> np.ndarray:
        return srgb_to_lab(self.colour())

    def protect_mask(self, protect: list | None) -> np.ndarray:
        """Texels whose triangles belong to protected places: the finger ends (their nails), and any regions named."""
        fig = self.st.fig
        out = np.zeros((self.H, self.W), bool)
        if not self.cover.any():
            return out
        tris = self.tris[self.face[self.cover]]
        J, W = fig.J, fig.W
        corner = fig.T[tris][:, 0]
        names = [j.name.lower() for j in fig.joints]
        tip = np.zeros(len(fig.joints) + 1, bool)
        for k, n in enumerate(names):
            if any(w in n for w in ("thumb", "index", "middle", "ring", "pinky", "little")) and \
                    (n.endswith("3") or n.endswith("4") or n.endswith("_end") or "distal" in n):
                tip[k] = True
        wt = np.zeros(len(tris))
        for c in range(J.shape[1]):
            wt += np.where(tip[J[corner, c]], W[corner, c], 0)
        hit = wt > 0.5
        if protect:
            from . import regions as RG
            regs = self.st.regions()
            for r in protect:
                for nm in RG.resolve(r, regs):
                    hit |= regs.weight(nm)[corner] > 0.5
        out[self.cover] = hit
        return out


def features(lab: np.ndarray, cover: np.ndarray, skin_lab, grow: int = 3) -> np.ndarray:
    """Hair-like features on a skin sheet: much darker than the skin and textured (brows, a moustache, lashes). A
    smooth shadow painted into the skin is not one. The texture is a median, so an edge line itself does not count."""
    from scipy import ndimage as nd
    if skin_lab is None or not cover.any():
        return np.zeros_like(cover)
    L = lab[..., 0]
    tex = nd.median_filter(np.abs(L - nd.uniform_filter(L, 3)), size=9)
    dark = cover & (L < skin_lab[0] - FEATURE_DL) & (tex > FEATURE_TEXTURE)
    return nd.binary_dilation(dark, iterations=grow) & cover if grow else dark


def hard_edges(lab: np.ndarray, mm: np.ndarray, ok: np.ndarray, step_de: float = STEP_DE, reach: int = REACH,
               min_mm: float = EDGE_MM, skin_de: float | None = SKIN_DE, name: str = "") -> dict:
    """The rule on one sheet: edges as chains, their lengths in mm, the edge texels and each texel's chain."""
    from scipy import ndimage
    h, w = lab.shape[:2]
    ok = ok.copy()
    skin_lab = None
    if skin_de and ok.any():
        skin_lab = np.median(lab[ok], axis=0)
        ok &= np.linalg.norm(lab - skin_lab, axis=2) <= skin_de
    r = int(reach)
    dx = np.zeros((h, w), np.float32)
    dy = np.zeros((h, w), np.float32)
    if w > r:
        dx[:, :w - r] = np.linalg.norm(lab[:, r:] - lab[:, :w - r], axis=2)
    if h > r:
        dy[:h - r] = np.linalg.norm(lab[r:] - lab[:h - r], axis=2)
    okx = np.zeros((h, w), bool)
    oky = np.zeros((h, w), bool)
    okx[:, :w - r] = ok[:, :w - r] & ok[:, r:]
    oky[:h - r] = ok[:h - r] & ok[r:]
    dx = np.where(okx, dx, 0)
    dy = np.where(oky, dy, 0)
    px = np.pad(dx, ((0, 0), (1, 1)))
    py = np.pad(dy, ((1, 1), (0, 0)))
    ex = (dx > step_de) & (dx >= px[:, :-2]) & (dx >= px[:, 2:])
    ey = (dy > step_de) & (dy >= py[:-2]) & (dy >= py[2:])
    edge = ex | ey
    linked = ndimage.binary_dilation(edge, np.ones((2 * LINK + 1, 2 * LINK + 1), bool)) if LINK > 0 else edge
    lab_all, n = ndimage.label(linked, structure=np.ones((3, 3), int))
    chain = np.where(edge, lab_all, 0)
    out = {"name": name, "step_de": step_de, "reach_texels": r, "min_mm": min_mm, "edge_texels": int(edge.sum()),
           "skin_lab": None if skin_lab is None else [round(float(v), 1) for v in skin_lab],
           "chains": int(n), "edges": [], "fails": [], "longest_mm": 0.0}
    out["_edge"], out["_chain"], out["_long"] = edge, chain, np.zeros((h, w), bool)
    if n == 0 or not edge.any():
        return out
    mmv = np.where(np.isfinite(mm), mm, 0).astype(np.float64)
    lengths = np.bincount(chain[edge], weights=mmv[edge], minlength=n + 1)
    out["longest_mm"] = round(float(lengths[1:].max()), 1)
    long_ids = [k for k in np.argsort(-lengths) if k > 0 and lengths[k] >= min_mm]
    out["_long"] = np.isin(chain, long_ids) & edge
    ys, xs = np.nonzero(edge)
    ids = chain[edge]
    step = np.maximum(dx, dy)[edge]
    feat = features(lab, ok | edge, skin_lab, 2 * r) if skin_lab is not None else np.zeros_like(edge)
    out["_feature"] = feat
    for k in long_ids[:20]:
        sel = ids == k
        y, x = ys[sel], xs[sel]
        e = {"length_mm": round(float(lengths[k]), 1), "on_feature": bool(feat[y, x].mean() > 0.5),
             "box_share": [round(x.min() / w, 3), round(y.min() / h, 3), round((x.max() + 1) / w, 3),
                           round((y.max() + 1) / h, 3)],
             "mean_step_de": round(float(step[sel].mean()), 1), "chain": int(k)}
        out["edges"].append(e)
        if e["on_feature"]:
            continue
        out["fails"].append(f"{name or 'skin'}: hard colour edge {e['length_mm']:.0f} mm long (over {min_mm:g} mm), "
                            f"a step of {e['mean_step_de']:.0f} in colour within {r} texels")
    out["long_edges"] = len(long_ids)
    out["long_edges_on_features"] = int(sum(1 for e in out["edges"] if e["on_feature"]))
    return out


def measure(st, name: str, sheet: "Sheet | None" = None, protect: list | None = None) -> dict:
    """The rule on one part's sheet as the edits have left it (fingertips left out: their nails)."""
    sh = sheet or Sheet(st, triangles_of(st.fig, name), name)
    ok = sh.inner & ~sh.protect_mask(protect)
    r = hard_edges(sh.lab(), sh.mm, ok, name=name)
    r["sheet"] = sh
    return r


def report(st, names: list | None = None) -> dict:
    """The rule on every skin part (or those named): per part its longest edge and the edges over the limit."""
    out = {}
    for nm in (names or skin_parts(st.fig)):
        try:
            r = measure(st, nm)
        except ValueError as e:
            out[nm] = {"note": str(e)}
            continue
        faults = [e for e in r["edges"] if not e["on_feature"]]
        out[nm] = {"longest_edge_mm": r["longest_mm"], "edges_over_limit": r.get("long_edges", 0),
                   "longest_fault_mm": faults[0]["length_mm"] if faults else 0.0,
                   "on_features": r.get("long_edges_on_features", 0),
                   "edges": r["edges"][:8], "fails": r["fails"][:8], "image": r["sheet"].image}
    return out
