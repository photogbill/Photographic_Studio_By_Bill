"""The skin's tone by part, in a picture or a figure's colour pictures, and bringing one to another's tone
(BUILD_PLAN_CHECK.md 1.4: `skin measure`, `skin match`; the model is local/skinmodel.py).

In a picture the parts come from the body points (render.part_map: head, torso, arms, hands, legs) cut to the skin
the parts model finds (its body-skin and face-skin classes), the face cut to the face mesh's oval. In a figure they
come from its own parts and rig: the head's colour picture (the reference), and the body's texels sorted by the
region their triangle belongs to (chest, arms, hands, legs, from the bone weights).

A part's tone is two independent readings: OKLab (lightness and colour) and the skin model's pigments (melanin and
haemoglobin). A part is off the face's tone (redo) only when both readings say so.
"""
from __future__ import annotations

import numpy as np

from ..local import people as pp
from ..local import skinmodel as SM
from . import common as C
from .common import ESTIMATED, LOOK, MEASURED, PASS, REDO, num

# the lit skin of a part against the face's: OKLab distance and the largest pigment difference (density units).
# A still of a figure is lit by one light, so a difference there is the figure's own (its pictures or its shaders):
# tight limits. A photograph or a generated picture has light falling off down the body and shadowed legs: loose.
LIMITS = {"oklab_look": 0.03, "oklab_redo": 0.05, "pigment_look": 0.10, "pigment_redo": 0.14}
LIMITS_PICTURE = {"oklab_look": 0.06, "oklab_redo": 0.10, "pigment_look": 0.20, "pigment_redo": 0.35}

PICTURE_PARTS = ("face", "neck", "chest", "arms", "hands", "legs")


def _face_oval_mask(face, shape) -> np.ndarray:
    from PIL import Image, ImageDraw
    from ..local import faces as ff
    h, w = shape
    im = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(im)
    d.polygon([tuple(p) for p in face[ff.FACE_OVAL]], fill=255)
    for poly in (ff.RIGHT_EYE, ff.LEFT_EYE, ff.RIGHT_BROW, ff.LEFT_BROW, ff.LIPS_OUTER):
        d.polygon([tuple(p) for p in face[poly]], fill=0)
    return np.asarray(im) > 0


def picture_parts(img: np.ndarray, o: dict) -> dict:
    """{part: boolean mask of its skin} for one person in a picture."""
    from .render import part_map
    P = o["pts"]
    h, w = img.shape[:2]
    f = C.frame_of(P)
    shw = max(float(np.hypot(*(P[pp.L_SH, :2] - P[pp.R_SH, :2]))), 0.4 * f["T"])
    lab, names = part_map(P, (h, w), shw)
    person = C.person_only(o)
    cl = o.get("classes")
    skin = person
    if cl is not None:
        skin = skin & np.isin(np.argmax(cl, axis=-1), (2, 3))
    tone = C.face_tone(img, o["face"]) if o.get("face") is not None else None
    if tone is not None:                 # and skin-like colour: chroma and hue near the face's (dark or grey cloth
        lab_ = C.srgb_to_oklab(img.reshape(-1, 3)).reshape(img.shape)        # that a model calls skin is left out)
        c0 = float(np.hypot(tone[1], tone[2]))
        c = np.hypot(lab_[..., 1], lab_[..., 2])
        hue = np.degrees(np.arctan2(lab_[..., 2], lab_[..., 1]))
        h0 = float(np.degrees(np.arctan2(tone[2], tone[1])))
        dh = np.abs((hue - h0 + 180) % 360 - 180)
        skin = skin & (c >= 0.4 * c0) & (dh <= 35) & (lab_[..., 0] > 0.2)
    ys, xs = np.mgrid[0:h, 0:w]
    t = ((xs - f["hip"][0]) * f["up"][0] + (ys - f["hip"][1]) * f["up"][1]) / f["T"]
    idx = {n: i for i, n in enumerate(names)}
    out = {}
    face = _face_oval_mask(o["face"], (h, w)) if o.get("face") is not None else np.zeros((h, w), bool)
    out["face"] = skin & face
    chin_t = float(np.dot(o["face"][152] - f["hip"], f["up"])) / f["T"] if o.get("face") is not None else 1.25
    out["neck"] = skin & ~face & (t > 1.0) & (t < chin_t)
    out["chest"] = skin & (lab == idx["torso"]) & (t >= 0.5) & (t <= 1.0)
    out["arms"] = skin & np.isin(lab, [idx[n] for n in names if "arm" in n])
    out["hands"] = skin & np.isin(lab, [idx["left hand"], idx["right hand"]])
    out["legs"] = skin & np.isin(lab, [idx[n] for n in names if "thigh" in n or "shin" in n])
    return out


def part_stats(img: np.ndarray, mask: np.ndarray, dirs, light=None, referred: str = "display-referred"):
    """Per pixel of a part's skin: OKLab (L, a, b) and the pigments (melanin, haemoglobin, shading); clipped and
    black pixels left out. None when under 25 pixels."""
    if mask.sum() < 25:
        return None
    lin = SM.to_linear(img) if referred == "display-referred" else np.asarray(img, np.float64)
    if light is not None:
        lin = lin / (np.asarray(light, float) / float(light[1]))
    px = lin[mask]
    disp = img[mask] if referred == "display-referred" else SM.to_display(px)
    ok = (disp.max(axis=1) < 0.97) & (disp.min(axis=1) > 0.01)
    if ok.sum() < 25:
        return None
    m, h, s = dirs.split(-np.log(np.clip(px[ok], SM.EPS, None)))
    lab = C.srgb_to_oklab(disp[ok])
    return np.c_[lab, m, h, s]


def lit(st: np.ndarray, lo: float = 60, hi: float = 92) -> np.ndarray:
    """The lit skin of a part: pixels between two percentiles of its lightness (shadows and shine left out)."""
    L = st[:, 0]
    a, b = np.percentile(L, lo), np.percentile(L, hi)
    sel = st[(L >= a) & (L <= b)]
    return sel if len(sel) >= 10 else st


def tone_from(st: np.ndarray | None) -> dict | None:
    if st is None:
        return None
    q = lit(st)
    return {"oklab": [round(float(x), 4) for x in np.median(q[:, :3], axis=0)],
            "melanin": round(float(np.median(q[:, 3])), 4), "haemoglobin": round(float(np.median(q[:, 4])), 4),
            "shading": round(float(np.median(q[:, 5])), 4), "pixels": int(len(st)), "lit_pixels": int(len(q))}


def judge_parts(tones: dict, lim: dict | None = None, ref: str = "face", min_share: float = 0.15) -> dict:
    """Each part's lit skin against the reference part's lit skin, by both readings (OKLab, pigments), and a
    verdict: off (redo) only when both readings agree."""
    lim = dict(LIMITS, **(lim or {}))
    V = C.Verdict()
    out = {}
    r = tones.get(ref)
    if not r:
        V.add("tone", LOOK, f"no {ref} skin to compare with")
        return {"parts": out, **V.result()}
    for n, t in tones.items():
        if n == ref or not t:
            continue
        if t["pixels"] < max(200, min_share * r["pixels"]):
            out[n] = {"verdict": PASS, "note": f"too little skin to judge ({t['pixels']} pixels)"}
            continue
        dl = float(np.linalg.norm(np.asarray(t["oklab"]) - np.asarray(r["oklab"])))
        dp = max(abs(t["melanin"] - r["melanin"]), abs(t["haemoglobin"] - r["haemoglobin"]))
        v1 = PASS if dl < lim["oklab_look"] else LOOK if dl < lim["oklab_redo"] else REDO
        v2 = PASS if dp < lim["pigment_look"] else LOOK if dp < lim["pigment_redo"] else REDO
        v = REDO if (v1 == REDO and v2 == REDO) else (LOOK if (v1 != PASS or v2 != PASS) else PASS)
        dL = t["oklab"][0] - r["oklab"][0]
        dh = t["haemoglobin"] - r["haemoglobin"]
        dm = t["melanin"] - r["melanin"]
        dred = t["oklab"][1] - r["oklab"][1]
        words = []
        if abs(dL) >= 0.02:
            words.append("lighter" if dL > 0 else "darker")
        if abs(dred) >= 0.008 or abs(dh) >= 0.08:
            words.append("pinker" if (dred > 0 or dh > 0.08) else "less red")
        if abs(dm) >= 0.08:
            words.append("browner" if dm > 0 else "paler (less melanin)")
        out[n] = {"oklab_distance": num(dl, MEASURED, "", 4), "pigment_difference": num(dp, ESTIMATED, "", 4),
                  "melanin_difference": num(dm, ESTIMATED, "", 4), "haemoglobin_difference": num(dh, ESTIMATED, "", 4),
                  "lightness_difference": num(dL, MEASURED, "", 4), "redness_difference": num(dred, MEASURED, "", 4),
                  "verdict": v, "reads": words}
        if v != PASS:
            V.add("tone", v, f"the {n} reads {' and '.join(words) or 'off'} against the {ref} (lit skin: OKLab "
                  f"{dl:.3f}, pigments {dp:.2f}{'; both agree' if v == REDO else ''})")
        else:
            V.add("tone", PASS)
    return {"parts": out, **V.result()}


def measure_picture(img: np.ndarray, o: dict, lim: dict | None = None, kind: str = "picture") -> dict:
    """The skin's tone by part. ``kind``: "still" (a render of a figure: tight limits) or "picture" (loose)."""
    lim = dict(LIMITS if kind == "still" else LIMITS_PICTURE, **(lim or {}))
    lin = SM.to_linear(img)
    L, dis, notes = SM.light_estimate(lin)
    masks = picture_parts(img, o)
    dirs = SM.Directions()
    fm = masks["face"]
    if fm.sum() > 400:
        dirs = SM.refine(-np.log(np.clip(lin[fm] / L, SM.EPS, None)))
    tones = {n: tone_from(part_stats(img, m, dirs, L)) for n, m in masks.items()}
    res = judge_parts(tones, lim)
    res.update({"tones": tones, "light": {"balance": [round(float(x), 4) for x in L],
                                          "disagreement_deg": round(dis, 1)},
                "directions": dirs.as_dict(), "notes": notes + dirs.notes, "method": SM.METHOD,
                "pixels": {n: int(m.sum()) for n, m in masks.items()}, "kind": kind, "limits": lim})
    res["_masks"] = masks
    return res


# ------------------------------------------------------------------------------------------ figures
HEAD_NAMES = ("head", "face")
SKIN_SKIP = ("eye", "teeth", "tongue", "lash", "brow", "hair", "costume", "cloth", "dress", "shirt", "coat", "shoe",
             "boot", "garment", "sock", "glove", "hat", "mouth", "gum", "cornea", "iris", "sclera", "lacrimal")


def _is(name: str, words) -> bool:
    n = (name or "").lower()
    return any(w in n for w in words)


CLOTH_WORDS = ("costume", "cloth", "dress", "shirt", "coat", "garment", "sock", "glove", "hat", "shoe", "boot",
               "trouser", "skirt", "robe", "cape", "jacket", "suit")
UNDER_CLOTH_M = 0.08          # cloth this near a skin triangle, in front of it (a loose coat stands off), covers it
UNDER_CLOTH_TOUCH_M = 0.006   # ... or this near in any direction (cloth lying on the skin)
UNDER = " (under cloth)"
SHOWN_LEAST = 0.10            # a region whose skin that shows is under this share of it is judged as under cloth (on
                              # a suited figure: 3% of the chest and 8% of the arms, a fringe round the cloth's edges)


def under_cloth(fig, tris: np.ndarray) -> np.ndarray:
    """For each of the given triangles: is it under cloth (a garment's surface within UNDER_CLOTH_M in front of it,
    along its own outward normal within 60 degrees, or within UNDER_CLOTH_TOUCH_M in any direction)? Cloth is found by
    the parts' and materials' names (CLOTH_WORDS). No cloth: none is."""
    from scipy.spatial import cKDTree
    tris = np.asarray(tris)
    out = np.zeros(len(tris), bool)
    if not len(tris):
        return out
    mats = fig.materials()
    part_names = [p.mesh_name for p in fig.parts]
    cloth = np.array([_is(part_names[fig.tri_part[t]], CLOTH_WORDS) or
                      _is(mats[fig.tri_material[t]].get("name", "") if 0 <= fig.tri_material[t] < len(mats) else "",
                          CLOTH_WORDS) for t in range(len(fig.T))])
    if not cloth.any():
        return out
    CT = fig.T[cloth]
    pts = np.concatenate([fig.X[CT].mean(1), fig.X[np.unique(CT.ravel())]])
    tree = cKDTree(pts)
    c = fig.X[fig.T[tris]].mean(1)
    n = fig.normals0[fig.T[tris]].mean(1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    d, idx = tree.query(c, k=min(12, len(pts)), distance_upper_bound=UNDER_CLOTH_M)
    if d.ndim == 1:
        d, idx = d[:, None], idx[:, None]
    for k in range(d.shape[1]):
        ok = np.isfinite(d[:, k])
        if not ok.any():
            continue
        v = pts[np.minimum(idx[:, k], len(pts) - 1)] - c
        front = (v * n).sum(1) > 0.5 * np.linalg.norm(v, axis=1)
        out |= ok & (front | (d[:, k] <= UNDER_CLOTH_TOUCH_M))
    return out


def figure_texels(fig, cover: bool = True) -> dict:
    """{group: (image, texel mask)} for the skin of a figure: 'face' (the head's colour picture), and the body's
    texels by region: chest, arms, hands, legs, neck (from the bone weights), each in its own picture.

    cover: the body's skin under the figure's own cloth (under_cloth) is kept apart, as '<group> (under cloth)': skin
    no still can show (the 3-D tool's audit, its build H: a suit's chest read lighter in the pictures, and no still
    showed it)."""
    from ..figure import regions as RG, skin as FS
    from ..scan import raster as RA
    regs = RG.find(fig)
    tri_img = FS._tri_image(fig)
    mats = fig.materials()
    out = {}
    part_names = [p.mesh_name for p in fig.parts]
    tri_name = np.array([part_names[k] for k in fig.tri_part])
    mat_name = np.array([(mats[m].get("name", "") if 0 <= m < len(mats) else "") for m in fig.tri_material])
    skin_tri = np.array([not _is(a, SKIN_SKIP) and not _is(b, ("cloth", "hair", "leather", "eye", "lash"))
                         for a, b in zip(tri_name, mat_name)]) & (tri_img >= 0)
    head_tri = skin_tri & np.array([_is(a, HEAD_NAMES) for a in tri_name])
    body_tri = skin_tri & ~head_tri
    # each body triangle's region: the region most of its points belong to
    groups = {"chest": ("chest", "waist"), "neck": ("neck",),
              "arms": ("upper_arm", "lower_arm"), "hands": ("hand",),
              "legs": ("upper_leg", "lower_leg", "foot")}
    member = {}
    for g, keys in groups.items():
        w = np.zeros(fig.N)
        for rn in regs.names:
            if any(k in rn for k in keys):
                w = np.maximum(w, regs.weight(rn))
        member[g] = w[fig.T].mean(axis=1)
    G = np.stack([member[g] for g in groups], 1)
    tri_group = np.where(G.max(1) > 0.3, np.argmax(G, 1), -1)

    def mask_of(tris, image):
        H, W = fig.image_array(image).shape[:2]
        m = np.zeros((H, W), bool)
        for (y0, x0, h, w), sub in FS._windows(fig, tris, H, W):
            P = fig.UV[fig.T[sub]].reshape(-1, 2) * (W, H) - 0.5 - (x0, y0)
            face, _, _ = RA.rasterize(P, np.zeros(len(P)), np.arange(len(P)).reshape(-1, 3), h, w)
            m[y0:y0 + h, x0:x0 + w] |= face >= 0
        return m
    if head_tri.any():
        im = int(np.bincount(tri_img[head_tri]).argmax())
        out["face"] = (im, mask_of(np.nonzero(head_tri & (tri_img == im))[0], im))
    under = np.zeros(len(fig.T), bool)
    if cover:
        bt = np.nonzero(body_tri)[0]
        under[bt] = under_cloth(fig, bt)
    for gi, g in enumerate(groups):
        sel = body_tri & (tri_group == gi)
        if sel.sum() < 20:
            continue
        im = int(np.bincount(tri_img[sel]).argmax())
        shown, covered = sel & ~under, sel & under
        if shown.sum() < SHOWN_LEAST * sel.sum():          # a fringe at the cloth's edge: the region is under cloth
            shown, covered = np.zeros_like(sel), sel
        if shown.sum() >= 20:
            out[g] = (im, mask_of(np.nonzero(shown & (tri_img == im))[0], im))
        if covered.sum() >= 20:
            out[g + UNDER] = (im, mask_of(np.nonzero(covered & (tri_img == im))[0], im))
    return out


def measure_figure(fig, lim: dict | None = None) -> dict:
    """The skin's tone in the figure's own colour pictures, by region, against the face. Skin under the figure's own
    cloth is judged apart: a difference there is at most a look, named 'under cloth' (no still shows it); a difference
    that is also in the skin that shows keeps its verdict."""
    T = figure_texels(fig)
    tones = {}
    for g, (im, m) in T.items():
        arr = fig.image_array(im)[..., :3].astype(np.float64) / 255.0
        tones[g] = tone_from(part_stats(arr, m, SM.Directions()))
    shown = {g: t for g, t in tones.items() if not g.endswith(UNDER)}
    res = judge_parts(shown, lim, min_share=0.0)
    covered = {g: t for g, t in tones.items() if g.endswith(UNDER)}
    if covered and tones.get("face"):
        rc = judge_parts({"face": tones["face"], **covered}, lim, min_share=0.0)
        for g, part in rc["parts"].items():
            v = part.get("verdict")
            res["parts"][g] = {**part, "verdict": LOOK if v == REDO else v, "under_cloth": True}
            if v in (LOOK, REDO):
                res["reasons"].append(f"look: under cloth: the {g[:-len(UNDER)]} reads "
                                      f"{' and '.join(part.get('reads') or []) or 'off'} against the face where the "
                                      f"figure's own cloth covers it (no still shows it)")
                if res["verdict"] == PASS:
                    res["verdict"] = LOOK
    res.update({"tones": tones, "pictures": {g: int(im) for g, (im, _) in T.items()}, "method": SM.METHOD,
                "under_cloth": sorted(g[:-len(UNDER)] for g in covered),
                "notes": ["measured in the colour pictures, under no light: a shader that lights the head and the "
                          "body differently shows only in a still (skin measure STILL)",
                          "skin under the figure's own cloth is judged apart: at most a look, named 'under cloth'"]})
    res["_texels"] = T
    return res


def match_figure(fig, deltas: dict | None = None, lim: dict | None = None,
                 only: tuple | list | None = None) -> tuple[dict, dict]:
    """The body's and hands' colour pictures brought to the face's tone: per picture, the pigment difference to the
    face (from the pictures themselves, or ``deltas`` {group: (d_mel, d_hae)} measured in a still), applied to the
    skin texels only, shading and shine left alone. ``only``: the groups to move (e.g. ['hands']); the rest are left
    as they are. Returns (images {index: uint8 array}, report)."""
    T = figure_texels(fig, cover=False)
    if only:
        T = {g: v for g, v in T.items() if g == "face" or g in set(only)}
    if "face" not in T:
        raise ValueError("no head picture found by the parts' names (head, face): nothing to match to")
    tones = {g: tone_from(part_stats(fig.image_array(im)[..., :3].astype(np.float64) / 255.0, m, SM.Directions()))
             for g, (im, m) in T.items()}
    ref = tones["face"]
    by_image: dict = {}
    for g, (im, m) in T.items():
        if g == "face" or im == T["face"][0] or not tones.get(g):
            continue
        if deltas and g in deltas:
            dm, dh = deltas[g]
        else:
            dm, dh = ref["melanin"] - tones[g]["melanin"], ref["haemoglobin"] - tones[g]["haemoglobin"]
        by_image.setdefault(im, []).append((g, m, dm, dh))
    images, report = {}, {}
    from scipy.ndimage import gaussian_filter
    for im, items in by_image.items():
        arr = fig.image_array(im)
        rgb = arr[..., :3].astype(np.float64) / 255.0
        out = rgb.copy()
        for g, m, dm, dh in items:
            w = gaussian_filter(m.astype(np.float32), 2.0)
            w = np.clip(w * 1.5, 0, 1)
            out = SM.match_pigments(out, w, dm, dh)
            report[g] = {"picture": int(im), "melanin_shift": round(float(dm), 4),
                         "haemoglobin_shift": round(float(dh), 4), "texels": int(m.sum())}
        new = arr.copy()
        new[..., :3] = np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)
        images[int(im)] = new
    return images, report
