"""What every check shares: reading a picture, finding the one person in it (closer when they are small in the
frame), numbers that say how they were got, verdicts, and the drawing of what was found (BUILD_PLAN_CHECK.md 0.2).

The body finder (BlazePose, local/people.py) and the face mesh (local/faces.py) were trained on photographs. On a
generated or costumed picture they usually still read the person; when they do not (no person, a low confidence,
points that fall off the person's outline) the picture is said to be unreadable and every check built on it
answers ``look``, never ``pass``.
"""
from __future__ import annotations

import math
import os

import numpy as np
from scipy.ndimage import label, zoom

from ... import log as slog
from ..local import people as pp

log = slog.get("engine.check")

PASS, LOOK, REDO = "pass", "look", "redo"
_RANK = {PASS: 0, LOOK: 1, REDO: 2}
MEASURED, ESTIMATED = "measured", "estimated"
COLOUR = {MEASURED: "cyan", ESTIMATED: "amber"}
VERDICT_RGB = {PASS: (60, 200, 90), LOOK: (240, 170, 40), REDO: (230, 50, 50)}
HOW_RGB = {MEASURED: (40, 220, 230), ESTIMATED: (240, 170, 40)}


class NotReadable(Exception):
    """The picture cannot be judged at all (it does not open, or it holds nothing like a person)."""


def num(value, how: str = MEASURED, unit: str = "", digits: int = 3) -> dict:
    """A number that says how it was got (cyan measured, amber estimated)."""
    v = None if value is None or (isinstance(value, float) and not math.isfinite(value)) else round(float(value),
                                                                                                    digits)
    d = {"value": v, "how": how, "colour": COLOUR[how]}
    if unit:
        d["unit"] = unit
    return d


def worst(*verdicts) -> str:
    vs = [v for v in verdicts if v]
    return max(vs, key=lambda v: _RANK[v]) if vs else PASS


class Verdict:
    """Checks collected one by one: each reason carries its own verdict; a check takes its worst reason's, the whole
    takes the worst check's."""

    def __init__(self):
        self.items: dict = {}
        self.lines: list = []

    def add(self, name: str, verdict: str, reason: str = "", **values) -> dict:
        it = self.items.setdefault(name, {"verdict": PASS, "reasons": []})
        it["verdict"] = worst(it["verdict"], verdict)
        if reason:
            it["reasons"].append(f"{verdict}: {reason}")
            self.lines.append((verdict, reason))
        it.update(values)
        return it

    @property
    def verdict(self) -> str:
        return worst(*(i["verdict"] for i in self.items.values()))

    def reasons(self) -> list:
        out = []
        for k in (REDO, LOOK):
            out += [f"{k}: {r}" for v, r in self.lines if v == k]
            out += [f"{k}: {n}" for n, i in self.items.items() if i["verdict"] == k and not i["reasons"]]
        return out

    def result(self) -> dict:
        return {"verdict": self.verdict, "reasons": self.reasons(), "checks": self.items}


def band(value, lo: float, hi: float, slack: float) -> str:
    """pass inside [lo, hi], look within ``slack`` (a share of the range's middle) outside it, redo beyond."""
    if value is None:
        return LOOK
    if lo <= value <= hi:
        return PASS
    m = slack * 0.5 * (abs(lo) + abs(hi))
    return LOOK if lo - m <= value <= hi + m else REDO


# ------------------------------------------------------------------------------------------ pictures
def load(path: str) -> np.ndarray:
    """A picture as float RGB 0..1 (alpha laid on mid grey). Raws open through the Studio's develop."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".tif", ".tiff"):
        import tifffile
        a = tifffile.imread(path)
        a = a.astype(np.float32) / (65535.0 if a.dtype == np.uint16 else 255.0 if a.dtype == np.uint8 else 1.0)
    elif ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
        from PIL import Image
        with Image.open(path) as im:
            im.load()
            if im.mode in ("I;16", "I;16B", "I"):
                a = np.asarray(im, np.float32) / 65535.0
            else:
                a = np.asarray(im.convert("RGBA" if "A" in im.mode or im.mode == "P" else "RGB"), np.float32) / 255.0
    else:
        raise NotReadable(f"{os.path.basename(path)}: a check reads PNG, JPEG or TIFF (develop a raw first: "
                          "edit --format png)")
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, -1)
    if a.shape[-1] == 4:
        al = a[..., 3:4]
        a = a[..., :3] * al + 0.5 * (1.0 - al)
    return np.clip(a[..., :3], 0.0, 1.0).astype(np.float32)


def _resize(a: np.ndarray, f: float, order: int = 1) -> np.ndarray:
    if abs(f - 1.0) < 1e-3:
        return a
    fs = (f, f) + (1,) * (a.ndim - 2)
    return zoom(a, fs, order=order, mode="nearest", grid_mode=True)


def _box_from_background(img: np.ndarray):
    """Where something stands out from a plain backdrop (the colour of the picture's border): (x0, y0, x1, y1), or
    None. For renders and studio pictures; on a busy photograph it finds the whole frame and is not used."""
    h, w = img.shape[:2]
    b = np.concatenate([img[:4].reshape(-1, 3), img[-4:].reshape(-1, 3), img[:, :4].reshape(-1, 3),
                        img[:, -4:].reshape(-1, 3)])
    med = np.median(b, axis=0)
    spread = np.percentile(np.abs(b - med).max(axis=1), 95)
    d = np.abs(img - med).max(axis=-1)
    m = d > max(0.06, 2.5 * spread)
    lab, n = label(m)
    if n == 0:
        return None
    sizes = np.bincount(lab.ravel())[1:]
    keep = np.nonzero(sizes >= max(50, 0.2 * sizes.max()))[0] + 1
    ys, xs = np.nonzero(np.isin(lab, keep))
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    if (x1 - x0) * (y1 - y0) > 0.85 * w * h:
        return None
    return int(x0), int(y0), int(x1), int(y1)


def _find_once(img: np.ndarray) -> dict:
    from ..local import faces as ff
    F = ff.find(img)
    r = pp.find(img, [f["pts"] for f in F] if F else None)
    r["faces"] = F
    return r


def find_person(img: np.ndarray, work: int = 1024) -> dict:
    """The person in a picture: {"pts" (33, 3) image pixels with how sure, "conf", "mask" (h, w), "classes"
    (h, w, 6) or None, "face" (468, 2) or None, "people" (how many found), "readable", "why", "crop"}.
    A small person (a render of a whole figure in a wide frame) is found again on a crop around them."""
    h, w = img.shape[:2]
    f = min(1.0, work / max(h, w))
    small = _resize(img, f) if f < 1.0 else img
    r = _find_once(small)
    crop = None
    box = None
    if r["people"]:
        P = r["people"][0]["pts"]
        m = r["mask"] > 0.5
        ys, xs = np.nonzero(m) if m.any() else (P[:, 1], P[:, 0])
        box = (xs.min() / f, ys.min() / f, (xs.max() + 1) / f, (ys.max() + 1) / f)
    else:
        box = _box_from_background(img)
    if box is not None and (box[3] - box[1]) < 0.55 * h:
        x0, y0, x1, y1 = box
        bh = y1 - y0
        cx = 0.5 * (x0 + x1)
        side = 1.3 * max(bh, x1 - x0)
        X0, Y0 = int(max(0, cx - side / 2)), int(max(0, y0 - 0.15 * bh))
        X1, Y1 = int(min(w, cx + side / 2)), int(min(h, y1 + 0.15 * bh))
        sub = img[Y0:Y1, X0:X1]
        g = work / max(sub.shape[:2])
        r2 = _find_once(_resize(sub, g))
        if r2["people"] and (not r["people"] or r2["people"][0]["conf"] >= r["people"][0]["conf"] - 0.05):
            r, f, crop = r2, g, (X0, Y0, X1, Y1)
    out = _to_frame(r, f, crop, h, w)
    return _judge_readable(out)


def _to_frame(r: dict, f: float, crop, h: int, w: int) -> dict:
    """Points and maps found on a scaled (and perhaps cropped) copy, put back in the picture's own pixels."""
    ox, oy = (crop[0], crop[1]) if crop else (0, 0)

    def pts(P):
        P = np.asarray(P, float).copy()
        P[:, :2] = P[:, :2] / f + [ox, oy]
        return P

    def full(m):
        if m is None:
            return None
        up = _resize(m, 1.0 / f)
        if crop:
            X0, Y0, X1, Y1 = crop
            out = np.zeros((h, w) + m.shape[2:], np.float32)
            if m.ndim == 3:
                out[..., 0] = 1.0                             # the background class outside the crop
            hh, ww = min(Y1 - Y0, up.shape[0]), min(X1 - X0, up.shape[1])
            out[Y0:Y0 + hh, X0:X0 + ww] = up[:hh, :ww]
            return out
        return up[:h, :w]
    people = [{"pts": pts(p["pts"]), "conf": float(p["conf"])} for p in r["people"]]
    face = pts(np.c_[r["faces"][0]["pts"], np.ones(len(r["faces"][0]["pts"]))])[:, :2] if r.get("faces") else None
    return {"people": people, "pts": people[0]["pts"] if people else None, "conf": people[0]["conf"] if people else 0.0,
            "mask": full(r["mask"]), "classes": full(r.get("classes")), "face": face, "crop": crop,
            "faces": len(r.get("faces") or [])}


def _judge_readable(o: dict) -> dict:
    why = []
    if o["pts"] is None:
        why.append("the body finder found no person")
    else:
        P, m = o["pts"], o["mask"]
        if o["conf"] < 0.7:
            why.append(f"the body finder is not sure there is a person ({o['conf']:.2f})")
        key = [pp.L_SH, pp.R_SH, pp.L_HIP, pp.R_HIP, pp.L_KN, pp.R_KN, pp.L_AN, pp.R_AN, pp.L_EL, pp.R_EL]
        h, w = m.shape
        on = []
        for k in key:
            x, y = int(round(P[k, 0])), int(round(P[k, 1]))
            if 0 <= x < w and 0 <= y < h:
                r = max(2, int(0.01 * max(h, w)))
                on.append(m[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].max() > 0.5)
            else:
                on.append(False)
        share = float(np.mean(on))
        o["points_on_person"] = round(share, 2)
        if share < 0.8:
            why.append(f"only {share:.0%} of the body points fall on the person's outline")
        if o["face"] is None:
            why.append("no face found")
    o["readable"] = not why
    o["why"] = why
    return o


def person_only(o: dict) -> np.ndarray:
    """The person mask (boolean) kept to the pieces that touch the body's own bones (the shoulders-hips torso line
    and each limb): stray bits of floor, a backdrop's edge or another figure are dropped."""
    m = o["mask"] > 0.5
    P = o.get("pts")
    if P is None or not m.any():
        return m
    lab, n = label(m)
    if n <= 1:
        return m
    keep = set()
    h, w = m.shape
    for a, b in SKELETON:
        for t in np.linspace(0.0, 1.0, 9):
            x, y = (P[a, :2] + (P[b, :2] - P[a, :2]) * t).round().astype(int)
            if 0 <= x < w and 0 <= y < h and lab[y, x]:
                keep.add(int(lab[y, x]))
    if not keep:
        return m
    return np.isin(lab, sorted(keep))


def person_count(o: dict, min_share: float = 0.02) -> tuple:
    """(people the body finder found, separate person-sized pieces of the outline)."""
    m = o["mask"] > 0.5
    lab, n = label(m)
    sizes = np.bincount(lab.ravel())[1:] if n else np.zeros(0)
    big = int(np.sum(sizes >= min_share * m.size)) if n else 0
    return len([p for p in o["people"] if p["conf"] >= 0.6]), big


# ------------------------------------------------------------------------------------------ geometry
def angle_between(u, v) -> float:
    u, v = np.asarray(u, float), np.asarray(v, float)
    c = float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def frame_of(P: np.ndarray) -> dict:
    """The body's own frame from its points (image pixels): up (unit, toward the head), side (unit, toward the
    person's left as seen ... their right on screen), shoulder and hip centres, torso length."""
    sh = P[[pp.L_SH, pp.R_SH], :2].mean(axis=0)
    hp = P[[pp.L_HIP, pp.R_HIP], :2].mean(axis=0)
    up = sh - hp
    T = float(np.hypot(*up))
    up = up / (T + 1e-9)
    side = np.array([up[1], -up[0]])
    return {"up": up, "side": side, "sh": sh, "hip": hp, "T": T}


# ------------------------------------------------------------------------------------------ drawing
def font(size: int):
    from PIL import ImageFont
    for f in ("DejaVuSans.ttf", "arial.ttf", "Arial.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def canvas(img: np.ndarray, long_edge: int = 1100):
    from PIL import Image
    a = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    im = Image.fromarray(a)
    s = long_edge / max(im.size)
    if s < 1.0:
        im = im.resize((int(im.size[0] * s), int(im.size[1] * s)), Image.LANCZOS)
    else:
        s = 1.0
    return im, s


SKELETON = ((pp.L_SH, pp.R_SH), (pp.L_SH, pp.L_EL), (pp.L_EL, pp.L_WR), (pp.R_SH, pp.R_EL), (pp.R_EL, pp.R_WR),
            (pp.L_SH, pp.L_HIP), (pp.R_SH, pp.R_HIP), (pp.L_HIP, pp.R_HIP), (pp.L_HIP, pp.L_KN), (pp.L_KN, pp.L_AN),
            (pp.R_HIP, pp.R_KN), (pp.R_KN, pp.R_AN), (pp.L_AN, pp.L_FT), (pp.R_AN, pp.R_FT))


def draw_skeleton(d, P, s: float, colour=(40, 220, 230), width: int = 3) -> None:
    if P is None:
        return
    for a, b in SKELETON:
        d.line([tuple(P[a, :2] * s), tuple(P[b, :2] * s)], fill=colour, width=width)
    for k in range(11, 33):
        x, y = P[k, :2] * s
        d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=colour)


def banner(im, verdict: str, lines: list, title: str = ""):
    """The verdict and its reasons in a band under the picture."""
    from PIL import Image, ImageDraw
    f1, f2 = font(26), font(17)
    lines = [ln for ln in lines if ln][:14]
    H = 46 + 22 * len(lines) + 10
    out = Image.new("RGB", (im.size[0], im.size[1] + H), (18, 18, 22))
    out.paste(im, (0, 0))
    d = ImageDraw.Draw(out)
    y = im.size[1] + 8
    d.rectangle([0, im.size[1], out.size[0], im.size[1] + 4], fill=VERDICT_RGB[verdict])
    d.text((10, y), f"{verdict.upper()}  {title}", fill=VERDICT_RGB[verdict], font=f1)
    y += 36
    for ln in lines:
        c = VERDICT_RGB[REDO] if ln.startswith("redo") else VERDICT_RGB[LOOK] if ln.startswith("look") else (210, 210,
                                                                                                             210)
        d.text((12, y), ln[:150], fill=c, font=f2)
        y += 22
    return out


def save_jpeg(im, path: str) -> str:
    im.convert("RGB").save(path, quality=90)
    return path


# ------------------------------------------------------------------------------------------ the same person?
def srgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """sRGB 0..1 (display) to OKLab (Ottosson 2020)."""
    c = np.asarray(rgb, np.float64)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                   [0.0883024619, 0.2817188376, 0.6299787005]])
    M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                   [0.0259040371, 0.7827717662, -0.8086757660]])
    lms = np.cbrt(lin @ M1.T)
    return lms @ M2.T


FACE_SKIN_POINTS = (10, 151, 9, 108, 337, 50, 280, 101, 330, 117, 346, 205, 425, 6, 197, 18, 200)


def face_tone(img: np.ndarray, face: np.ndarray) -> np.ndarray | None:
    """The face's skin in OKLab (median of small patches on the forehead, cheeks, nose bridge and chin)."""
    if face is None:
        return None
    h, w = img.shape[:2]
    r = max(2, int(0.025 * float(np.hypot(*(face[234] - face[454])))))
    px = []
    for k in FACE_SKIN_POINTS:
        x, y = int(round(face[k, 0])), int(round(face[k, 1]))
        if r <= x < w - r and r <= y < h - r:
            px.append(img[y - r:y + r + 1, x - r:x + r + 1].reshape(-1, 3))
    if not px:
        return None
    return np.median(srgb_to_oklab(np.concatenate(px)), axis=0)


def face_shape(face: np.ndarray) -> np.ndarray:
    X = np.asarray(face, float)[:, :2]
    X = X - X.mean(axis=0)
    return X / np.sqrt((X ** 2).sum())


def face_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Procrustes distance between two face meshes (0 = the same shape; 0.02-0.035 is the same generated person
    drawn twice; a different person reads higher)."""
    A, B = face_shape(a), face_shape(b)
    U, _, Vt = np.linalg.svd(A.T @ B)
    return float(np.sqrt(((A @ (U @ Vt) - B) ** 2).sum()))


SAME_LIMITS = {"face_shape_look": 0.040, "face_shape_redo": 0.060, "face_light_look": 0.06, "face_light_redo": 0.12,
               "face_hue_look": 0.025, "face_hue_redo": 0.05,
               # the look around the face (a moustache, the hair's colour): the face mesh's shape and skin do not see a
               # moustache lost or grey hair turned brown (a real pair: shape 0.035, skin alike, plainly another man)
               "lip_band_look": 0.08, "hair_colour_look": 0.08}

LIP_BAND = ((2, 0), (98, 37), (327, 267))          # between the nose's foot and the upper lip: where a moustache grows
CHEEKS = (205, 425, 50, 280)


def _patch_lab(img: np.ndarray, pts, r: int):
    h, w = img.shape[:2]
    px = []
    for x, y in pts:
        x, y = int(round(x)), int(round(y))
        if r <= x < w - r and r <= y < h - r:
            px.append(img[y - r:y + r + 1, x - r:x + r + 1].reshape(-1, 3))
    return np.median(srgb_to_oklab(np.concatenate(px)), axis=0) if px else None


def face_marks(img: np.ndarray, face: np.ndarray) -> dict:
    """What the face mesh's shape does not see: the upper-lip band's lightness against the cheeks' (a moustache reads
    darker), and the hair's colour just above the forehead, both in OKLab. Either is None where it cannot be read."""
    if face is None:
        return {"lip_band": None, "hair": None}
    F = np.asarray(face, float)[:, :2]
    width = float(np.hypot(*(F[234] - F[454])))
    r = max(2, int(0.03 * width))
    lip = _patch_lab(img, [0.5 * (F[a] + F[b]) for a, b in LIP_BAND], r)
    cheek = _patch_lab(img, [F[k] for k in CHEEKS], r)
    up = F[10] - F[152]
    up = up / max(float(np.hypot(*up)), 1e-6)
    hair = _patch_lab(img, [F[10] + up * 0.12 * width + side * 0.12 * width * np.array([1.0, 0.0])
                            for side in (-1.0, 0.0, 1.0)], r)
    return {"lip_band": None if lip is None or cheek is None else float(lip[0] - cheek[0]), "hair": hair}


def hand_tone(img: np.ndarray, o: dict) -> np.ndarray | None:
    """The skin of the hands in OKLab (patches between wrist and knuckles), only where the parts model calls it
    skin (gloves are not skin); None when no hand shows skin."""
    P, cl = o.get("pts"), o.get("classes")
    if P is None:
        return None
    h, w = img.shape[:2]
    px = []
    for wr, idx, pk in ((pp.L_WR, pp.L_IDX, 17), (pp.R_WR, pp.R_IDX, 18)):
        c = 0.5 * (P[wr, :2] + 0.5 * (P[idx, :2] + P[pk, :2]))
        r = max(2, int(0.25 * float(np.hypot(*(P[idx, :2] - P[wr, :2])))))
        x, y = int(round(c[0])), int(round(c[1]))
        if not (r <= x < w - r and r <= y < h - r):
            continue
        patch = img[y - r:y + r + 1, x - r:x + r + 1].reshape(-1, 3)
        if cl is not None:
            k = np.argmax(cl[y - r:y + r + 1, x - r:x + r + 1], axis=-1).reshape(-1)
            patch = patch[(k == 2) | (k == 3)]
        if len(patch) >= 9:
            px.append(patch)
    if not px:
        return None
    return np.median(srgb_to_oklab(np.concatenate(px)), axis=0)


def _tone_verdict(ta, tb, lim):
    if ta is None or tb is None:
        return None, None, None
    dl = float(abs(ta[0] - tb[0]))
    dab = float(np.hypot(*(ta[1:] - tb[1:])))
    v = worst(PASS if dl < lim["face_light_look"] else LOOK if dl < lim["face_light_redo"] else REDO,
              PASS if dab < lim["face_hue_look"] else LOOK if dab < lim["face_hue_redo"] else REDO)
    return v, dl, dab


def same_person(img_a, o_a, img_b, o_b, limits: dict | None = None) -> dict:
    """Is the person in two pictures the same person (the bare picture against the dressed one)? The face's shape
    (Procrustes distance of the two face meshes), and the skin, by two independent patches: the face and the hands
    (where the hands show skin in both). Not the same person: the shape and the skin both differ. A different skin:
    face and hands agree. One measure alone: look."""
    lim = dict(SAME_LIMITS, **(limits or {}))
    if o_a.get("face") is None or o_b.get("face") is None:
        return {"verdict": LOOK, "reasons": ["no face in one of the pictures: the same person cannot be checked"]}
    d = face_distance(o_a["face"], o_b["face"])
    fv, fdl, fdab = _tone_verdict(face_tone(img_a, o_a["face"]), face_tone(img_b, o_b["face"]), lim)
    hv, hdl, hdab = _tone_verdict(hand_tone(img_a, o_a), hand_tone(img_b, o_b), lim)
    shape_v = PASS if d < lim["face_shape_look"] else LOOK if d < lim["face_shape_redo"] else REDO
    reasons = []
    if shape_v != PASS:
        reasons.append(f"the face's shape differs ({d:.3f}; the same person drawn twice reads under "
                       f"{lim['face_shape_look']})")
    if fv and fv != PASS:
        reasons.append(f"the face's skin differs (lightness {fdl:.3f}, colour {fdab:.3f} in OKLab)")
    if hv and hv != PASS:
        reasons.append(f"the hands' skin differs (lightness {hdl:.3f}, colour {hdab:.3f} in OKLab)")
    ma, mb = face_marks(img_a, o_a["face"]), face_marks(img_b, o_b["face"])
    lip_d = None if ma["lip_band"] is None or mb["lip_band"] is None else abs(ma["lip_band"] - mb["lip_band"])
    hair_d = None if ma["hair"] is None or mb["hair"] is None else float(np.linalg.norm(ma["hair"] - mb["hair"]))
    lip_v = lip_d is not None and lip_d >= lim["lip_band_look"]
    hair_v = hair_d is not None and hair_d >= lim["hair_colour_look"]
    if lip_v:
        reasons.append(f"the upper lip differs against the cheeks ({lip_d:.3f} in lightness: a moustache or beard "
                       f"come or gone)")
    if hair_v:
        reasons.append(f"the hair's colour above the forehead differs ({hair_d:.3f} in OKLab)")
    skin_two = fv not in (None, PASS) and hv not in (None, PASS)
    who_two = shape_v != PASS and fv not in (None, PASS)
    look_two = lip_v and hair_v
    if who_two:
        v, lead = REDO, "not the same person, by two measures that agree: "
    elif look_two:
        v, lead = REDO, "not the same person's look, by the upper lip and the hair, which agree: "
    elif skin_two and REDO in (fv, hv):
        v, lead = REDO, "the skin is not the same person's, by face and hands, which agree: "
    elif reasons:
        v, lead = LOOK, ""
    else:
        v, lead = PASS, ""
    if lead:
        reasons = [lead + "; ".join(reasons)]
    return {"verdict": v, "reasons": reasons, "face_shape_distance": num(d, MEASURED, "", 4),
            "face_lightness_difference": num(fdl, MEASURED, "", 4), "face_colour_difference": num(fdab, MEASURED, "",
                                                                                                  4),
            "hands_lightness_difference": num(hdl, MEASURED, "", 4),
            "hands_colour_difference": num(hdab, MEASURED, "", 4),
            "upper_lip_difference": num(lip_d, MEASURED, "", 4),
            "hair_colour_difference": num(hair_d, MEASURED, "", 4)}
