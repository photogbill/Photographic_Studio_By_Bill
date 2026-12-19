"""Figure diet: a figure's pictures shrunk to a size budget, written as a copy (BUILD_PLAN_CHECK.md 0.3.10).

Pictures are halved one at a time, the one with the largest size against how much it is seen first, until the
figure is under the budget; never below a floor. Budgets are in MB of picture memory as a game engine holds them
(width x height x 4 bytes, with mipmaps a third more), which is what a texture budget means; the file's own MB are
reported too. "Seen": the share of the figure's surface the picture covers, weighted by its role (colour 1, normal
0.6, the rest 0.4) and by its place (head, face, eyes and hands 1; the body 0.7; a part under cloth or inside the
mouth 0.3). Points, faces, bones, shapes and UVs are not touched; only pictures change size.

Best for: bringing a delivered figure under a texture budget without choosing by hand. Weak at: a picture shared by
parts seen very differently (the most-seen use wins); detail painted at a scale that halving loses (pores, fine
print): the floor keeps the head's colour at 1024.
"""
from __future__ import annotations

import io

import numpy as np

FLOOR = 256
HEAD_FLOOR = 1024
ROLE = {"baseColorTexture": 1.0, "normalTexture": 0.6}
PLACE = (("eye", 1.0), ("head", 1.0), ("face", 1.0), ("hand", 1.0), ("lash", 0.6), ("teeth", 0.3), ("tongue", 0.3),
         ("mouth", 0.3), ("gum", 0.3), ("body", 0.7), ("skin", 0.7))


def _mem(w: int, h: int) -> float:
    return w * h * 4 * 4 / 3 / 1e6


def _encode(arr: np.ndarray, mime: str) -> int:
    from PIL import Image
    b = io.BytesIO()
    pic = Image.fromarray(np.ascontiguousarray(arr))
    if mime == "image/jpeg":
        pic.convert("RGB").save(b, "JPEG", quality=95, subsampling=0)
    else:
        pic.save(b, "PNG", optimize=False)
    return b.tell()


def usage(fig) -> dict:
    """Per picture: its roles, the parts and materials that use it, its share of the surface, its place weight."""
    doc = fig.doc
    mats = fig.materials()
    texsrc = [t.get("source") for t in doc.get("textures", [])]
    area = np.linalg.norm(np.cross(fig.X[fig.T[:, 1]] - fig.X[fig.T[:, 0]], fig.X[fig.T[:, 2]] - fig.X[fig.T[:, 0]]),
                          axis=1) * 0.5
    total = float(area.sum()) or 1.0
    names = [p.mesh_name for p in fig.parts]
    out = {i: {"roles": set(), "parts": set(), "materials": set(), "surface": 0.0, "place": 0.3}
           for i in range(len(doc.get("images", [])))}
    for mi, m in enumerate(mats):
        slots = dict((m.get("pbrMetallicRoughness") or {}))
        slots.update({k: m[k] for k in ("normalTexture", "occlusionTexture", "emissiveTexture") if k in m})
        tri = fig.tri_material == mi
        a = float(area[tri].sum()) / total
        parts = {names[k] for k in np.unique(fig.tri_part[tri])} if tri.any() else set()
        for slot, t in slots.items():
            if not isinstance(t, dict) or "index" not in t:
                continue
            src = texsrc[t["index"]] if t["index"] < len(texsrc) else None
            if src is None or src not in out:
                continue
            u = out[src]
            u["roles"].add(slot)
            u["parts"] |= parts
            u["materials"].add(m.get("name", str(mi)))
            u["surface"] += a
            label = " ".join(list(parts) + [m.get("name", "")]).lower()
            pw = 0.7
            for word, w in PLACE:
                if word in label:
                    pw = w
                    break
            if any(k in label for k in ("cloth", "costume", "dress", "coat", "shirt", "shoe", "boot")):
                pw = max(pw, 0.8)
            u["place"] = max(u["place"], pw)
    return out


def plan(fig, budget_mb: float, measure: str = "memory", floor: int = FLOOR, head_floor: int = HEAD_FLOOR):
    """Which pictures to shrink to what size. Returns (sizes {image: (w, h)}, report)."""
    use = usage(fig)
    imgs = {}
    for i, im in enumerate(fig.doc.get("images", [])):
        arr = fig.image_array(i)
        h, w = arr.shape[:2]
        u = use[i]
        role = max([ROLE.get(r, 0.4) for r in u["roles"]] or [0.4])
        seen = max(0.02, (0.2 + u["surface"]) * role * u["place"])
        is_head_colour = "baseColorTexture" in u["roles"] and u["place"] >= 1.0 and any(
            k in " ".join(u["parts"]).lower() for k in ("head", "face"))
        fl = head_floor if is_head_colour else floor
        bv = fig.doc["bufferViews"][im["bufferView"]]
        imgs[i] = {"w": w, "h": h, "file": bv["byteLength"], "mime": im.get("mimeType", "image/png"), "seen": seen,
                   "floor": fl, "roles": sorted(u["roles"]), "parts": sorted(u["parts"])}

    def total(sizes):
        if measure == "memory":
            return sum(_mem(*sizes[i]) for i in imgs)
        return sum(imgs[i]["file"] * (sizes[i][0] * sizes[i][1]) / (imgs[i]["w"] * imgs[i]["h"]) / 1e6 for i in imgs)
    sizes = {i: (d["w"], d["h"]) for i, d in imgs.items()}
    before = total(sizes)
    steps = []
    while total(sizes) > budget_mb:
        cand = [(( _mem(*sizes[i]) if measure == "memory" else imgs[i]["file"] * sizes[i][0] * sizes[i][1] /
                   (imgs[i]["w"] * imgs[i]["h"]) / 1e6) / d["seen"], i) for i, d in imgs.items()
                if min(sizes[i]) // 2 >= d["floor"]]
        if not cand:
            break
        _, i = max(cand)
        sizes[i] = (sizes[i][0] // 2, sizes[i][1] // 2)
        steps.append({"image": i, "to": list(sizes[i])})
    rep = {"measure": measure, "budget_mb": budget_mb, "before_mb": round(before, 3),
           "planned_mb": round(total(sizes), 3), "under_budget": total(sizes) <= budget_mb, "steps": steps,
           "pictures": {i: dict(d, to=list(sizes[i])) for i, d in imgs.items()},
           "memory_before_mb": round(sum(_mem(d["w"], d["h"]) for d in imgs.values()), 3),
           "memory_after_mb": round(sum(_mem(*sizes[i]) for i in imgs), 3),
           "file_before_mb": round(sum(d["file"] for d in imgs.values()) / 1e6, 1)}
    if not rep["under_budget"]:
        rep["note"] = "every picture is at its floor and the figure is still over the budget"
    return {i: s for i, s in sizes.items() if s != (imgs[i]["w"], imgs[i]["h"])}, rep


def shrink(fig, sizes: dict) -> dict:
    """The resized pictures (Lanczos), as uint8 arrays ready for glb.write."""
    from PIL import Image
    out = {}
    for i, (w, h) in sizes.items():
        arr = fig.image_array(i)
        out[i] = np.asarray(Image.fromarray(arr).resize((w, h), Image.LANCZOS))
    return out
