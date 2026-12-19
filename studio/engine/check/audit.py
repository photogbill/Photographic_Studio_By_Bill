"""audit person: every check that applies, run over one finished person (its pictures, its figure, its stills),
giving one JSON and one contact sheet with every flag in colour (BUILD_PLAN_CHECK.md 1.7).

A folder of the 3-D tool's person is searched (or the files are named one by one): the bare start picture and the
dressed one (a sibling ``_bare_pictures`` folder named after the person, newest first), the delivered figure (the
newest ``stages/*person_deliver*/model.glb``, else the newest ``model.glb`` under ``stages``) and its stills (the
newest ``gate/*_person`` folder: the front full-length still and the waist-up one). What is not found is said and
skipped, never guessed."""
from __future__ import annotations

import glob
import os

import numpy as np

from . import common as C
from .common import LOOK, PASS


def _newest(paths):
    paths = [p for p in paths if os.path.exists(p)]
    return max(paths, key=os.path.getmtime) if paths else None


def discover(folder: str) -> dict:
    folder = os.path.abspath(folder)
    name = os.path.basename(folder.rstrip("\\/"))
    found = {"folder": folder}
    pics = sorted(glob.glob(os.path.join(os.path.dirname(folder), "_bare_pictures", name + "_*")))
    d = _newest(pics)
    if d:
        found["bare"] = os.path.join(d, "bare.png") if os.path.isfile(os.path.join(d, "bare.png")) else None
        found["dressed"] = os.path.join(d, "body_source.png") if os.path.isfile(os.path.join(d, "body_source.png")) \
            else None
    fig = _newest(glob.glob(os.path.join(folder, "stages", "*person_deliver*", "model.glb"))) or \
        _newest(glob.glob(os.path.join(folder, "stages", "*", "model.glb")))
    found["figure"] = fig
    gate = _newest([g for g in glob.glob(os.path.join(folder, "gate", "*_person")) if os.path.isdir(g)])
    if gate:
        for k, f in (("still_front", "full_length_front.png"), ("still_waist", "waist_up.png")):
            p = os.path.join(gate, f)
            found[k] = p if os.path.isfile(p) else None
    return found


def run(found: dict, height_m: float | None, out_dir: str, save, budget_mb: float = 512.0) -> dict:
    """Every check that applies. ``save(image, tag)`` writes a view and returns its path."""
    from . import picture as CP, pose as CO, render as CR, skintone as STN
    res = {"found": {k: v for k, v in found.items()}, "checks": {}, "skipped": []}
    cache = {}

    def open_(p):
        if p not in cache:
            img = C.load(p)
            cache[p] = (img, C.find_person(img))
        return cache[p]

    def add(key, r, view):
        r.pop("_draw", None)
        r.pop("_masks", None)
        r.pop("_texels", None)
        res["checks"][key] = {"verdict": r["verdict"], "reasons": r.get("reasons", []), "view": view, "result": r}
    bare, dressed = found.get("bare"), found.get("dressed")
    if bare:
        img, o = open_(bare)
        r = CP.judge(img, o)
        if dressed:
            img2, o2 = open_(dressed)
            sp = C.same_person(img, o, img2, o2)
            r["same_person"] = sp
            r["reasons"] += [f"{sp['verdict']}: {x}" for x in sp["reasons"]]
            r["verdict"] = C.worst(r["verdict"], sp["verdict"])
        add("bare picture", r, save(CP.draw(img, o, r, "bare picture"), "audit_bare"))
    else:
        res["skipped"].append("bare picture: not found")
    if dressed:
        img, o = open_(dressed)
        r = CP.judge(img, o)
        add("dressed picture", r, save(CP.draw(img, o, r, "dressed picture"), "audit_dressed"))
    else:
        res["skipped"].append("dressed picture: not found")
    if bare and dressed:
        (a, oa), (b, ob) = open_(bare), open_(dressed)
        r = CO.compare(a, oa, b, ob)
        add("pose: bare against dressed", r, save(CO.draw(a, oa, b, ob, r, "pose"), "audit_pose"))
    if found.get("still_front") and dressed:
        (s, os_), (p, op) = open_(found["still_front"]), open_(dressed)
        r = CR.compare(s, os_, p, op, height_m)
        add("render: front still against dressed", r, save(CR.draw(p, s, r, "render"), "audit_render"))
    else:
        res["skipped"].append("render: no front still or no dressed picture")
    st = found.get("still_waist") or found.get("still_front")
    if st:
        img, o = open_(st)
        if o["pts"] is not None and o.get("face") is not None:
            r = STN.measure_picture(img, o, None, "still")
            masks = r.get("_masks", {})
            view = img * 0.5 + 0.25
            cols = {"face": (0.2, 0.85, 0.9), "neck": (0.9, 0.9, 0.3), "chest": (0.95, 0.5, 0.2),
                    "arms": (0.6, 0.4, 0.95), "hands": (0.95, 0.3, 0.6), "legs": (0.4, 0.9, 0.4)}
            for n, m in masks.items():
                view[m] = 0.4 * view[m] + 0.6 * np.asarray(cols[n])
            im, _ = C.canvas(view)
            add("skin tone in the still", r, save(C.banner(im, r["verdict"], r["reasons"], "skin tone"),
                                                   "audit_skin"))
        else:
            res["skipped"].append("skin tone in the still: no face found in it")
    fig = found.get("figure")
    if fig:
        from ..figure import glb as FG, seams as SE, diet as DT
        F = FG.Figure(fig)
        r = STN.measure_figure(F)
        add("skin tone in the figure's pictures", r, None)
        sm = SE.check(F)
        v = LOOK if (sm["open_seams"] or any(x.get("swings_clear") for x in sm["loose"])) else PASS
        reasons = [f"look: open seam in the garment, {x['length_m'] * 100:.0f} cm at the {x['region']}"
                   for x in sm["open_seams"][:6]]
        reasons += [f"look: a garment piece not joined to the rest at the {x['region']}"
                    + (" swings clear of the body" if x.get("swings_clear") else "") for x in sm["loose"][:4]]
        add("garment seams and pieces", {"verdict": v, "reasons": reasons, **sm}, None)
        _, dp = DT.plan(F, float(budget_mb))
        v = PASS if dp["before_mb"] <= float(budget_mb) else LOOK
        add("picture budget", {"verdict": v, "reasons": [] if v == PASS else [
            f"look: pictures {dp['before_mb']:.0f} MB in memory, over {float(budget_mb):g} (figure diet brings them to "
            f"{dp['planned_mb']:.0f})"], **{k: dp[k] for k in ("before_mb", "planned_mb", "memory_before_mb",
                                                              "file_before_mb")}}, None)
    else:
        res["skipped"].append("figure: no delivered model.glb found")
    # every finding with the mend on the person's figure (BUILD_PLAN_MEND.md M12): figure mend --from this JSON
    from ..figure import mend as MD
    finds = []
    rr = res["checks"].get("render: front still against dressed")
    if rr:
        finds += MD.render_findings(rr["result"])
    if fig:
        from ..figure import tools as FT
        try:
            finds += MD.check(FT.new_state(F), tone=True)["findings"]
        except ValueError as e:                           # a figure the check cannot read: said, not a fault
            res["skipped"].append(f"figure findings: {e}")
    rs = res["checks"].get("skin tone in the still")
    if rs:
        for f in MD.tone_findings(rs["result"], figure=False):
            f["finding"] = "still_" + f["finding"]
            if fig:
                f["command"] = f"skin match {os.path.basename(fig)} --still {os.path.basename(st)}"
            finds.append(f)
    seen = set()
    res["findings"] = [f for f in finds if not (f["finding"] in seen or seen.add(f["finding"]))]
    res["verdict"] = C.worst(*[c["verdict"] for c in res["checks"].values()]) if res["checks"] else LOOK
    return res


def contact_sheet(res: dict, title: str):
    """Every view in a grid, each framed in its verdict's colour, the reasons under it."""
    from PIL import Image, ImageDraw
    tiles = []
    f1, f2 = C.font(20), C.font(13)
    for name, c in res["checks"].items():
        W, H = 520, 560
        t = Image.new("RGB", (W, H + 150), (18, 18, 22))
        d = ImageDraw.Draw(t)
        col = C.VERDICT_RGB[c["verdict"]]
        if c.get("view") and os.path.isfile(c["view"]):
            with Image.open(c["view"]) as im:
                im = im.convert("RGB")
                im.thumbnail((W - 12, H - 40))
                t.paste(im, (6 + (W - 12 - im.size[0]) // 2, 34))
        d.rectangle([0, 0, W - 1, H + 149], outline=col, width=6)
        d.text((12, 8), f"{c['verdict'].upper()}  {name}", fill=col, font=f1)
        y = H + 4
        for r in c["reasons"][:7]:
            rc = C.VERDICT_RGB["redo"] if r.startswith("redo") else C.VERDICT_RGB["look"] if r.startswith("look") \
                else (200, 200, 200)
            d.text((12, y), r[:80], fill=rc, font=f2)
            y += 20
        tiles.append(t)
    n = max(1, len(tiles))
    cols = min(4, n)
    rows = (n + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 520, rows * 710 + 60), (10, 10, 12))
    d = ImageDraw.Draw(sheet)
    d.text((14, 14), f"{res['verdict'].upper()}  audit: {title}", fill=C.VERDICT_RGB[res["verdict"]], font=C.font(28))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * 520, 60 + (i // cols) * 710))
    return sheet
