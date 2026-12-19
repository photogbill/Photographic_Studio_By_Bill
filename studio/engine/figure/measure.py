"""Measurements of a figure, and the figure-drawing guide they are read against (BUILD_PLAN_FIGURE 0.4 item 10).

The chin and the pit of the neck are found on the figure's **front centre-line profile** (the front-most point of the
skin at each height, in a thin strip round the body's middle): the chin is where the profile, going down from the
mouth, falls back from the chin's front to the neck's; the pit is where, going on down, it comes forward again
towards the chest. Both are estimated (amber); widths and heights read straight off the points are measured (cyan).

The guide (the owner's rules for figures, from figure drawing): the neck, chin to the pit of the neck, about 1/3 of a
head, up to about 1/2; the neck a little narrower than the jaw; the head about 2/3 as wide as it is tall; adults 7 to
7.5 heads tall.

No Qt here.
"""
from __future__ import annotations

import numpy as np

from . import regions as RG

GUIDE = {"neck_share": (1 / 3, 1 / 2), "head_ratio": (0.6, 0.75), "heads_tall": (7.0, 7.5)}
SKIN_HINTS = ("body", "head", "skin", "torso", "neck", "face")


def _skin_points(fig, X):
    """Points of the parts that carry skin (not eyes, teeth, tongue, lashes or clothes), by mesh name; all of them
    when no name says so."""
    names = [p.mesh_name.lower() for p in fig.parts]
    keep = [i for i, n in enumerate(names) if any(h in n for h in SKIN_HINTS)]
    if not keep:
        return np.ones(len(X), bool)
    return np.isin(fig.part_of, keep)


def profile(X: np.ndarray, sel: np.ndarray, cx: float, front: int, y0: float, y1: float, strip: float,
            step: float = 0.005):
    """(heights, front-most z * front, the body's middle z * front) per bin from y1 down to y0. A bin whose front
    and back are nearly the same (a hole in the front skin, where only the back is seen) is taken as empty and
    filled from its neighbours, so the back of the neck is never read as its front."""
    S = X[sel & (np.abs(X[:, 0] - cx) < strip)]
    ys = np.arange(y1, y0, -step)
    zf = np.full(len(ys), np.nan)
    zb = np.full(len(ys), np.nan)
    for i, y in enumerate(ys):
        b = (S[:, 1] >= y - step / 2) & (S[:, 1] < y + step / 2)
        if b.sum():
            z = front * S[b, 2]
            zf[i], zb[i] = float(z.max()), float(z.min())
    th = zf - zb
    if np.isnan(th).all():
        return ys, zf, zf
    thin = th < 0.4 * float(np.nanmedian(th))
    zf[thin] = np.nan
    zb[thin] = np.nan
    good = ~np.isnan(zf)
    if not good.any():
        return ys, zf, zf
    from scipy.ndimage import median_filter
    k = np.arange(len(zf))
    zf = median_filter(np.interp(k, np.nonzero(good)[0], zf[good]), 3, mode="nearest")
    zb = median_filter(np.interp(k, np.nonzero(good)[0], zb[good]), 3, mode="nearest")
    return ys, zf, 0.5 * (zf + zb)


def measure(fig, X: np.ndarray | None = None, regs=None, joint_pos=None) -> dict:
    X = fig.X if X is None else X
    regs = regs or RG.find(fig, X, joint_pos)
    jp = np.array([j.pos for j in fig.joints]) if joint_pos is None else np.asarray(joint_pos)
    skin = _skin_points(fig, X)
    out: dict = {"units": "metres", "items": [], "verdicts": [], "points": {}}

    def item(key, label, value, how, share=None, note=""):
        d = {"key": key, "label": label, "value_m": None if value is None else round(float(value), 4),
             "how": how, "colour": RG.HOW["rig" if how == "measured" else how]}
        if share is not None:
            d["share"] = round(float(share), 3)
        if note:
            d["note"] = note
        out["items"].append(d)
        return d

    Xs = X[skin]
    y_min, y_max = float(X[:, 1].min()), float(X[:, 1].max())
    height = y_max - y_min
    item("height", "Figure height", height, "measured")
    hw = regs.weight("head")
    head_sel = (hw > 0.5) & skin
    if not head_sel.any() or "head" not in regs.axes:
        out["verdicts"].append("No head was found from the rig, so the head and neck cannot be measured.")
        return out
    crown = float(X[head_sel, 1].max())
    hj = regs.axes["head"].start
    cx, f = regs.centre_x, regs.front
    Hc = max(crown - float(hj[1]), 1e-6)                 # head joint to crown: the scale for the search
    head_w_pts = X[head_sel]
    wid = float(np.ptp(head_w_pts[:, 0]))
    strip = max(0.06 * wid, 0.004)
    ys, zf, zmid = profile(X, skin, cx, f, float(hj[1]) - 2.2 * Hc, float(hj[1]) + 0.2 * Hc, strip)
    chin_y = pit_y = None
    if not np.isnan(zf).all():
        upper = (ys <= hj[1]) & (ys >= hj[1] - 0.45 * Hc)
        z_top = float(zf[upper].max()) if upper.any() else float(np.nanmax(zf))
        neck_band = (ys < hj[1] - 0.25 * Hc) & (ys > hj[1] - 1.2 * Hc)
        z_low = float(zf[neck_band].min()) if neck_band.any() else float(np.nanmin(zf))
        thr = z_low + 0.75 * (z_top - z_low)
        i0 = int(np.argmax(ys <= hj[1] - 0.05 * Hc))
        for i in range(i0, len(ys)):
            if zf[i] < thr:
                chin_y = float(ys[i] + 0.0025)
                break
        if chin_y is not None:
            # the pit: below the neck's deepest front point, where the profile first comes forward again (by a
            # twentieth of a head) on its way to the chest
            hh = max(crown - chin_y, 1e-6)
            span = (ys < chin_y - 0.02 * hh) & (ys > chin_y - 1.0 * hh)
            idx = np.nonzero(span)[0]
            if len(idx):
                k = int(idx[np.argmin(zf[idx])])
                z_min = float(zf[k])
                for i in range(k, len(ys)):
                    if zf[i] > z_min + 0.05 * hh:
                        pit_y = float(ys[i] + 0.0025)
                        break
    head_h = crown - chin_y if chin_y is not None else None
    if head_h is not None:
        item("head_height", "Head height (chin to crown)", head_h, "estimated")
        item("heads_tall", "Height in heads", None, "estimated", height / head_h)
        out["points"]["chin"] = [round(cx, 4), round(chin_y, 4)]
    out["points"]["crown"] = round(crown, 4)
    if head_h:                                          # above the ears: the skull's own width, as drawn
        yb = crown - 0.28 * head_h
        b = head_sel & (np.abs(X[:, 1] - yb) < 0.03 * head_h)
        if b.sum() > 4:
            wid = float(np.ptp(X[b, 0]))
    item("head_width", "Head width (above the ears)", wid, "measured", wid / head_h if head_h else None,
         "share: of the head height")
    neck = None
    if pit_y is not None and chin_y is not None and head_h:
        neck = chin_y - pit_y
        item("neck_length", "Neck length (chin to the pit of the neck)", neck, "estimated", neck / head_h,
             "share: of the head height")
        out["points"]["pit"] = [round(cx, 4), round(pit_y, 4)]
    # widths: the neck at its middle, the jaw a little above the chin
    def band_width(y_lo, y_hi, sel, reach):
        b = sel & (X[:, 1] >= y_lo) & (X[:, 1] <= y_hi) & (np.abs(X[:, 0] - cx) < reach)
        return float(np.ptp(X[b, 0])) if b.sum() > 4 else None
    neck_w = jaw_w = None
    if neck is not None:                                # the narrowest slice of the neck's front half
        ws = []
        for y in np.linspace(pit_y + 0.15 * neck, chin_y - 0.15 * neck, 7):
            b = (skin & (np.abs(X[:, 1] - y) < 0.04 * neck) & (np.abs(X[:, 0] - cx) < 0.75 * wid)
                 & (f * X[:, 2] > float(np.interp(-y, -ys, zmid))))
            if b.sum() > 4:
                ws.append(float(np.ptp(X[b, 0])))
        neck_w = min(ws) if ws else None
        if neck_w:
            item("neck_width", "Neck width (narrowest, from the front)", neck_w, "measured")
    if head_h:
        jaw_w = band_width(chin_y + 0.10 * head_h, chin_y + 0.16 * head_h, head_sel, wid)
        if jaw_w:
            item("jaw_width", "Jaw width", jaw_w, "measured")
    # shoulders: across the outside of the shoulders at the arm joints
    arms = [regs.axes.get("upper_arm_l"), regs.axes.get("upper_arm_r")]
    if all(a is not None for a in arms):
        span = abs(float(arms[0].start[0] - arms[1].start[0]))
        rad = []
        for nm, a in zip(("upper_arm_l", "upper_arm_r"), arms):
            w = regs.weight(nm)
            t, _, r = RG.along(a, X)
            s = (w > 0.5) & (t > 0.0) & (t < 0.3) & skin
            if s.sum() > 4:
                rad.append(float(np.median(r[s])))
        if rad:
            sw = span + 2 * float(np.mean(rad))
            item("shoulder_width", "Shoulder width (outside the shoulders)", sw, "measured",
                 sw / head_h if head_h else None, "share: in heads")
    # verdicts against the guide
    if neck is not None and head_h:
        s = neck / head_h
        lo, hi = GUIDE["neck_share"]
        if s > hi + 0.05:
            want = (lo + hi) / 2 * head_h
            out["verdicts"].append(f"The neck is long: {s:.2f} of a head (the guide: 1/3 to 1/2). Shortening it by "
                                   f"about {100 * (1 - want / neck):.0f}% brings it to {(lo + hi) / 2:.2f}.")
        elif s < lo - 0.08:
            out["verdicts"].append(f"The neck is short: {s:.2f} of a head (the guide: 1/3 to 1/2).")
        else:
            out["verdicts"].append(f"The neck is within the guide: {s:.2f} of a head (1/3 to 1/2).")
    if neck_w and jaw_w:
        out["verdicts"].append("The neck is a little narrower than the jaw, as the guide has it." if neck_w < jaw_w
                               else f"The neck ({neck_w:.3f} m) is not narrower than the jaw ({jaw_w:.3f} m): the "
                                    f"guide has it a little narrower.")
    if head_h:
        r = wid / head_h
        lo, hi = GUIDE["head_ratio"]
        out["verdicts"].append(f"The head is {r:.2f} as wide as it is tall (the guide: about 2/3)" +
                               ("." if lo <= r <= hi else "; it reads " + ("narrow." if r < lo else "wide.")))
        ht = height / head_h
        lo, hi = GUIDE["heads_tall"]
        out["verdicts"].append(f"The figure is {ht:.1f} heads tall (the guide for adults: 7 to 7.5)" +
                               ("." if lo - 0.2 <= ht <= hi + 0.3 else "."))
    del Xs
    return out


def plain(m: dict) -> list:
    """The measurements as lines for people."""
    lines = []
    for it in m["items"]:
        v = it.get("value_m")
        s = f"{it['label']}: " + (f"{v:.3f} m" if v is not None else "")
        if it.get("share") is not None:
            s += (" " if v is not None else "") + (f"({it['share']:.2f})" if v is not None else f"{it['share']:.2f}")
        s += f"  [{it['how']}]"
        lines.append(s)
    return lines + m["verdicts"]
