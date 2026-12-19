"""Proportions by target (BUILD_PLAN_FIGURE section 2): say what a measurement should be, and the figure is changed
until it is. The owner asked for body changes by percentage that suit the one making them; for a command line and
for Claude a target is the plainest: "the neck 0.40 of a head", "7.5 heads tall", "shoulders 2 heads wide".

    {"tool": "proportion", "place": {"measure": "neck"},
     "numbers": {"to": 0.40} | {"by": -0.10}, "how": "legs"?}

    measure       what it is                                        changed with
    neck          neck length as a share of the head height         length of the neck
    heads_tall    figure height in head heights                     length of the legs (how: legs), or of the
                                                                    chest and waist (how: torso)
    shoulders     shoulder width in head heights                    length of the shoulders (the arms move in)
    head_ratio    head width as a share of its height               width of the head, left to right
    neck_to_jaw   neck width as a share of the jaw's width          width of the neck

``to`` is the value wanted, ``by`` a change of the measure as a share (-0.10: a tenth less). The change is found by
trying it (secant steps on a copy of the figure, at most six), so it lands within a hundredth of the target or says
how near it came; the step keeps the target, so replaying it onto another figure makes that figure's own change.
Percent changes of any region stay available as length and width steps. No Qt here.
"""
from __future__ import annotations

import copy

import numpy as np

from . import measure as MS
from . import tools as TL

MEASURES = {
    "neck": ("neck_length", "share", "length", ["neck"]),
    "heads_tall": ("heads_tall", "share", "length", ["upper_leg_l", "upper_leg_r", "lower_leg_l", "lower_leg_r"]),
    "shoulders": ("shoulder_width", "share", "length", ["shoulder_l", "shoulder_r"]),
    "head_ratio": ("head_width", "share", "width", ["head"]),
    "neck_to_jaw": (None, None, "width", ["neck"]),
}
TORSO = ["waist", "chest"]
METHODS = {
    "proportion": ("Setting a proportion to a number: the neck to a third of a head, the figure to 7.5 heads, the "
                   "shoulders to two heads; the change that gets there is worked out and measured.",
                   "Each measure is changed in one way (the neck by its length, height by the legs or the torso); "
                   "the chin and the pit of the neck are estimated, so a neck target lands within a few "
                   "millimetres."),
}


def value(st: "TL.State", key: str) -> float | None:
    m = MS.measure(st.fig, st.X, st.regions(), st.joint_pos())
    it = {i["key"]: i for i in m["items"]}
    if key == "neck_to_jaw":
        a, b = it.get("neck_width"), it.get("jaw_width")
        return None if not a or not b or not b["value_m"] else a["value_m"] / b["value_m"]
    item = it.get(MEASURES[key][0])
    return None if item is None else item.get("share")


def _trial(st, tool, regions, amount, which):
    t = copy.copy(st)
    t.X = st.X.copy()
    t.joint_off = st.joint_off.copy()
    t.deltas = {k: v.copy() for k, v in st.deltas.items()}
    t.images = dict(st.images)
    t._regs = None
    for r in regions:
        n = {"amount": amount}
        if tool == "width":
            n["which"] = which
        TL.HANDLERS[tool](t, {"tool": tool, "place": {"region": r}, "numbers": n})
    return t


def proportion(st: "TL.State", step: dict) -> dict:
    place = step.get("place") or {}
    n = step.get("numbers") or {}
    key = str(place.get("measure", "")).lower().replace(" ", "_").replace("-", "_")
    if key not in MEASURES:
        raise ValueError(f"measure: {', '.join(MEASURES)}")
    _, _, tool, regions = MEASURES[key]
    if key == "heads_tall" and str(n.get("how", "legs")).lower() == "torso":
        regions = TORSO
    regs = st.regions()
    regions = [r for r in regions if r in regs.axes]
    if not regions:
        raise ValueError(f"{key}: this figure's rig has no bone to change it with")
    which = "side" if key == "head_ratio" else "all"
    now = value(st, key)
    if now is None:
        raise ValueError(f"{key} cannot be measured on this figure (see figure measure)")
    if "to" in n:
        target = TL._f(n, "to", now, 0.01, 20.0)
    elif "by" in n:
        target = now * (1.0 + TL._f(n, "by", 0.0, -0.5, 0.5))
    else:
        raise ValueError("give to (the value wanted) or by (a change as a share)")
    sign = 1.0
    # secant on the amount
    a0, v0 = 0.0, now
    a1 = float(np.clip(sign * (target / max(now, 1e-6) - 1.0), -0.45, 0.45))
    v1 = value(_trial(st, tool, regions, a1, which), key)
    tries = [(a0, v0), (a1, v1)]
    for _ in range(4):
        if v1 is None or abs(v1 - target) < 0.005 * max(abs(target), 1e-3):
            break
        if v1 == v0:
            break
        a2 = float(np.clip(a1 + (target - v1) * (a1 - a0) / (v1 - v0), -0.5, 0.5))
        a0, v0 = a1, v1
        a1 = a2
        v1 = value(_trial(st, tool, regions, a1, which), key)
        tries.append((a1, v1))
    best = min(tries, key=lambda t: abs((t[1] if t[1] is not None else 1e9) - target))
    amount = best[0]
    for r in regions:                                        # the change itself, on the figure
        nn = {"amount": amount}
        if tool == "width":
            nn["which"] = which
        TL.HANDLERS[tool](st, {"tool": tool, "place": {"region": r}, "numbers": nn})
    st.invalidate()
    after = value(st, key)
    out = {"measure": key, "before": round(now, 3), "target": round(target, 3),
           "after": None if after is None else round(after, 3), "changed_by": tool,
           "regions": regions, "amount": round(amount, 4), "tries": len(tries) - 1}
    if after is not None and abs(after - target) > 0.01 * max(abs(target), 1e-3):
        out["note"] = (f"landed at {after:.3f} for {target:.3f}: the chin and the pit of the neck are read in 5 mm "
                       f"steps, so a neck lands within about one of them" if key == "neck" else
                       f"landed at {after:.3f} for {target:.3f}: as near as a change of {', '.join(regions)} gets "
                       f"(a step changes a region by at most half)")
    return out


HANDLERS = {"proportion": proportion}
