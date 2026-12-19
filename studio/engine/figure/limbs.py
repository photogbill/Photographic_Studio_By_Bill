"""Turn a limb about its joint (BUILD_PLAN_MEND.md M7 ``turn``, M8 ``pose_match``), and pose a figure by bone turns
for a check (M15), read and thrown away.

``turn`` changes the **rest pose**, not a frame: every point moves by its own skin weights on the turned chain (the
region's bones and every bone hung below them), as the rig itself would pose it (linear blend), so the elbow bends
the way the figure's own weights bend it. The joints below the pivot move with what they carry (their positions,
inverse bind matrices and animation translation keys, by the same offset, as ``length`` moves them); the bones'
own directions are not turned, so an animation that bends the elbow still bends it about the right point.

    {"tool": "turn", "place": {"region": "lower_arm_l", "parts": ["Costume"]},
                     "numbers": {"forward": deg, "apart": deg, "twist": deg}}

* ``forward``: the limb's end toward the figure's front (negative: back), about the left-right line through the joint.
* ``apart``: the limb's end away from the body's middle (negative: toward it), about the front-back line.
* ``twist``: about the limb's own line (positive turns its front outward).
* ``parts`` (a garment's mesh names): only those parts' points turn, by their own weights, and no joint moves: a
  sleeve that sits off its arm is carried back onto it.

``pose_match`` sets the upper arms' rest angle from the body's down line (in the front view) to a number of degrees,
by ``turn`` on each upper arm, the garment with it.

No Qt here.
"""
from __future__ import annotations

import math

import numpy as np

from . import regions as RG
from . import tools as TL

METHODS = {
    "turn": ("A limb at the wrong angle in the rest pose (a forearm carried forward, arms out at another angle "
             "than the library's), or a sleeve that sits off its arm ('parts': the garment only). The points move "
             "by the rig's own weights and the joints with them, so animations still fit.",
             "Turns as the rig would pose it, so the rig's own weights decide how the elbow folds (a rig with poor "
             "weights folds poorly); the bones' own directions are not turned. Large turns of a garment alone can "
             "push it through the body: check skin through the clothes after."),
    "pose_match": ("Figures that must share one rest pose: the upper arms set to a number of degrees from the "
                   "body's down line, both alike or each, the garment with them.",
                   "Sets the upper arms only (forearms keep their bend to the upper arm); the angle is read in the "
                   "front view, so an arm carried forward reads by its front-view angle."),
}


def _rot(axis: np.ndarray, deg: float) -> np.ndarray:
    a = np.asarray(axis, float)
    a = a / max(np.linalg.norm(a), 1e-12)
    t = math.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * (K @ K)


def _descendants(fig, k: int) -> list:
    out, stack = [], [k]
    while stack:
        j = stack.pop()
        out.append(j)
        stack.extend(fig.joints[j].children)
    return out


def chain_weights(fig, joints: list) -> np.ndarray:
    """Each point's summed skin weight on the joints given."""
    on = np.zeros(len(fig.joints) + 1, bool)
    on[list(joints)] = True
    w = np.zeros(fig.N)
    for c in range(fig.J.shape[1]):
        w += np.where(on[fig.J[:, c]], fig.W[:, c], 0.0)
    return np.clip(w, 0.0, 1.0)


def limb_frame(st, r: str) -> tuple:
    """(pivot, rotation) helpers for a region: its axis, its side (+1 the figure's left, -1 right, 0 middle)."""
    regs = st.regions()
    if r not in regs.axes:
        raise ValueError(f"{r}: this figure's rig has no bone for it, so it cannot be turned")
    ax = regs.axes[r]
    side = 0
    if r.endswith("_l"):
        side = 1
    elif r.endswith("_r"):
        side = -1
    return ax, side, regs


def rotation_for(regs, ax, side: int, forward: float, apart: float, twist: float) -> np.ndarray:
    """The turn as one rotation, in the figure's own words (its front and its left)."""
    f = float(regs.front)
    left = np.array([f, 0.0, 0.0])                        # the figure's own left
    fwd = np.array([0.0, 0.0, f])
    R = np.eye(3)
    if twist:
        R = _rot(ax.dir, -side * twist if side else twist) @ R
    if forward:
        # about the left-right line: a limb hanging down swings its end toward the front for positive degrees
        R = _rot(np.cross(np.array([0.0, -1.0, 0.0]), fwd), forward) @ R
    if apart:
        # about the front-back line: positive moves the end away from the body's middle on the limb's own side
        sgn = side if side else 1
        R = _rot(np.cross(np.array([0.0, -1.0, 0.0]), left * sgn), apart) @ R
    return R


def turn(st, step: dict) -> dict:
    fig = st.fig
    n = step.get("numbers") or {}
    place = step.get("place") or {}
    fw = TL._f(n, "forward", 0.0, -120.0, 120.0)
    ap = TL._f(n, "apart", 0.0, -120.0, 120.0)
    tw = TL._f(n, "twist", 0.0, -120.0, 120.0)
    if not place.get("region"):
        raise ValueError("turn: give a region (upper_arm_l, lower_arm_r, upper_leg_l ...)")
    regs = st.regions()
    names = RG.resolve(place["region"], regs)
    if n.get("symmetry"):
        for r in list(names):
            m = RG.MIRROR.get(r)
            if m and m not in names:
                names.append(m)
    parts = place.get("parts")
    only = None
    if parts:
        from .skin import _parts_named
        ks = sum(_parts_named(fig, parts), [])
        only = np.isin(fig.part_of, ks)
    out = {"regions": names, "forward_deg": fw, "apart_deg": ap, "twist_deg": tw,
           "garment_only": bool(parts), "moved_points": 0, "joints_moved": 0}
    for r in names:
        ax, side, regs = limb_frame(st, r)
        R = rotation_for(regs, ax, side, fw, ap, tw)
        if np.allclose(R, np.eye(3)):
            continue
        p = st.joint_pos()[ax.joints[0]].copy()
        moved_j = _descendants(fig, ax.joints[0])
        w = chain_weights(fig, moved_j)
        if only is not None:
            w = np.where(only, w, 0.0)

        def fld(P, idx, R=R, p=p, w=w):
            return w[idx][:, None] * (((P - p) @ R.T + p) - P)
        moved = TL._apply_field(st, fld, None, 0.0)
        out["moved_points"] += int(moved)
        if only is None:                                   # the joints go with what they carry
            jp = st.joint_pos()
            for k in moved_j:
                new = (jp[k] - p) @ R.T + p
                st.joint_off[k] += new - jp[k]
            out["joints_moved"] += len(moved_j) - 1
        st.invalidate()
    return out


# ====================================================================================================== pose match
def arm_angle(st, r: str) -> float:
    """The upper arm's angle from the body's down line, in the front view (degrees, measured from the rig)."""
    regs = st.regions()
    ax = regs.axes[r]
    d = ax.end - ax.start
    return float(math.degrees(math.atan2(abs(d[0]), -d[1])))


def pose_match(st, step: dict) -> dict:
    n = step.get("numbers") or {}
    place = step.get("place") or {}
    regs = st.regions()
    want = {}
    if "apart_deg" in n:
        a = TL._f(n, "apart_deg", 45.0, 0.0, 120.0)
        want = {"upper_arm_l": a, "upper_arm_r": a}
    for k, r in (("left_deg", "upper_arm_l"), ("right_deg", "upper_arm_r")):
        if k in n:
            want[r] = TL._f(n, k, 45.0, 0.0, 120.0)
    if not want:
        raise ValueError("pose_match: give apart_deg (both arms) or left_deg / right_deg")
    out = {"before_deg": {}, "after_deg": {}, "target_deg": {}}
    for r, a in want.items():
        if r not in regs.axes:
            raise ValueError(f"{r}: this figure's rig has no upper arm bone")
        before = arm_angle(st, r)
        sub = {"tool": "turn", "place": {"region": r, **({"parts": place["parts"]} if place.get("parts") else {})},
               "numbers": {"apart": a - before}}
        turn(st, sub)
        out["before_deg"][r] = round(before, 1)
        out["target_deg"][r] = round(a, 1)
        out["after_deg"][r] = round(arm_angle(st, r), 1)
    out["how"] = "measured"
    return out


# ====================================================================================================== posing for a check
POSES = {
    "arms_down": {"upper_arm_l": {"apart": -45.0}, "upper_arm_r": {"apart": -45.0}},
    "arms_up": {"upper_arm_l": {"apart": 60.0}, "upper_arm_r": {"apart": 60.0}},
    "stride": {"upper_leg_l": {"forward": 25.0}, "upper_leg_r": {"forward": -20.0}, "lower_leg_r": {"forward": -25.0}},
    "knee_bend": {"upper_leg_l": {"forward": 45.0}, "lower_leg_l": {"forward": -70.0},
                  "upper_leg_r": {"forward": 45.0}, "lower_leg_r": {"forward": -70.0}},
    "twist": {"chest": {"twist": 25.0}},
}


def posed(st, turns: dict, state: bool = False):
    """The figure's points with bone turns applied one region after another (``turn``'s own blend), on a copy:
    the state is not changed. ``turns``: {region: {"forward", "apart", "twist"}}. ``state``: the posed copy."""
    tmp = TL.State(st.fig, st.X.copy(), st.joint_off.copy(), {}, dict(st.images), 0)
    order = sorted(turns, key=lambda r: ("upper" not in r, "lower" in r))    # parents first
    for r in order:
        nums = {k: float(v) for k, v in (turns[r] or {}).items() if k in ("forward", "apart", "twist")}
        turn(tmp, {"tool": "turn", "place": {"region": r}, "numbers": nums})
    return tmp if state else tmp.X


def pose_turns(pose) -> dict:
    """A pose by name (POSES) or as {region: {forward, apart, twist}}."""
    if isinstance(pose, dict):
        return pose
    if str(pose) in POSES:
        return POSES[str(pose)]
    raise ValueError(f"pose: one of {', '.join(POSES)} or {{region: {{forward, apart, twist}}}}")


def check_posed(st, pose, parts: list | None = None) -> dict:
    """figure check --pose (M15): the garment's readings on the figure posed by bone turns (``turn``'s own blend),
    the file untouched: open seams, skin through the clothes, and each palm's facing. Measured on the posed points."""
    from . import cloth as CL, seams as SEM
    turns = pose_turns(pose)
    tmp = posed(st, turns, state=True)
    X = tmp.X
    out = {"pose": pose if isinstance(pose, str) else "by numbers", "turns": turns, "lines": []}
    g = SEM.check(st.fig, None, X=X)
    g0 = SEM.check(st.fig, None, X=st.X)
    out["open_seams"] = g.get("open_seams", [])
    out["open_seam_m"] = round(float(sum(r["length_m"] for r in out["open_seams"])), 3)
    out["open_seam_m_at_rest"] = round(float(sum(r["length_m"] for r in g0.get("open_seams", []))), 3)
    try:
        pk = CL.pokes(tmp, {"parts": parts} if parts and len(parts) == 2 else None)
        out["skin_through_cloth"] = {"spots": pk["spots"], "points": int(len(pk["points"]))}
    except ValueError as e:
        out["skin_through_cloth"] = {"note": str(e)}
    out["palms"] = palms(tmp)
    sp = out["skin_through_cloth"].get("spots") or []
    out["lines"].append(f"posed ({out['pose']}): open seams {100 * out['open_seam_m']:.0f} cm (at rest "
                        f"{100 * out['open_seam_m_at_rest']:.0f} cm); {len(sp)} spot(s) of skin through the clothes")
    for side, p in out["palms"].items():
        out["lines"].append(f"posed: the {side} palm faces {p['faces']}")
    return out


def palms(st) -> dict:
    """Each palm's facing (front, back, the body, away from it, up, down), from the hand's own joints: the hand's
    line (wrist to the middle finger's root) and its thumb's side give the palm's normal. Measured from the rig."""
    fig = st.fig
    regs = st.regions()
    jp = st.joint_pos()
    names = [j.name.lower() for j in fig.joints]
    out = {}
    for r, side in (("hand_l", 1), ("hand_r", -1)):
        if r not in regs.axes:
            continue
        h = regs.axes[r].joints[0]
        kids = _descendants(fig, h)
        th = [k for k in kids if "thumb" in names[k]]
        mid = [k for k in kids if "middle" in names[k]]
        if not th or not mid:
            continue
        d = jp[min(mid)] - jp[h]
        d /= max(np.linalg.norm(d), 1e-12)
        tdir = jp[th].mean(0) - jp[h]
        tdir -= (tdir @ d) * d
        tdir /= max(np.linalg.norm(tdir), 1e-12)
        n = side * np.cross(d, tdir)
        f = float(regs.front)
        words = {"the front": np.array([0, 0, f]), "the back": np.array([0, 0, -f]), "up": np.array([0, 1.0, 0]),
                 "down": np.array([0, -1.0, 0]), "the body": np.array([-side * f, 0, 0]),
                 "away from the body": np.array([side * f, 0, 0])}
        best = max(words, key=lambda k: float(words[k] @ n))
        out["left" if side == 1 else "right"] = {"faces": best, "normal": [round(float(x), 3) for x in n],
                                                "how": "measured", "colour": "cyan"}
    return out


HANDLERS = {"turn": turn, "pose_match": pose_match}
