"""Named places on a figure, found from its own rig (BUILD_PLAN_FIGURE 0.4 item 8).

Every joint is given a body place by its name (Mixamo, Rigify, Unreal, Daz-like and plain names are all read; left
and right from the name, else from which side of the body the joint is on; a joint whose name says nothing takes its
parent's place). Each point then belongs to each region by the summed skin weight of that region's joints, so the
edge between two regions is exactly as soft as the rig's own weights (cyan: measured from the rig).

The jaw is the lower front of the head (amber: estimated) unless the rig has a jaw bone. The chest and the waist split
the spine between the hips and the neck. Marks left by the figure's maker (``marks\\NAME.lift.json``: the triangles a
named mark landed on, for this very file) become regions of their own (violet: from the maker).

Each region also has an **axis** for the tools that work along a bone: where it starts (a joint), where it ends (the
next joint down the chain, or for a head, hand or foot the farthest point of the region), and which joints hang below
it in the skeleton (they move with it when it is made longer).

No Qt here.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

import numpy as np

REGIONS = ("head", "jaw", "neck", "shoulder_l", "shoulder_r", "chest", "waist", "hips",
           "upper_arm_l", "upper_arm_r", "lower_arm_l", "lower_arm_r", "hand_l", "hand_r",
           "upper_leg_l", "upper_leg_r", "lower_leg_l", "lower_leg_r", "foot_l", "foot_r")
ALIASES = {"shoulders": ("shoulder_l", "shoulder_r"), "arms": ("upper_arm_l", "upper_arm_r", "lower_arm_l",
           "lower_arm_r"), "upper_arms": ("upper_arm_l", "upper_arm_r"), "forearms": ("lower_arm_l", "lower_arm_r"),
           "hands": ("hand_l", "hand_r"), "thighs": ("upper_leg_l", "upper_leg_r"),
           "shins": ("lower_leg_l", "lower_leg_r"), "calves": ("lower_leg_l", "lower_leg_r"),
           "feet": ("foot_l", "foot_r"), "legs": ("upper_leg_l", "upper_leg_r", "lower_leg_l", "lower_leg_r")}
NAMES_PLAIN = {"head": "head", "jaw": "jaw", "neck": "neck", "shoulder_l": "left shoulder",
               "shoulder_r": "right shoulder", "chest": "chest", "waist": "waist", "hips": "hips",
               "upper_arm_l": "left upper arm", "upper_arm_r": "right upper arm", "lower_arm_l": "left forearm",
               "lower_arm_r": "right forearm", "hand_l": "left hand", "hand_r": "right hand",
               "upper_leg_l": "left thigh", "upper_leg_r": "right thigh", "lower_leg_l": "left lower leg",
               "lower_leg_r": "right lower leg", "foot_l": "left foot", "foot_r": "right foot"}
MIRROR = {r: (r[:-1] + ("r" if r.endswith("_l") else "l")) for r in REGIONS if r.endswith(("_l", "_r"))}
HOW = {"rig": "cyan", "estimated": "amber", "maker": "violet"}

# keyword -> kind, tried in this order (longer and more particular words first)
_KINDS = [
    (("thumb", "index", "middle", "ring", "pinky", "little", "finger", "metacarpal", "palm", "wrist", "hand",
      "carpal"), "hand"),
    (("forearm", "lowerarm", "lower_arm", "lowarm", "arm_lower", "elbow", "ulna", "radius"), "lower_arm"),
    (("toe", "foot", "ankle", "ball", "heel"), "foot"),
    (("upleg", "upperleg", "upper_leg", "thigh", "femur", "legupper", "leg_upper"), "upper_leg"),
    (("calf", "shin", "knee", "lowerleg", "lower_leg", "leg_lower", "tibia", "leg"), "lower_leg"),
    (("clavicle", "collar", "shoulder", "scapula"), "shoulder"),
    (("upperarm", "upper_arm", "arm_upper", "humerus", "bicep", "arm"), "upper_arm"),
    (("jaw", "chin", "mandible"), "jaw"),
    (("head", "eye", "teeth", "tooth", "tongue", "brow", "lid", "lip", "nose", "ear", "skull", "cheek", "mouth",
      "face", "forehead"), "head"),
    (("neck", "cervical"), "neck"),
    (("pelvis", "hips", "hip", "root", "cog", "butt", "glute"), "hips"),
    (("spine", "chest", "torso", "abdomen", "abs", "belly", "stomach", "waist", "breast", "rib", "back", "lumbar",
      "thoracic", "body"), "spine"),
]
_SIDED = {"hand", "lower_arm", "upper_arm", "shoulder", "foot", "upper_leg", "lower_leg"}


def _clean(name: str) -> str:
    s = name.lower()
    s = re.sub(r"^(mixamorig\d*[:_]|def[-_]|org[-_]|mch[-_]|bip\d*[ _]|cc_base_|rig[:_]|armature[:_|])", "", s)
    return s


def side_of(name: str) -> str | None:
    s = _clean(name)
    if "left" in s:
        return "l"
    if "right" in s:
        return "r"
    toks = [t for t in re.split(r"[_.\s\-:|]+", s) if t]
    if "l" in toks or any(re.fullmatch(r"l\d+", t) for t in toks):
        return "l"
    if "r" in toks or any(re.fullmatch(r"r\d+", t) for t in toks):
        return "r"
    m = re.match(r"^([lr])(upperarm|forearm|hand|thigh|calf|foot|clavicle|leg|arm|shoulder|toe|uparm|loarm)", s)
    return m.group(1) if m else None


def kind_of(name: str) -> str | None:
    s = _clean(name)
    s = re.sub(r"(left|right)", " ", s)
    for words, kind in _KINDS:
        for w in words:
            if w in s:
                if w == "leg" and ("upleg" in s or "upperleg" in s):
                    continue
                if w == "arm" and ("forearm" in s or "lowerarm" in s):
                    continue
                return kind
    return None


@dataclass
class Axis:
    start: np.ndarray              # world point the region begins at (a joint)
    end: np.ndarray                # where it ends
    joints: list                   # Figure.joints indices of the region's own bones on the chain
    end_joint: int                 # the joint at the end (-1 for a head, hand or foot: no joint ends it)
    below: list                    # every joint hanging below the end joint (it included)
    parent_region: str | None = None   # the region the chain hangs from (neck: chest)
    child_region: str | None = None    # the region at its end (neck: head)
    radius: float = 0.0                # how far round its bone the region reaches (m)

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.end - self.start))

    @property
    def dir(self) -> np.ndarray:
        d = self.end - self.start
        return d / max(np.linalg.norm(d), 1e-12)


@dataclass
class Regions:
    names: list                    # region names, REGIONS first then the maker's marks
    M: np.ndarray                  # (N, len(names)) membership 0..1 per point
    how: dict                      # name -> rig | estimated | maker
    joint_region: list             # per Figure.joints: region name (or None)
    axes: dict = field(default_factory=dict)
    centre_x: float = 0.0          # the body's left-right middle (symmetry plane x = centre_x)
    front: int = 1                 # +1: the figure faces +z; -1: faces -z
    notes: list = field(default_factory=list)

    def index(self, name: str) -> int:
        return self.names.index(name)

    def weight(self, name: str) -> np.ndarray:
        return self.M[:, self.index(name)]


def resolve(name: str, regions: "Regions | None" = None) -> list:
    """A region name as people write it -> the region names it stands for. Unknown names raise ValueError with the
    nearest real ones."""
    s = str(name).strip().lower().replace(" ", "_").replace("-", "_")
    s = {"left_shoulder": "shoulder_l", "right_shoulder": "shoulder_r", "left_hand": "hand_l",
         "right_hand": "hand_r", "left_foot": "foot_l", "right_foot": "foot_r", "torso": "chest",
         "belly": "waist", "pelvis": "hips", "skull": "head", "chin": "jaw", "jawline": "jaw"}.get(s, s)
    m = re.match(r"^(left|right)_(.+)$", s)
    if m:
        s = m.group(2) + ("_l" if m.group(1) == "left" else "_r")
        s = s.replace("forearm", "lower_arm").replace("thigh", "upper_leg")
    if s in ALIASES:
        return list(ALIASES[s])
    known = list(regions.names) if regions is not None else list(REGIONS)
    if s in known:
        return [s]
    import difflib
    near = difflib.get_close_matches(s, known + list(ALIASES), 3, 0.5)
    raise ValueError(f"no region {name!r}" + (f"; did you mean {', '.join(near)}?" if near else "") +
                     f" (regions: {', '.join(known)})")


def _smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def find(fig, X: np.ndarray | None = None, joint_pos: np.ndarray | None = None) -> Regions:
    """Regions of a figure (Figure from glb.py). ``X``: current positions (default the figure's own);
    ``joint_pos``: current joint positions (after length edits; default the bind positions)."""
    X = fig.X if X is None else X
    nJ = len(fig.joints)
    jp = np.array([j.pos for j in fig.joints]) if joint_pos is None else np.asarray(joint_pos)
    notes = []
    centre_x = float(0.5 * (X[:, 0].min() + X[:, 0].max()))
    # each joint's kind and side
    kinds: list = [None] * nJ
    sides: list = [None] * nJ
    for k, j in enumerate(fig.joints):
        kinds[k] = kind_of(j.name)
        sides[k] = side_of(j.name)

    def walk_up(k):
        p = fig.joints[k].parent
        while p >= 0:
            if kinds[p] is not None:
                return p
            p = fig.joints[p].parent
        return -1
    for k in range(nJ):                                   # no word in the name: the parent's place
        if kinds[k] is None:
            p = walk_up(k)
            if p >= 0:
                kinds[k], sides[k] = kinds[p], sides[p] if sides[k] is None else sides[k]
    for k in range(nJ):                                   # sided kinds without a side word: from the position
        if kinds[k] in _SIDED and sides[k] is None:
            p = fig.joints[k].parent
            while p >= 0 and sides[p] is None:
                p = fig.joints[p].parent
            sides[k] = sides[p] if p >= 0 else ("l" if jp[k, 0] > centre_x else "r")
    # a "lower_leg" joint directly under the hips with no upper leg above it is the thigh (plain "leg" naming)
    for k in range(nJ):
        if kinds[k] == "lower_leg":
            p = fig.joints[k].parent
            if p >= 0 and kinds[p] in ("hips", "spine"):
                kinds[k] = "upper_leg"
    # spine: chest above the middle between hips and neck, waist below
    hips = [k for k in range(nJ) if kinds[k] == "hips"]
    necks = [k for k in range(nJ) if kinds[k] == "neck"]
    y_h = float(jp[hips, 1].min()) if hips else float(X[:, 1].min() + 0.5 * np.ptp(X[:, 1]))
    y_n = float(jp[necks, 1].min()) if necks else float(X[:, 1].min() + 0.82 * np.ptp(X[:, 1]))
    jreg: list = [None] * nJ
    for k in range(nJ):
        kd = kinds[k]
        if kd is None:
            continue
        if kd == "spine":
            kids = [c for c in fig.joints[k].children if kinds[c] in ("spine", "neck")]
            top = float(jp[kids, 1].mean()) if kids else float(jp[k, 1])
            mid = 0.5 * (float(jp[k, 1]) + top)
            jreg[k] = "chest" if (mid - y_h) / max(y_n - y_h, 1e-9) > 0.5 else "waist"
        elif kd in _SIDED:
            jreg[k] = f"{kd}_{sides[k] or 'l'}"
        else:
            jreg[k] = kd
    names = list(REGIONS)
    how = {r: "rig" for r in REGIONS}
    M = np.zeros((fig.N, len(names)), np.float32)
    col = {r: i for i, r in enumerate(names)}
    jcol = np.array([col.get(r, -1) if r != "jaw" else col["jaw"] for r in jreg] + [-1], np.int64)
    if nJ:
        for s in range(fig.J.shape[1]):
            c = jcol[np.where(fig.W[:, s] > 0, fig.J[:, s], nJ)]
            ok = c >= 0
            np.add.at(M, (np.nonzero(ok)[0], c[ok]), fig.W[ok, s])
    has_jaw_bone = any(r == "jaw" for r in jreg)
    if has_jaw_bone:                                      # the jaw is part of the head too
        M[:, col["head"]] += M[:, col["jaw"]]
    np.clip(M, 0, 1, out=M)
    if not fig.rigged:
        notes.append("This figure has no skin weights, so no region can be found from a rig: only the brush and the "
                     "maker's marks work.")
    front = _front(fig, X, jp, jreg, M, col)
    hw = M[:, col["head"]]
    heads = [k for k in range(nJ) if jreg[k] == "head" and (fig.joints[k].parent < 0 or
                                                           jreg[fig.joints[k].parent] != "head")]
    # jaw estimated when there is no jaw bone: the lower third of the head, in front of the head joint
    if not has_jaw_bone and hw.sum() > 0 and heads:
        hd = hw > 0.5
        y0, y1 = float(X[hd, 1].min()), float(X[hd, 1].max())
        chin = _chin(X, hw, jp[heads[0]], front, centre_x)
        yc = chin[1] if chin is not None else y0
        Hh = max(y1 - yc, 1e-6)
        zj = float(jp[heads[0], 2])
        below = _smoothstep((yc + 0.36 * Hh - X[:, 1]) / (0.06 * Hh))
        ahead = _smoothstep((front * (X[:, 2] - zj) + 0.12 * Hh) / (0.1 * Hh))
        M[:, col["jaw"]] = (hw * below * ahead).astype(np.float32)
        how["jaw"] = "estimated"
    if hips:
        centre_x = float(jp[hips[0], 0])
    regs = Regions(names, M, how, jreg, {}, centre_x, front, notes)
    _axes(fig, regs, jp, X)
    _marks(fig, regs)
    return regs


def _front(fig, X, jp, jreg, M, col) -> int:
    """Which way the figure faces (+1: +z, -1: -z), voted: the toes ahead of the ankles, the eyes ahead of the head
    joint, the feet's points ahead of the ankles. Hair, a ponytail or a cape cannot outvote the feet."""
    votes = 0.0
    names = [j.name.lower() for j in fig.joints]
    for k, j in enumerate(fig.joints):
        if jreg[k] and jreg[k].startswith("foot") and ("toe" in names[k] or "ball" in names[k]) and j.parent >= 0:
            votes += np.sign(jp[k, 2] - jp[j.parent, 2]) * 2
        if "eye" in names[k] and j.parent >= 0 and jreg[j.parent] == "head":
            votes += np.sign(jp[k, 2] - jp[j.parent, 2])
    for side in ("foot_l", "foot_r"):
        w = M[:, col[side]]
        ank = [k for k, r in enumerate(jreg) if r == side and (fig.joints[k].parent < 0 or
                                                                 jreg[fig.joints[k].parent] != side)]
        if w.sum() > 0 and ank:
            votes += np.sign(float((X[:, 2] * w).sum() / w.sum()) - jp[ank[0], 2])
    if votes == 0:
        hw = M[:, col["head"]]
        heads = [k for k, r in enumerate(jreg) if r == "head"]
        if hw.sum() > 0 and heads:
            votes = np.sign(float((X[:, 2] * hw).sum() / hw.sum()) - jp[heads[0], 2])
    return -1 if votes < 0 else 1


def _chin(X, hw, head_joint, front, centre_x):
    """The chin: the lowest head point near the front centre line (None when the head is not found)."""
    hd = hw > 0.5
    if not hd.any():
        return None
    P = X[hd]
    w = float(np.ptp(P[:, 0])) or 1.0
    near = np.abs(P[:, 0] - centre_x) < 0.12 * w
    ahead = front * (P[:, 2] - head_joint[2]) > 0
    S = P[near & ahead]
    if not len(S):
        return None
    return S[np.argmin(S[:, 1])]


def _descendants(fig, k) -> list:
    out, todo = [], [k]
    while todo:
        c = todo.pop()
        out.append(c)
        todo.extend(fig.joints[c].children)
    return out


def _axes(fig, regs: Regions, jp: np.ndarray, X: np.ndarray):
    """Each region's axis along its bone chain."""
    jreg = regs.joint_region
    for r in REGIONS:
        own = [k for k, x in enumerate(jreg) if x == r]
        if r == "jaw" and not own:
            continue
        if not own:
            continue
        # the region's root: the own joint whose parent is not in the region
        roots = [k for k in own if fig.joints[k].parent < 0 or jreg[fig.joints[k].parent] != r]
        root = min(roots or own, key=lambda k: len(_descendants(fig, k)) * -1)
        # walk down the chain inside the region; the first child outside it ends the region
        chain, k, end_joint = [root], root, -1
        while True:
            kids = fig.joints[k].children
            inside = [c for c in kids if jreg[c] == r]
            outside = [c for c in kids if jreg[c] != r and jreg[c] is not None]
            if r in ("neck", "chest", "waist", "shoulder_l", "shoulder_r", "upper_arm_l", "upper_arm_r",
                     "lower_arm_l", "lower_arm_r", "upper_leg_l", "upper_leg_r", "lower_leg_l", "lower_leg_r") \
                    and outside:
                nxt = _main_child(r, outside, jreg, jp, k)
                if nxt is not None:
                    end_joint = nxt
                    break
            if not inside:
                break
            k = max(inside, key=lambda c: len(_descendants(fig, c)))
            chain.append(k)
        start = jp[root].copy()
        if end_joint >= 0:
            end = jp[end_joint].copy()
            below = _descendants(fig, end_joint)
        else:                                             # head, hand, foot, hips: the farthest point of the region
            w = regs.M[:, regs.index(r)]
            sel = w > 0.5
            if not sel.any():
                continue
            P = X[sel]
            c = P.mean(0)
            d = c - start
            if r == "head":
                d = np.array([0.0, 1.0, 0.0])
            elif r == "hips":
                d = np.array([0.0, -1.0, 0.0])
            d = d / max(np.linalg.norm(d), 1e-12)
            end = start + d * float(((P - start) @ d).max())
            below = []
        pj = fig.joints[root].parent
        ax = Axis(start, end, chain, end_joint, below, jreg[pj] if pj >= 0 else None,
                  jreg[end_joint] if end_joint >= 0 else None)
        ax.radius = _radius(regs, ax, r, X)
        regs.axes[r] = ax
    if "jaw" not in regs.axes and "head" in regs.axes:      # the jaw's axis: the head's, for narrow / widen
        regs.axes["jaw"] = regs.axes["head"]


def gate(regs: "Regions", r: str, ax: "Axis") -> np.ndarray:
    """How much each point belongs to a region's chain: its own weight plus the regions it joins (0..1), so the
    tools along a bone reach the skin either mesh puts on either side of a joint, and nothing on another limb."""
    g = regs.weight(r).astype(np.float64).copy()
    for o in (ax.parent_region, ax.child_region):
        if o and o in regs.names:
            g += regs.weight(o)
    return np.clip(g, 0.0, 1.0)


def along(ax: "Axis", X: np.ndarray) -> tuple:
    """(t, radial offset vectors, radial distance) of points against a region's axis: t = 0 at the start joint,
    1 at the end."""
    d = ax.end - ax.start
    L2 = float(d @ d) or 1e-12
    rel = X - ax.start
    t = rel @ d / L2
    perp = rel - np.outer(t, d)
    return t, perp, np.linalg.norm(perp, axis=1)


def _radius(regs: "Regions", ax: "Axis", r: str, X: np.ndarray) -> float:
    g = gate(regs, r, ax)
    t, _, rad = along(ax, X)
    sel = (g > 0.3) & (t > 0.25) & (t < 0.75) & (rad < max(ax.length, 1e-6) * 3)
    if sel.sum() < 8:
        sel = (g > 0.3) & (t > -0.1) & (t < 1.1)
    return float(np.percentile(rad[sel], 90)) if sel.sum() >= 8 else 0.5 * ax.length


def _main_child(r, outside, jreg, jp, k):
    """Which joint outside a region ends it: the one its chain leads to (neck -> head, chest -> neck, waist ->
    chest, shoulder -> upper arm ...)."""
    want = {"neck": ("head",), "chest": ("neck",), "waist": ("chest", "neck"), "shoulder_l": ("upper_arm_l",),
            "shoulder_r": ("upper_arm_r",), "upper_arm_l": ("lower_arm_l",), "upper_arm_r": ("lower_arm_r",),
            "lower_arm_l": ("hand_l",), "lower_arm_r": ("hand_r",), "upper_leg_l": ("lower_leg_l",),
            "upper_leg_r": ("lower_leg_r",), "lower_leg_l": ("foot_l",), "lower_leg_r": ("foot_r",)}.get(r, ())
    for w in want:
        c = [o for o in outside if jreg[o] == w]
        if c:
            return c[0]
    return None


def _marks(fig, regs: Regions):
    """The maker's marks for this very file: ``marks\\NAME.lift.json`` beside it or one folder up."""
    folder = os.path.dirname(fig.path)
    found = []
    for d in (folder, os.path.dirname(folder), os.path.dirname(os.path.dirname(folder))):
        md = os.path.join(d, "marks")
        if os.path.isdir(md):
            for f in sorted(os.listdir(md)):
                if f.lower().endswith(".lift.json"):
                    found.append(os.path.join(md, f))
    side = fig.path + ".marks.json"                       # or a file of marks beside the figure itself
    extra = []
    if os.path.isfile(side):
        try:
            with open(side, encoding="utf-8") as fh:
                d = json.load(fh)
            extra = d.get("marks", d) if isinstance(d, dict) else d
        except (OSError, ValueError) as e:
            regs.notes.append(f"The marks file beside the figure could not be read ({e}).")
    items = []
    for f in found:
        try:
            with open(f, encoding="utf-8") as fh:
                items.append(json.load(fh))
        except (OSError, ValueError):
            continue
    items += [x for x in (extra or []) if isinstance(x, dict)]
    nT = len(fig.T)
    used = 0
    for d in items:
        name = str(d.get("mark") or d.get("name") or "").strip()
        faces = d.get("faces")
        if not name or not isinstance(faces, list):
            continue
        sha = d.get("model_sha256")
        if sha and sha != fig.sha256:
            regs.notes.append(f"Mark {name!r} was made on another version of this figure and is not used.")
            continue
        f = np.asarray([x for x in faces if isinstance(x, int) and 0 <= x < nT], np.int64)
        if not len(f):
            continue
        w = np.zeros(fig.N, np.float32)
        w[fig.T[f].ravel()] = 1.0
        w = np.maximum(w, 0)
        # every copy of a marked point (seams, a part's own copies) belongs too
        wu = np.zeros(fig.U, np.float32)
        np.maximum.at(wu, fig.weld, w)
        w = wu[fig.weld]
        key = "mark:" + re.sub(r"[^a-z0-9_]+", "_", name.lower()).strip("_")
        if key in regs.names:
            continue
        regs.names.append(key)
        regs.M = np.concatenate([regs.M, w[:, None]], 1)
        regs.how[key] = "maker"
        used += 1
    if used:
        regs.notes.append(f"{used} mark(s) from the figure's maker read as regions (mark:NAME).")


def summary(fig, regs: Regions) -> list:
    """Per region: how found, how many points mostly in it, its axis length (m)."""
    out = []
    for i, r in enumerate(regs.names):
        w = regs.M[:, i]
        n = int((w > 0.5).sum())
        if n == 0 and r not in regs.axes:
            continue
        d = {"region": r, "name": NAMES_PLAIN.get(r, r.replace("mark:", "mark ")), "how": regs.how.get(r, "rig"),
             "colour": HOW[regs.how.get(r, "rig")], "points": n}
        ax = regs.axes.get(r)
        if ax is not None:
            d["length_m"] = round(ax.length, 4)
            d["start"] = [round(float(x), 4) for x in ax.start]
            d["end"] = [round(float(x), 4) for x in ax.end]
            d["joints"] = [fig.joints[k].name for k in ax.joints]
        out.append(d)
    return out
