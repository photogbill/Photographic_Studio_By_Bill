"""Check names the mend (BUILD_PLAN_MEND.md M12), and the registry of the mend tools.

``check(st)`` is ``figure check``'s reading of a figure (eyes, skin through the clothes, proportions, the garment's
seams and pieces, the skin pictures' hard edges, each sleeve's carry against its arm), and ``findings(data)`` turns
it into a list where each fault carries the step that fixes it, when one exists:

    {"finding": "sheet_edges:Head/Skin", "what": "...", "verdict": "redo" | "look", "numbers": {...},
     "mend": {"tool": "even_seams", "place": {"part": "Head/Skin"}, "numbers": {}}}

``run(fig, steps, findings)`` is ``figure mend FIGURE.glb --from check.json``: each named mend is tried once on the
figure as its edits have left it, the finding is read again, and the mend is kept only when its finding reads
better and no other reading of the check reads worse (more spots of skin through the cloth, a longer open seam, a
longer hard edge, an eye further off); the rest are taken back. The stills before and after are drawn by the
command. A finding whose mend is a command of its own (``skin match``) is listed, not run.

No Qt here.
"""
from __future__ import annotations

import math

import numpy as np

from . import tools as TL

MODULES = {"even_seams": "even", "turn": "limbs", "pose_match": "limbs", "close_seam": "garment", "relax": "garment",
           "hem": "garment", "heal_auto": "heal_auto", "symmetry": "build", "mass": "build", "fit_outline": "build",
           "decast": "decast", "skin_match": "skin_match"}
# check render's parts (the person's own left and right) as the figure's regions
RENDER_REGION = {"left upper arm": "upper_arm_l", "right upper arm": "upper_arm_r", "left forearm": "lower_arm_l",
                 "right forearm": "lower_arm_r", "left thigh": "upper_leg_l", "right thigh": "upper_leg_r",
                 "left shin": "lower_leg_l", "right shin": "lower_leg_r", "torso": "chest"}
SLEEVE_DEG = 6.0          # a sleeve carried this far off its arm is a finding (look); twice this, redo
EDGE_FAULT_MM = 20.0
SEAM_MEND_M = 0.05        # open seams shorter than this name no mend (a person looks)


def handler(tool: str):
    import importlib
    if tool not in MODULES:
        raise ValueError(f"no mend tool {tool!r}")
    mod = importlib.import_module(f"{__package__}.{MODULES[tool]}")
    return mod.HANDLERS[tool]


def methods() -> dict:
    import importlib
    out = {}
    for m in sorted(set(MODULES.values())):
        try:
            out.update(importlib.import_module(f"{__package__}.{m}").METHODS)
        except ImportError:                                 # a mend not built yet
            pass
    return out


# ====================================================================================================== sleeves
def _mids(P: np.ndarray, ax, edges: np.ndarray) -> np.ndarray:
    """The middle (median) of the points in each slice along a bone (nan where too few)."""
    from . import regions as RG
    t, _, rad = RG.along(ax, P)
    keep = rad <= 1.4 * float(np.median(rad)) if len(rad) else rad > 0      # not the torso's points by the armpit
    P, t = P[keep], t[keep]
    out = np.full((len(edges) - 1, 3), np.nan)
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        s = (t >= a) & (t < b)
        if s.sum() >= 6:
            out[i] = np.median(P[s], axis=0)
    return out


def sleeves(st, garment: list | None = None) -> dict:
    """Each upper arm's and forearm's garment against the arm under it: slice by slice along the bone, the middle of
    the sleeve against the middle of the arm (every point of the body there, those no triangle uses too: a body cut
    away under its garment keeps its points, and they are still the arm's shape). The offset is fitted as a line
    along the bone: its slope is the angle the sleeve is turned off the arm (degrees forward and apart, as ``turn``
    counts them), its mean the distance it sits off (cm). Measured (cyan)."""
    from . import cloth as CL
    from .limbs import rotation_for
    fig = st.fig
    regs = st.regions()
    try:
        skin, cloth = CL._parts(fig, {"parts": garment} if garment and len(garment) == 2 else None)
    except ValueError:
        return {}
    in_skin = np.isin(fig.part_of, skin)
    in_cloth = np.isin(fig.part_of, cloth)
    used = np.zeros(fig.N, bool)
    used[fig.T.ravel()] = True
    out = {}
    # the forearms only: on an upper arm the shoulder's bulk and a body cut away under the garment move the middles
    # by centimetres (read on real figures: 4 to 35 degrees from one slicing to the next), on a forearm they agree
    for r in ("lower_arm_l", "lower_arm_r"):
        if r not in regs.axes:
            continue
        edges = np.linspace(0.1, 0.9, 9)
        tm = 0.5 * (edges[:-1] + edges[1:])
        ax = regs.axes[r]
        w = regs.weight(r)
        b = _mids(st.X[(w > 0.5) & in_skin], ax, edges)
        g = _mids(st.X[(w > 0.5) & in_cloth & used], ax, edges)
        ok = np.isfinite(b[:, 0]) & np.isfinite(g[:, 0])
        if ok.sum() < 4:
            continue
        d = (g - b)[ok]
        side = 1 if r.endswith("_l") else -1
        res = {}
        for word in ("forward", "apart"):
            R = rotation_for(regs, ax, side, 1.0 if word == "forward" else 0.0, 1.0 if word == "apart" else 0.0, 0.0)
            n_dir = (R @ ax.dir) - ax.dir                     # which way a positive turn moves the limb's points
            n_dir /= max(np.linalg.norm(n_dir), 1e-12)
            off = d @ n_dir
            x = tm[ok] * ax.length                            # Theil-Sen: one bad slice (a cuff, an elbow) cannot tilt it
            ii, jj = np.triu_indices(len(x), 1)
            slope = float(np.median((off[jj] - off[ii]) / np.maximum(x[jj] - x[ii], 1e-9)))
            res[word] = (math.degrees(math.atan(slope)), float(off.mean()))
        fw, ap = res["forward"][0], res["apart"][0]
        out[r] = {"forward_deg": round(fw, 1), "apart_deg": round(ap, 1), "angle_deg": round(math.hypot(fw, ap), 1),
                  "off_forward_cm": round(100 * res["forward"][1], 1), "off_apart_cm": round(100 * res["apart"][1], 1),
                  "how": "measured", "colour": "cyan"}
    return out


# ====================================================================================================== the check
def _check(*a, **k):
    return check(*a, **k)


def check(st, parts: list | None = None, tone: bool = False, cast: str | None = None) -> dict:
    """figure check's reading of the figure as its edits have left it. ``tone``: also the skin's tone in its own
    pictures (skin measure); ``cast``: also the share of the dark cloth leaning to that key (decast's reading)."""
    from . import cloth as CL, eyes as EY, measure as MS, seams as SEM, sheet as SH
    fig = st.fig
    data = {"eyes": EY.report(st)}
    try:
        pk = CL.pokes(st, {"parts": parts} if parts and len(parts) == 2 else None)
        data["skin_through_cloth"] = {"spots": pk["spots"], "points": int(len(pk["points"]))}
    except ValueError as e:
        data["skin_through_cloth"] = {"note": str(e)}
    m = MS.measure(fig, st.X, st.regions(), st.joint_pos())
    data["proportions"] = m["verdicts"]
    data["garment"] = SEM.check(fig, parts, X=st.X)
    data["sheets"] = SH.report(st)
    data["sleeves"] = sleeves(st, parts)
    data["bare_skin_share"] = round(bare_skin(st, parts), 5)
    if tone:
        from .skin_match import tone as _tone
        data["skin_tone"] = _tone(st)
    if cast:
        from .decast import cast_share
        data["cast"] = {"key": cast, "share": round(cast_share(st, cast), 4)}
    data["findings"] = findings(data, fig)
    return data


def _garment_names(fig, data) -> list:
    return list((data.get("garment") or {}).get("garment_parts") or [])


def findings(data: dict, fig=None) -> list:
    """Every fault the check found, each with the step that mends it (or the command, or none)."""
    from . import regions as RG
    out = []
    for nm, s in (data.get("sheets") or {}).items():
        lf = float(s.get("longest_fault_mm") or 0.0)
        if lf > EDGE_FAULT_MM:
            out.append({"finding": f"sheet_edges:{nm}", "verdict": "redo" if lf > 2 * EDGE_FAULT_MM else "look",
                        "what": f"{nm}: hard colour edges in the skin picture, the longest {lf:.0f} mm (the rule is "
                                f"{EDGE_FAULT_MM:.0f})",
                        "numbers": {"longest_fault_mm": lf, "edges_over_limit": s.get("edges_over_limit"),
                                    "on_features": s.get("on_features")},
                        "mend": {"tool": "even_seams", "place": {"part": nm}, "numbers": {}}})
    g = data.get("garment") or {}
    gp = _garment_names(fig, data)
    plain = {v: k for k, v in RG.NAMES_PLAIN.items()}
    for i, r in enumerate(g.get("open_seams") or []):
        out.append({"finding": f"open_seam:{i}", "verdict": "redo" if r["length_m"] > 0.1 else "look",
                    "what": f"an open seam in the garment, {100 * r['length_m']:.0f} cm at the {r['region']} "
                            f"({r['kind']})",
                    "numbers": {"length_m": r["length_m"], "at": r["at"]},
                    # a short opening (a collar's cut, a slit under 5 cm) is left to a person: drawn shut it can
                    # fold the cloth's edge over (read on a real suit's collar: a dark notch by the shirt)
                    "mend": {"tool": "close_seam", "place": {"at": r["at"], "region": plain.get(r["region"], r["region"]),
                                                             **({"parts": gp} if gp else {})},
                             "numbers": {}} if r["length_m"] >= SEAM_MEND_M else None})
    sp = (data.get("skin_through_cloth") or {}).get("spots") or []
    if sp:
        out.append({"finding": "skin_through_cloth", "verdict": "redo" if sp[0]["through_m"] > 0.003 else "look",
                    "what": f"{len(sp)} spot(s) of skin through the clothes, the worst {1000 * sp[0]['through_m']:.1f} mm",
                    "numbers": {"spots": len(sp), "worst_m": sp[0]["through_m"]},
                    "mend": {"tool": "cover", "place": {}, "numbers": {}}})
    for r, s in (data.get("sleeves") or {}).items():
        if s["angle_deg"] < SLEEVE_DEG:
            continue
        out.append({"finding": f"sleeve:{r}", "verdict": "redo" if s["angle_deg"] >= 2 * SLEEVE_DEG else "look",
                    "what": f"the garment on the {RG.NAMES_PLAIN.get(r, r)} sits {s['angle_deg']:.0f} degrees off the arm "
                            f"({s['forward_deg']:+.0f} forward, {s['apart_deg']:+.0f} apart)",
                    "numbers": dict(s),
                    "mend": {"tool": "turn", "place": {"region": r, **({"parts": gp} if gp else {})},
                             "numbers": {"forward": -s["forward_deg"], "apart": -s["apart_deg"]}}})
    if data.get("skin_tone"):
        out += tone_findings(data["skin_tone"], figure=True)
    ey = data.get("eyes") or {}
    if any("Align" in n for n in ey.get("notes") or []):
        out.append({"finding": "eyes", "verdict": "look", "what": "an eye is not centred in its opening",
                    "numbers": {}, "mend": {"tool": "eyes", "place": {}, "numbers": {}}})
    return out


def _value(x):
    return x.get("value") if isinstance(x, dict) else x


def tone_findings(res: dict, figure: bool) -> list:
    """skin measure's parts that read off the face as findings: on a figure the mend is ``skin_match`` for that
    part; on a picture or a still it is the command ``skin match`` (a still's figure is named by the caller)."""
    out = []
    for g, p in (res.get("parts") or {}).items():
        v = p.get("verdict")
        if g == "face" or v not in ("look", "redo"):
            continue
        under = bool(p.get("under_cloth"))
        part = g.split(" ")[0] if under else g
        f = {"finding": f"tone:{g}", "verdict": v,
             "what": f"the {part}'s skin reads {' and '.join(p.get('reads') or []) or 'off'} against the face"
                     + (" (under the figure's own cloth)" if under else ""),
             "numbers": {k: _value(p.get(k)) for k in ("lightness_difference", "oklab_distance", "pigment_difference")
                         if p.get(k) is not None}}
        if under:
            f["mend"] = None                                # no still shows it: a person decides
        elif figure:
            f["mend"] = {"tool": "skin_match", "place": {"only": [part]}, "numbers": {}}
        else:
            f["mend"] = None
            f["command"] = f"skin match FIGURE.glb --only {part}"
        out.append(f)
    return out


def render_findings(res: dict, key: str | None = None) -> list:
    """check render's faults as findings, each with the mend on the figure the still was drawn from: cloth missing
    on a limb (skin where the picture has cloth: an opening on that limb) is ``close_seam`` on that region; cloth
    leaning to the key's colour is ``decast``. An outline that differs has no mend here (a redo of the cut)."""
    out = []
    for n, p in (res.get("parts") or {}).items():
        cm = p.get("cloth_missing") or {}
        flagged = [v for v in cm.values() if v.get("share", 0) >= 0.10 and v.get("cm", 0) >= 3.0]
        if flagged and n in RENDER_REGION:
            out.append({"finding": f"render_cloth:{RENDER_REGION[n]}", "verdict": p.get("verdict", "look"),
                        "what": f"the still shows skin where the picture has cloth on the {n} "
                                f"({max(v['share'] for v in flagged):.0%}, {max(v['cm'] for v in flagged):.0f} cm)",
                        "numbers": {"cloth_missing": cm},
                        "mend": {"tool": "close_seam", "place": {"region": RENDER_REGION[n]}, "numbers": {}}})
        elif flagged:
            out.append({"finding": f"render_cloth:{n}", "verdict": p.get("verdict", "look"),
                        "what": f"the still shows skin where the picture has cloth on the {n}",
                        "numbers": {"cloth_missing": cm}, "mend": None})
    for n, s in (res.get("surface") or {}).items():
        ks = s.get("key_share")
        if ks and s.get("verdict") in ("look", "redo") and max(_value(ks["hue"]), _value(ks["rgb"])) >= 0.03:
            out.append({"finding": f"render_key:{n}", "verdict": s["verdict"],
                        "what": f"the {n}'s cloth leans to the key's {ks['key']}",
                        "numbers": {"hue": _value(ks["hue"]), "rgb": _value(ks["rgb"])},
                        "mend": {"tool": "decast", "place": {}, "numbers": {"key": ks["key"]}}})
    return out


# ====================================================================================================== mend
def bare_skin(st, parts: list | None = None, size: int = 320) -> float:
    """How much bare body skin the stills show (front, side, back, three-quarter, both sides), as a share of the
    figure's drawn pixels: a garment moved off the body shows more of it. The head and the hands' own skin count
    too: a sleeve pulled back from the wrist shows more forearm."""
    from ..scan import raster as RA
    from . import cloth as CL, stills as SS
    fig = st.fig
    try:
        skin, cloth = CL._parts(fig, {"parts": parts} if parts and len(parts) == 2 else None)
    except ValueError:
        return 0.0
    keep = SS._opaque_triangles(fig)
    T = fig.T[keep]
    is_skin = np.isin(fig.tri_part[keep], skin)
    regs = st.regions()
    lo, hi = st.X.min(0), st.X.max(0)
    seen = drawn = 0
    for view, fr in (("front", 1), ("side", 1), ("side", -1), ("back", 1), ("three_quarter", 1), ("three_quarter", -1)):
        R, t, f, cx, cy = SS.camera(view, lo, hi, regs.front * fr, size)
        P, z = RA.project(st.X, R, t, f, cx, cy)
        face, _, _ = RA.rasterize(P, z, T, size, size)
        m = face >= 0
        drawn += int(m.sum())
        seen += int(is_skin[face[m]].sum())
    return seen / max(drawn, 1)


def _score(data: dict) -> dict:
    """The numbers a mend must not make worse."""
    sh = data.get("sheets") or {}
    sp = (data.get("skin_through_cloth") or {}).get("spots") or []
    g = data.get("garment") or {}
    eyes = (data.get("eyes") or {}).get("eyes") or []
    return {"edge_" + k: float(v.get("longest_fault_mm") or 0.0) for k, v in sh.items()} | {
        "through_spots": float(len(sp)), "through_worst_mm": 1000.0 * float(sp[0]["through_m"]) if sp else 0.0,
        "open_seam_m": float(sum(r["length_m"] for r in g.get("open_seams") or [])),
        "eye_deg": float(max([abs(e.get("turned_in_deg", 0)) for e in eyes] or [0.0])),
        "bare_skin_pct": 100.0 * float(data.get("bare_skin_share") or 0.0),
        **{"sleeve_" + k: float(v["angle_deg"]) for k, v in (data.get("sleeves") or {}).items()},
        **{"tone_" + g: float(_value(p.get("oklab_distance")) or 0.0)
           for g, p in ((data.get("skin_tone") or {}).get("parts") or {}).items() if g != "face"},
        **({"cast_share": 100.0 * float(data["cast"]["share"])} if data.get("cast") else {})}


TOL = {"cast_share": 0.5, "through_worst_mm": 0.5, "open_seam_m": 0.01, "eye_deg": 0.5, "bare_skin_pct": 0.3}


def _own_keys(f: dict) -> list:
    k = f["finding"]
    if k.startswith("sheet_edges:"):
        return ["edge_" + k.split(":", 1)[1]]
    if k.startswith("open_seam"):
        return ["open_seam_m"]
    if k == "skin_through_cloth":
        return ["through_spots", "through_worst_mm"]
    if k.startswith("sleeve:"):
        return ["sleeve_" + k.split(":", 1)[1]]
    if k == "eyes":
        return ["eye_deg"]
    if k.startswith("tone:"):
        return ["tone_" + k.split(":", 1)[1]]
    if k.startswith("render_cloth:"):
        return ["open_seam_m"]
    if k.startswith("render_key:"):
        return ["cast_share"]
    return []


def run(st, found: list, parts: list | None = None, say=None) -> dict:
    """Each finding's mend tried once on the state; kept when it helps and harms nothing, else taken back.
    Returns {"kept": [steps], "tried": [...]} and leaves the state with the kept mends applied."""
    from . import editlist as EL
    need_tone = any(f["finding"].startswith("tone:") for f in found)
    cast = next((f["mend"]["numbers"].get("key", "green") for f in found if f.get("mend") and
                 f["mend"].get("tool") == "decast"), None)

    def check(st_, parts_):                               # the reading each mend is judged on
        return _check(st_, parts_, tone=need_tone, cast=cast)
    base = check(st, parts)
    before = _score(base)
    kept, tried = [], []
    for f in found:
        m = f.get("mend")
        if not m or not m.get("tool"):
            continue
        if m["tool"] not in EL.ALL_TOOLS:
            tried.append({"finding": f["finding"], "mend": m, "kept": False,
                          "why": f"{m.get('tool')} is not built in this Studio yet"})
            continue
        step = {"tool": m["tool"], "place": dict(m.get("place") or {}), "numbers": dict(m.get("numbers") or {})}
        if step["tool"] == "turn" and f["finding"].startswith("sleeve:"):     # read the carry again just before
            now = sleeves(st, parts).get(f["finding"].split(":", 1)[1])
            if now is None or now["angle_deg"] < SLEEVE_DEG:
                tried.append({"finding": f["finding"], "mend": step, "kept": False,
                              "why": "already within the limit after an earlier mend"})
                continue
            step["numbers"] = {"forward": -now["forward_deg"], "apart": -now["apart_deg"]}
        if say:
            say(f"mend: {f['finding']} with {step['tool']}")
        saved = (st.X.copy(), st.joint_off.copy(), {k: v.copy() for k, v in st.deltas.items()},
                 {k: v.copy() for k, v in st.images.items()})
        try:
            did = EL.apply_step(st, step)
        except ValueError as e:
            tried.append({"finding": f["finding"], "mend": step, "kept": False, "why": str(e)})
            continue
        after = _score(check(st, parts))
        own = _own_keys(f)
        better = all(after.get(k, 0.0) < before.get(k, 0.0) - 1e-6 for k in own) if own else True
        worse = [k for k in after if k not in own and after[k] > before.get(k, 0.0) + TOL.get(k, 1.0)]
        steps = [step]
        if better and worse and set(worse) <= {"through_spots", "through_worst_mm"} and step["tool"] != "cover":
            # the mend moved cloth onto skin that now pokes through: cover those spots as part of the same mend
            cov = {"tool": "cover", "place": {}, "numbers": {}}
            try:
                EL.apply_step(st, cov)
                after = _score(check(st, parts))
                worse = [k for k in after if k not in own and after[k] > before.get(k, 0.0) + TOL.get(k, 1.0)]
                better = all(after.get(k, 0.0) < before.get(k, 0.0) - 1e-6 for k in own) if own else True
                steps.append(cov)
            except ValueError:
                pass
        rec = {"finding": f["finding"], "mend": step, "did": did, "steps": len(steps),
               "own_before": {k: round(before.get(k, 0.0), 3) for k in own},
               "own_after": {k: round(after.get(k, 0.0), 3) for k in own}}
        if better and not worse:
            rec["kept"] = True
            kept.extend(steps)
            before = after
        else:
            rec["kept"] = False
            rec["why"] = ("its finding does not read better" if not better else
                          "it made another reading worse: " + ", ".join(
                              f"{k} {before.get(k, 0):.3g} -> {after[k]:.3g}" for k in worse))
            st.X, st.joint_off, st.deltas, st.images = saved
            st.invalidate()
        tried.append(rec)
    return {"kept": kept, "tried": tried, "before": _score(base), "after": before}


def from_json(got) -> list:
    """The findings in a check's JSON: figure check's ``data.findings``, any check result's ``findings`` (check
    render, skin measure, audit person), or a plain list of findings."""
    out = []

    def walk(x):
        if isinstance(x, dict):
            if isinstance(x.get("findings"), list):
                out.extend(f for f in x["findings"] if isinstance(f, dict) and "finding" in f)
                return
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            if x and all(isinstance(f, dict) and "finding" in f for f in x):
                out.extend(x)
                return
            for v in x:
                walk(v)
    walk(got)
    seen, uniq = set(), []
    for f in out:
        if f["finding"] not in seen:
            seen.add(f["finding"])
            uniq.append(f)
    return uniq
