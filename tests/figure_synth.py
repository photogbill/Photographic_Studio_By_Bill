"""A made-up rigged figure with known truth, for the Figure tests (BUILD_PLAN_FIGURE 0.4 item 15).

A standing figure facing +z, metres, +y up, Mixamo-style bone names, built like the figures the 3-D tool delivers:

  * the **body** is one mesh in two parts (torso, neck and arms; legs and feet), and each part carries its own copy
    of all the body's points (as a mesh split by material does), so every body point is doubled;
  * the torso is a closed tube with a **picture seam**: its first and last columns are the same points with different
    texture coordinates;
  * the **head** is a separate mesh (an ellipsoid pushed forward at the chin) overlapping the top of the neck, not
    welded to it, with one **face shape** ("puff": the sides of the head pushed out by 1 cm);
  * one stray body point that no triangle uses;
  * skin weights by distance to the bones; an animation with translation keys on every bone; a pink body picture and
    a tan head picture (a visible line where they meet).

Known truth: crown 1.75 m, chin 1.52 m (head height 0.23), pit of the neck 1.40 m (neck 0.12, 0.52 of a head),
arm joints at x = +-0.18.
"""
from __future__ import annotations

import io
import json
import struct

import math

import numpy as np

CROWN, CHIN, PIT = 1.75, 1.52, 1.40
JOINTS = [  # name, parent, position
    ("mixamorig:Hips", -1, (0.0, 1.00, 0.0)),
    ("mixamorig:Spine", 0, (0.0, 1.10, 0.0)),
    ("mixamorig:Spine1", 1, (0.0, 1.20, 0.0)),
    ("mixamorig:Spine2", 2, (0.0, 1.30, 0.0)),
    ("mixamorig:Neck", 3, (0.0, 1.42, -0.01)),
    ("mixamorig:Head", 4, (0.0, 1.55, -0.01)),
    ("mixamorig:LeftShoulder", 3, (0.03, 1.38, 0.0)),
    ("mixamorig:LeftArm", 6, (0.18, 1.38, 0.0)),
    ("mixamorig:LeftForeArm", 7, (0.18, 1.12, 0.0)),
    ("mixamorig:LeftHand", 8, (0.18, 0.86, 0.0)),
    ("mixamorig:RightShoulder", 3, (-0.03, 1.38, 0.0)),
    ("mixamorig:RightArm", 10, (-0.18, 1.38, 0.0)),
    ("mixamorig:RightForeArm", 11, (-0.18, 1.12, 0.0)),
    ("mixamorig:RightHand", 12, (-0.18, 0.86, 0.0)),
    ("mixamorig:LeftUpLeg", 0, (0.09, 0.95, 0.0)),
    ("mixamorig:LeftLeg", 14, (0.09, 0.52, 0.0)),
    ("mixamorig:LeftFoot", 15, (0.09, 0.08, 0.0)),
    ("mixamorig:LeftToeBase", 16, (0.09, 0.02, 0.12)),
    ("mixamorig:RightUpLeg", 0, (-0.09, 0.95, 0.0)),
    ("mixamorig:RightLeg", 18, (-0.09, 0.52, 0.0)),
    ("mixamorig:RightFoot", 19, (-0.09, 0.08, 0.0)),
    ("mixamorig:RightToeBase", 20, (-0.09, 0.02, 0.12)),
]
ENDS = {5: (0.0, 1.76, -0.01), 9: (0.18, 0.74, 0.0), 13: (-0.18, 0.74, 0.0), 17: (0.09, 0.02, 0.18),
        21: (-0.09, 0.02, 0.18)}


def _tube(a, b, ra, rb, n=24, m=12, rz=None, seam=True, cz=0.0):
    """A tube from a to b (radii ra -> rb; rz: depth radius, default the same). Returns (P, UV, T); with seam the
    last column repeats the first (the picture seam)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    L = np.linalg.norm(d)
    d /= L
    up = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(d, up)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    cols = n + (1 if seam else 0)
    P, UV = [], []
    for i in range(m + 1):
        s = i / m
        r = ra + (rb - ra) * s
        for j in range(cols):
            th = 2 * np.pi * (j % n) / n
            k = (rz / ra if rz else 1.0)
            P.append(a + d * L * s + e1 * r * np.cos(th) + e2 * r * k * np.sin(th) + np.array([0, 0, cz]))
            UV.append((j / n, s))
    T = []
    for i in range(m):
        for j in range(cols - 1 if seam else cols):
            j2 = (j + 1) % cols if not seam else j + 1
            a0, a1 = i * cols + j, i * cols + j2
            b0, b1 = (i + 1) * cols + j, (i + 1) * cols + j2
            T += [(a0, a1, b0), (a1, b1, b0)]          # counter-clockwise from outside (glTF front faces)
    return np.array(P), np.array(UV), np.array(T)


def _cap(centre, ring_pts, uv_c=(0.5, 0.5)):
    """A fan closing a ring: (new point, uv, triangles relative to ring indices given)."""
    return centre


def _ellipsoid(c, r, n=32, m=24, chin=0.0):
    P, UV = [], []
    for i in range(m + 1):
        v = i / m
        ph = np.pi * v                                    # 0 top .. pi bottom
        for j in range(n + 1):
            th = 2 * np.pi * j / n
            x = r[0] * np.sin(ph) * np.cos(th)
            y = r[1] * np.cos(ph)
            z = r[2] * np.sin(ph) * np.sin(th)
            P.append((c[0] + x, c[1] + y, c[2] + z))
            UV.append((j / n, v))
    T = []
    for i in range(m):
        for j in range(n):
            a0, a1 = i * (n + 1) + j, i * (n + 1) + j + 1
            b0, b1 = (i + 1) * (n + 1) + j, (i + 1) * (n + 1) + j + 1
            if i > 0:
                T.append((a0, a1, b0))
            if i < m - 1:
                T.append((a1, b1, b0))
    return np.array(P, float), np.array(UV, float), np.array(T)


def _seg_dist(P, a, b):
    a, b = np.asarray(a), np.asarray(b)
    d = b - a
    t = np.clip((P - a) @ d / max(d @ d, 1e-12), 0, 1)
    return np.linalg.norm(P - (a + np.outer(t, d)), axis=1)


def _weights(P, bones):
    """Up to 4 bones per point, by distance to each bone's segment."""
    D = np.stack([_seg_dist(P, a, b) for _, a, b in bones], 1)
    s = 0.03
    W = np.exp(-(D - D.min(1, keepdims=True)) ** 2 / (2 * s * s))
    idx = np.argsort(-W, 1)[:, :4]
    w = np.take_along_axis(W, idx, 1)
    w[w < 0.02] = 0
    w /= w.sum(1, keepdims=True)
    J = np.array([bones[k][0] for k in range(len(bones))])[idx]
    return J.astype(np.uint16), w.astype(np.float32)


def _png(rgb, size=64):
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(np.full((size, size, 3), rgb, np.uint8)).save(b, "PNG")
    return b.getvalue()


EYE_C = {"l": (0.032, 1.66, 0.085), "r": (-0.032, 1.658, 0.085)}     # the right eye 2 mm low
EYE_IN_DEG = 8.0                                                     # and turned 8 degrees in, towards the nose
BUMP = (0.05, 1.25)                                                  # extras: a bump 5 mm through the dress


def build(path: str, extras: bool = False) -> dict:
    """Write the figure; returns the truth. ``extras``: also two eyes (one turned in and low, an iris picture) and a
    dress over the torso with a small bump of the body poking through it."""
    JOINTS_ = list(JOINTS) + ([("Eye_L", 5, EYE_C["l"]), ("Eye_R", 5, EYE_C["r"])] if extras else [])
    jp = np.array([p for _, _, p in JOINTS_], float)
    # bones for weights: (joint index, segment start, end)
    bones = []
    for k, (name, parent, p) in enumerate(JOINTS):
        kids = [c for c, (_, pp, _) in enumerate(JOINTS) if pp == k]
        end = ENDS.get(k, jp[kids[0]] if kids else p)
        if k in (6, 10):                                  # shoulders: to the arm joint
            end = jp[k + 1]
        if k == 0:
            end = jp[1]
        if k == 3:
            end = jp[4]
        bones.append((k, jp[k], np.asarray(end, float)))
    # body pieces
    pieces = []
    torso = _tube((0, 0.92, 0), (0, PIT, 0), 0.14, 0.13, rz=0.09, n=28, m=48)
    if extras:                                            # a nipple-sized bump on the chest, 9 mm high
        tP = torso[0]
        d2 = (tP[:, 0] - BUMP[0]) ** 2 + (tP[:, 1] - BUMP[1]) ** 2
        tP[:, 2] += np.where(tP[:, 2] > 0, 0.009 * np.exp(-d2 / (2 * 0.008 ** 2)), 0.0)
    pieces.append(("upper", torso))
    neck = _tube((0, PIT - 0.02, -0.01), (0, 1.56, -0.01), 0.045, 0.045, n=20, m=36)
    pieces.append(("upper", neck))
    for sx in (1, -1):
        pieces.append(("upper", _tube((0.155 * sx, 1.40, 0), (0.18 * sx, 1.12, 0), 0.045, 0.038, n=14, m=10)))
        pieces.append(("upper", _tube((0.18 * sx, 1.12, 0), (0.18 * sx, 0.86, 0), 0.036, 0.03, n=14, m=10)))
        pieces.append(("upper", _tube((0.18 * sx, 0.86, 0), (0.18 * sx, 0.74, 0.0), 0.03, 0.02, n=12, m=4)))
        pieces.append(("lower", _tube((0.09 * sx, 0.95, 0), (0.09 * sx, 0.52, 0), 0.07, 0.05, n=16, m=12)))
        pieces.append(("lower", _tube((0.09 * sx, 0.52, 0), (0.09 * sx, 0.08, 0), 0.05, 0.035, n=16, m=12)))
        pieces.append(("lower", _tube((0.09 * sx, 0.06, -0.03), (0.09 * sx, 0.03, 0.18), 0.035, 0.03, n=12, m=4)))
    # the torso's top: a flat ring from the torso's edge to the neck (so the profile steps forward at the pit)
    tp, tuv, tt = torso
    top_ring = np.arange(48 * 29, 49 * 29)
    P_all, UV_all, T_up, T_lo = [], [], [], []
    base = 0
    for which, (P, UV, T) in pieces:
        P_all.append(P)
        UV_all.append(UV)
        (T_up if which == "upper" else T_lo).append(T + base)
        if which == "upper" and P is tp:
            # fan from the torso top ring to a centre point
            c_idx = base + len(P)
            ring = top_ring + base
            fan = [(ring[j], ring[j + 1], c_idx) for j in range(len(ring) - 1)]
            P_all.append(np.array([[0.0, PIT, -0.005]]))
            UV_all.append(np.array([[0.5, 0.95]]))
            T_up.append(np.array(fan))
            base += 1
        base += len(P)
    P_all.append(np.array([[0.02, 1.2, 0.0845]]))         # a stray point no triangle uses (delivered figures have
    UV_all.append(np.array([[0.5, 0.5]]))                 # them): tools must leave it where it is
    BP = np.concatenate(P_all)
    BUV = np.concatenate(UV_all)
    TU, TL = np.concatenate(T_up), np.concatenate(T_lo)
    BJ, BW = _weights(BP, [b for b in bones if b[0] != 5])
    # head: an ellipsoid pushed forward at the bottom (the chin), its lowest front point at CHIN
    HP, HUV, HT = _ellipsoid((0.0, 1.635, 0.03), (0.075, 0.115, 0.10), n=32, m=28)
    low = np.clip((1.62 - HP[:, 1]) / 0.1, 0, 1)
    HP[:, 2] += 0.02 * low * (HP[:, 2] > 0.03)
    HJ = np.full((len(HP), 4), 5, np.uint16)
    HW = np.zeros((len(HP), 4), np.float32)
    HW[:, 0] = 1.0
    puff = np.zeros_like(HP)
    side = np.abs(HP[:, 0]) > 0.03
    puff[side, 0] = 0.01 * np.sign(HP[side, 0])
    # ---- the GLB
    bin_ = bytearray()
    doc = {"asset": {"version": "2.0", "generator": "synthetic test figure"}, "scene": 0, "scenes": [{"nodes": [0]}],
           "nodes": [], "meshes": [], "accessors": [], "bufferViews": [], "buffers": [], "materials": [],
           "textures": [], "images": [], "samplers": [{}], "skins": [], "animations": []}

    def view(data: bytes, target=None):
        while len(bin_) % 16:
            bin_.append(0)
        bv = {"buffer": 0, "byteOffset": len(bin_), "byteLength": len(data)}
        if target:
            bv["target"] = target
        bin_.extend(data)
        doc["bufferViews"].append(bv)
        return len(doc["bufferViews"]) - 1

    def acc(arr, ctype, typ, target=None, minmax=False, normalized=False):
        arr = np.ascontiguousarray(arr)
        v = view(arr.tobytes(), target)
        a = {"bufferView": v, "componentType": ctype, "count": int(len(arr)), "type": typ}
        if normalized:
            a["normalized"] = True
        if minmax:
            a["min"] = [float(x) for x in arr.reshape(len(arr), -1).min(0)]
            a["max"] = [float(x) for x in arr.reshape(len(arr), -1).max(0)]
        doc["accessors"].append(a)
        return len(doc["accessors"]) - 1

    def normals(P, T):
        N = np.zeros_like(P)
        fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
        for k in range(3):
            np.add.at(N, T[:, k], fn)
        return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    # pictures and materials
    for rgb, name in (((228, 170, 160), "BodySkin"), ((196, 140, 100), "HeadSkin")):
        im = {"bufferView": view(_png(rgb)), "mimeType": "image/png"}
        doc["images"].append(im)
        doc["textures"].append({"source": len(doc["images"]) - 1, "sampler": 0})
        doc["materials"].append({"name": name, "pbrMetallicRoughness": {
            "baseColorTexture": {"index": len(doc["textures"]) - 1}, "metallicFactor": 0.0}})
    doc["materials"].append({"name": "BodyLegs", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}})
    f32, u16, u32 = 5126, 5123, 5125
    BN = normals(BP, np.concatenate([TU, TL]))
    prims = []
    for T, mat in ((TU, 0), (TL, 2)):                     # each part its own copy of every body point
        at = {"POSITION": acc(BP.astype(np.float32), f32, "VEC3", 34962, True),
              "NORMAL": acc(BN.astype(np.float32), f32, "VEC3", 34962),
              "TEXCOORD_0": acc(BUV.astype(np.float32), f32, "VEC2", 34962),
              "JOINTS_0": acc(BJ, u16, "VEC4", 34962), "WEIGHTS_0": acc(BW, f32, "VEC4", 34962)}
        prims.append({"attributes": at, "indices": acc(T.astype(np.uint32).ravel(), u32, "SCALAR", 34963),
                      "material": mat})
    doc["meshes"].append({"name": "Body", "primitives": prims})
    HN = normals(HP, HT)
    hat = {"POSITION": acc(HP.astype(np.float32), f32, "VEC3", 34962, True),
           "NORMAL": acc(HN.astype(np.float32), f32, "VEC3", 34962),
           "TEXCOORD_0": acc(HUV.astype(np.float32), f32, "VEC2", 34962),
           "JOINTS_0": acc(HJ, u16, "VEC4", 34962), "WEIGHTS_0": acc(HW, f32, "VEC4", 34962)}
    doc["meshes"].append({"name": "Head", "extras": {"targetNames": ["puff"]}, "primitives": [{
        "attributes": hat, "indices": acc(HT.astype(np.uint32).ravel(), u32, "SCALAR", 34963), "material": 1,
        "targets": [{"POSITION": acc(puff.astype(np.float32), f32, "VEC3", None, True)}]}], "weights": [0.0]})
    extra_meshes = []
    if extras:
        def r_at(y):
            return 0.14 - 0.01 * (y - 0.92) / (PIT - 0.92)
        CP, CUV, CT = _tube((0, 1.02, 0), (0, 1.33, 0), r_at(1.02) + 0.006, r_at(1.33) + 0.006,
                            rz=(r_at(1.02) + 0.006) * 0.09 / 0.14, n=40, m=40)
        CJ, CW = _weights(CP, [b for b in bones if b[0] in (1, 2, 3)])
        doc["materials"].append({"name": "Cloth", "pbrMetallicRoughness": {"baseColorFactor": [0.9, 0.9, 0.92, 1]},
                                 "doubleSided": True})
        cat = {"POSITION": acc(CP.astype(np.float32), f32, "VEC3", 34962, True),
               "NORMAL": acc(normals(CP, CT).astype(np.float32), f32, "VEC3", 34962),
               "TEXCOORD_0": acc(CUV.astype(np.float32), f32, "VEC2", 34962),
               "JOINTS_0": acc(CJ, u16, "VEC4", 34962), "WEIGHTS_0": acc(CW, f32, "VEC4", 34962)}
        doc["meshes"].append({"name": "Costume", "primitives": [{"attributes": cat, "material": len(doc["materials"]) - 1,
                              "indices": acc(CT.astype(np.uint32).ravel(), u32, "SCALAR", 34963)}]})
        extra_meshes.append(len(doc["meshes"]) - 1)
        rng = np.random.default_rng(3)
        iris = np.clip(rng.normal(0, 12, (32, 32, 3)) + (120, 85, 50), 0, 255).astype(np.uint8)
        import io as _io
        from PIL import Image
        b = _io.BytesIO()
        Image.fromarray(iris).save(b, "PNG")
        doc["images"].append({"bufferView": view(b.getvalue()), "mimeType": "image/png"})
        doc["textures"].append({"source": len(doc["images"]) - 1, "sampler": 0})
        doc["materials"].append({"name": "Iris", "pbrMetallicRoughness": {
            "baseColorTexture": {"index": len(doc["textures"]) - 1}}})
        doc["materials"].append({"name": "Cornea", "alphaMode": "BLEND",
                                 "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 0.1]}})
        iris_m, cornea_m = len(doc["materials"]) - 2, len(doc["materials"]) - 1
        for side, jk in (("l", len(JOINTS)), ("r", len(JOINTS) + 1)):
            c = np.asarray(EYE_C[side])
            a = math.radians(EYE_IN_DEG) if side == "r" else 0.0
            g = np.array([math.sin(a), 0.0, math.cos(a)])          # the right eye looks in, towards +x (the nose)
            prims_e = []
            for P_, UV_, T_, mat in ((*_ellipsoid(c, (0.012, 0.012, 0.012), 24, 16), iris_m),
                                     (*_ellipsoid(c + g * 0.0095, (0.0055, 0.0055, 0.0055), 12, 8), cornea_m)):
                J_ = np.full((len(P_), 4), jk, np.uint16)
                W_ = np.zeros((len(P_), 4), np.float32)
                W_[:, 0] = 1.0
                at_ = {"POSITION": acc(P_.astype(np.float32), f32, "VEC3", 34962, True),
                       "NORMAL": acc(normals(P_, T_).astype(np.float32), f32, "VEC3", 34962),
                       "TEXCOORD_0": acc(UV_.astype(np.float32), f32, "VEC2", 34962),
                       "JOINTS_0": acc(J_, u16, "VEC4", 34962), "WEIGHTS_0": acc(W_, f32, "VEC4", 34962)}
                prims_e.append({"attributes": at_, "material": mat,
                                "indices": acc(T_.astype(np.uint32).ravel(), u32, "SCALAR", 34963)})
            doc["meshes"].append({"name": "Eye_L" if side == "l" else "Eye_R", "primitives": prims_e})
            extra_meshes.append(len(doc["meshes"]) - 1)
    # nodes: 0 root, 1 body mesh, 2 head mesh, 3.. joints, then any extra meshes
    doc["nodes"].append({"name": "character", "children": [1, 2, 3]})
    doc["nodes"].append({"name": "Body", "mesh": 0, "skin": 0})
    doc["nodes"].append({"name": "Head", "mesh": 1, "skin": 0})
    jn = [3 + k for k in range(len(JOINTS_))]
    for k, (name, parent, p) in enumerate(JOINTS_):
        pp = jp[parent] if parent >= 0 else np.zeros(3)
        node = {"name": name, "translation": [float(x) for x in (np.asarray(p) - pp)]}
        kids = [jn[c] for c, (_, q, _) in enumerate(JOINTS_) if q == k]
        if kids:
            node["children"] = kids
        doc["nodes"].append(node)
    for mi in extra_meshes:
        doc["nodes"].append({"name": doc["meshes"][mi]["name"], "mesh": mi, "skin": 0})
        doc["nodes"][0]["children"].append(len(doc["nodes"]) - 1)
    ibm = np.zeros((len(JOINTS_), 16), np.float32)
    for k in range(len(JOINTS_)):
        M = np.eye(4)
        M[:3, 3] = -jp[k]
        ibm[k] = M.T.ravel()
    doc["skins"].append({"joints": jn, "inverseBindMatrices": acc(ibm, f32, "MAT4")})
    # an animation: every bone's translation held at rest (two keys), the neck nodding
    times = acc(np.array([0.0, 1.0], np.float32), f32, "SCALAR", None, True)
    ch, sm = [], []
    for k, (name, parent, p) in enumerate(JOINTS):
        t = doc["nodes"][jn[k]]["translation"]
        sm.append({"input": times, "output": acc(np.array([t, t], np.float32), f32, "VEC3"),
                   "interpolation": "LINEAR"})
        ch.append({"sampler": len(sm) - 1, "target": {"node": jn[k], "path": "translation"}})
    q = np.array([[0, 0, 0, 1], [0.0998, 0, 0, 0.995]], np.float32)
    sm.append({"input": times, "output": acc(q, f32, "VEC4"), "interpolation": "LINEAR"})
    ch.append({"sampler": len(sm) - 1, "target": {"node": jn[4], "path": "rotation"}})
    doc["animations"].append({"name": "Nod", "channels": ch, "samplers": sm})
    doc["buffers"].append({"byteLength": len(bin_)})
    js = json.dumps(doc).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    while len(bin_) % 4:
        bin_.append(0)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(bin_)))
        fh.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        fh.write(struct.pack("<II", len(bin_), 0x004E4942) + bytes(bin_))
    return {"crown": CROWN, "chin": CHIN, "pit": PIT, "head_height": CROWN - CHIN, "neck": CHIN - PIT,
            "arm_x": 0.18, "body_points": len(BP), "head_points": len(HP)}
