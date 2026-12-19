"""A rigged figure in a GLB file, read so that it can be written back with only what was edited changed
(BUILD_PLAN_FIGURE 0.4 items 6, 7).

What is read:
  * every **point set**: one per POSITION accessor used by a triangle primitive (several primitives can share one,
    and a mesh split into parts can carry its own copy of the same points in each part). For each: the mesh-space
    to world matrix (identity for a skinned mesh, as glTF says), its normal, tangent and morph-target accessors, and
    its JOINTS / WEIGHTS;
  * all points in world space, concatenated (``Figure.X``), the triangles over them, each triangle's material, the
    first texture coordinates;
  * the **weld**: points with the same position bits share one id (``Figure.weld``), so a tool works once per place
    and doubled points move together;
  * the skeleton: each joint's node, name, parent joint, and its bind matrix (the inverse of its inverse bind
    matrix: the joint's world transform when the figure was bound).

What is written: the file's own bytes with positions, normals, tangents, target deltas, joint matrices, moved nodes'
translations and animation translation keys patched in place, the JSON changed only where those need it (accessor
min/max, node translations, ``extras.studio_figure``), and an edited colour picture swapped in (the buffer then
repacked view by view). Nothing is added to or taken from the figure's points, faces, bones, weights, shapes or UVs.

No Qt here (rule 2.2).
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
from dataclasses import dataclass, field

import numpy as np

GLB_MAGIC = 0x46546C67
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942
COMP = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
UNSUPPORTED = ("KHR_draco_mesh_compression", "EXT_meshopt_compression", "KHR_mesh_quantization")
MARK = "Photographic Studio By Bill"


class FigureError(ValueError):
    """The file is not a figure this section can edit (said plainly; not a fault of the Studio)."""


# ====================================================================================================== bytes
def read_glb_bytes(path: str) -> tuple[dict, bytes]:
    with open(path, "rb") as fh:
        data = fh.read()
    if len(data) < 20:
        raise FigureError(f"{os.path.basename(path)} is not a GLB file (too short)")
    magic, version, length = struct.unpack("<III", data[:12])
    if magic != GLB_MAGIC or version != 2:
        raise FigureError(f"{os.path.basename(path)} is not a glTF 2.0 binary (.glb) file")
    off, doc, binc = 12, None, b""
    while off + 8 <= min(length, len(data)):
        n, kind = struct.unpack("<II", data[off:off + 8])
        chunk = data[off + 8: off + 8 + n]
        if kind == CHUNK_JSON and doc is None:
            doc = json.loads(chunk.decode("utf-8"))
        elif kind == CHUNK_BIN and not binc:
            binc = bytes(chunk)
        off += 8 + n
    if doc is None:
        raise FigureError(f"{os.path.basename(path)} has no glTF JSON")
    return doc, binc


def write_glb_bytes(path: str, doc: dict, binc: bytes) -> str:
    js = json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    js += b" " * ((4 - len(js) % 4) % 4)
    bc = bytes(binc) + b"\0" * ((4 - len(binc) % 4) % 4)
    total = 12 + 8 + len(js) + (8 + len(bc) if bc else 0)
    tmp = path + ".partial"
    with open(tmp, "wb") as fh:
        fh.write(struct.pack("<III", GLB_MAGIC, 2, total))
        fh.write(struct.pack("<II", len(js), CHUNK_JSON))
        fh.write(js)
        if bc:
            fh.write(struct.pack("<II", len(bc), CHUNK_BIN))
            fh.write(bc)
    os.replace(tmp, path)
    return path


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


# ====================================================================================================== accessors
def _acc_view(doc: dict, buf, i: int):
    """A NumPy view straight onto accessor ``i``'s bytes (strided, writable when ``buf`` is a bytearray), shape
    (count, ncomp). None for a sparse accessor without a buffer view (all zeros but its sparse values)."""
    a = doc["accessors"][i]
    if "bufferView" not in a:
        return None
    bv = doc["bufferViews"][a["bufferView"]]
    if bv.get("buffer", 0) != 0:
        raise FigureError("the figure keeps data outside the GLB (a second buffer); only self-contained GLB files "
                          "are edited")
    dt = np.dtype(COMP[a["componentType"]]).newbyteorder("<")
    nc = NCOMP[a["type"]]
    off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = bv.get("byteStride") or dt.itemsize * nc
    return np.ndarray((a["count"], nc), dt, buffer=buf, offset=off, strides=(stride, dt.itemsize))


def read_accessor(doc: dict, buf, i: int, as_float: bool = True) -> np.ndarray:
    """Accessor ``i`` as an array (count, ncomp), sparse values applied, normalized integers turned into 0..1."""
    a = doc["accessors"][i]
    nc = NCOMP[a["type"]]
    v = _acc_view(doc, buf, i)
    dt = COMP[a["componentType"]]
    out = np.zeros((a["count"], nc), dt) if v is None else np.array(v)
    sp = a.get("sparse")
    if sp:
        iv = sp["indices"]
        ib = doc["bufferViews"][iv["bufferView"]]
        idx = np.frombuffer(buf, COMP[iv["componentType"]], sp["count"],
                            ib.get("byteOffset", 0) + iv.get("byteOffset", 0)).astype(np.int64)
        vv = sp["values"]
        vb = doc["bufferViews"][vv["bufferView"]]
        vals = np.frombuffer(buf, dt, sp["count"] * nc, vb.get("byteOffset", 0) + vv.get("byteOffset", 0))
        out[idx] = vals.reshape(-1, nc)
    if not as_float:
        return out
    out = out.astype(np.float64)
    if a.get("normalized"):
        out /= float(np.iinfo(dt).max)
    return out


def write_float_accessor(doc: dict, buf: bytearray, i: int, values: np.ndarray) -> None:
    """Write float values into accessor ``i``'s own bytes (positions, normals, tangents, deltas, matrices, keys).
    A sparse accessor gets its sparse values written (the points it lists); its other points stay zero, which is
    right for a delta that the edit leaves at zero. min/max are kept true where the accessor has them."""
    a = doc["accessors"][i]
    if a["componentType"] != 5126:
        raise FigureError("this figure stores positions or normals as integers (quantized): not edited here")
    values = np.asarray(values, np.float64).reshape(a["count"], -1)
    v = _acc_view(doc, buf, i)
    sp = a.get("sparse")
    if v is not None:
        v[...] = values.astype(np.float32)
    if sp:
        iv = sp["indices"]
        ib = doc["bufferViews"][iv["bufferView"]]
        idx = np.frombuffer(bytes(buf[ib.get("byteOffset", 0) + iv.get("byteOffset", 0):][:sp["count"] * 4]),
                            COMP[iv["componentType"]], sp["count"]).astype(np.int64)
        vv = sp["values"]
        vb = doc["bufferViews"][vv["bufferView"]]
        nc = NCOMP[a["type"]]
        tgt = np.ndarray((sp["count"], nc), np.dtype("<f4"), buffer=buf,
                         offset=vb.get("byteOffset", 0) + vv.get("byteOffset", 0))
        tgt[...] = values[idx].astype(np.float32)
    if "min" in a or "max" in a:
        f32 = values.astype(np.float32).astype(np.float64)
        if len(f32):
            a["min"] = [float(x) for x in f32.min(0)]
            a["max"] = [float(x) for x in f32.max(0)]


# ====================================================================================================== nodes
def _quat_mat(q) -> np.ndarray:
    x, y, z, w = [float(c) for c in q]
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def local_matrix(n: dict) -> np.ndarray:
    if "matrix" in n:
        return np.asarray(n["matrix"], np.float64).reshape(4, 4).T          # glTF: column-major
    M = np.eye(4)
    R = _quat_mat(n.get("rotation", (0, 0, 0, 1)))
    S = np.diag(n.get("scale", (1, 1, 1)))
    M[:3, :3] = R @ S
    M[:3, 3] = n.get("translation", (0, 0, 0))
    return M


def world_matrices(doc: dict) -> tuple[list, list]:
    """(world 4x4 per node, parent node per node or -1)."""
    nodes = doc.get("nodes", [])
    parent = [-1] * len(nodes)
    for i, n in enumerate(nodes):
        for c in n.get("children", []):
            parent[c] = i
    world: list = [None] * len(nodes)

    def get(i, depth=0):
        if world[i] is None:
            if depth > 512:
                raise FigureError("the figure's node tree loops")
            L = local_matrix(nodes[i])
            world[i] = L if parent[i] < 0 else get(parent[i], depth + 1) @ L
        return world[i]
    for i in range(len(nodes)):
        get(i)
    return world, parent


# ====================================================================================================== the figure
@dataclass
class Part:
    """One point set: the points one POSITION accessor holds."""
    mesh: int
    mesh_name: str
    prims: list                    # (mesh index, primitive index) pairs using it
    pos: int                       # the POSITION accessor
    count: int
    start: int                     # its first point in Figure.X
    to_world: np.ndarray           # 4x4
    skinned: bool
    normals: list = field(default_factory=list)       # NORMAL accessors (usually one)
    tangents: list = field(default_factory=list)
    target_pos: list = field(default_factory=list)    # morph target POSITION delta accessors
    target_nrm: list = field(default_factory=list)
    target_tan: list = field(default_factory=list)
    target_names: list = field(default_factory=list)

    @property
    def stop(self) -> int:
        return self.start + self.count


@dataclass
class Joint:
    node: int
    name: str
    parent: int                    # index into Figure.joints, -1 for a root
    bind: np.ndarray               # 4x4 world transform at bind (inverse of the inverse bind matrix)
    ibm: tuple                     # (accessor, row) of its inverse bind matrix, or None
    children: list = field(default_factory=list)

    @property
    def pos(self) -> np.ndarray:
        return self.bind[:3, 3]


class Figure:
    """A GLB figure, read once; never changed in place (tools return new positions; ``write`` makes a new file)."""

    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        self.doc, self.bin = read_glb_bytes(path)
        self.sha256 = sha256_file(path)
        need = set(self.doc.get("extensionsRequired", [])) & set(UNSUPPORTED)
        if need:
            raise FigureError(f"the figure is compressed ({', '.join(sorted(need))}); save it uncompressed first")
        self._read_parts()
        self._read_skeleton()
        self._weld()

    # ------------------------------------------------------------------------------ parts and triangles
    def _read_parts(self):
        doc = self.doc
        world, _ = world_matrices(doc)
        nodes = doc.get("nodes", [])
        meshes = doc.get("meshes", [])
        by_pos: dict = {}
        order: list = []
        node_of_mesh: dict = {}
        for i, n in enumerate(nodes):
            if "mesh" in n and n["mesh"] not in node_of_mesh:
                node_of_mesh[n["mesh"]] = (i, "skin" in n)
        for mi, m in enumerate(meshes):
            if mi not in node_of_mesh:
                continue                                  # a mesh no node shows
            ni, skinned = node_of_mesh[mi]
            names = (m.get("extras") or {}).get("targetNames") or []
            for pi, p in enumerate(m.get("primitives", [])):
                at = p.get("attributes", {})
                if p.get("mode", 4) != 4 or "POSITION" not in at:
                    continue
                pa = at["POSITION"]
                if pa not in by_pos:
                    acc = doc["accessors"][pa]
                    if acc["type"] != "VEC3":
                        continue
                    part = Part(mi, m.get("name") or f"mesh {mi}", [], pa, acc["count"], 0,
                                np.eye(4) if skinned else world[ni], skinned)
                    by_pos[pa] = part
                    order.append(part)
                part = by_pos[pa]
                part.prims.append((mi, pi))
                for key, lst in (("NORMAL", part.normals), ("TANGENT", part.tangents)):
                    if key in at and at[key] not in lst:
                        lst.append(at[key])
                for t in p.get("targets", []) or []:
                    if "POSITION" in t and t["POSITION"] not in part.target_pos:
                        part.target_pos.append(t["POSITION"])
                        k = len(part.target_pos) - 1
                        part.target_names.append(names[k] if k < len(names) else f"shape {k}")
                    if "NORMAL" in t and t["NORMAL"] not in part.target_nrm:
                        part.target_nrm.append(t["NORMAL"])
                    if "TANGENT" in t and t["TANGENT"] not in part.target_tan:
                        part.target_tan.append(t["TANGENT"])
        if not order:
            raise FigureError("the file has no triangle mesh")
        s = 0
        for p in order:
            p.start = s
            s += p.count
        self.parts: list[Part] = order
        self.N = s
        X = np.zeros((s, 3))
        UV = np.zeros((s, 2))
        Nr = np.zeros((s, 3))
        tris, tri_part, tri_mat, tri_prim = [], [], [], []
        for k, p in enumerate(order):
            P = read_accessor(doc, self.bin, p.pos)
            X[p.start:p.stop] = P @ p.to_world[:3, :3].T + p.to_world[:3, 3]
            if p.normals:
                n = read_accessor(doc, self.bin, p.normals[0]) @ np.linalg.inv(p.to_world[:3, :3])
                Nr[p.start:p.stop] = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            for mi, pi in p.prims:
                prim = meshes[mi]["primitives"][pi]
                at = prim["attributes"]
                if "TEXCOORD_0" in at and not UV[p.start:p.stop].any():
                    UV[p.start:p.stop] = read_accessor(doc, self.bin, at["TEXCOORD_0"])
                if "indices" in prim:
                    f = read_accessor(doc, self.bin, prim["indices"], as_float=False).reshape(-1, 3).astype(np.int64)
                else:
                    f = np.arange(p.count - p.count % 3, dtype=np.int64).reshape(-1, 3)
                tris.append(f + p.start)
                tri_part.append(np.full(len(f), k, np.int32))
                tri_mat.append(np.full(len(f), -1 if prim.get("material") is None else int(prim["material"]),
                                       np.int32))
                tri_prim.append(np.full(len(f), len(tri_prim), np.int32))
        self.X = X
        self.UV = UV
        self.normals0 = Nr
        self.T = np.concatenate(tris) if tris else np.zeros((0, 3), np.int64)
        self.tri_part = np.concatenate(tri_part) if tri_part else np.zeros(0, np.int32)
        self.tri_material = np.concatenate(tri_mat) if tri_mat else np.zeros(0, np.int32)
        self.part_of = np.repeat(np.arange(len(order)), [p.count for p in order])
        self.size = float(np.linalg.norm(X.max(0) - X.min(0))) or 1.0

    # ------------------------------------------------------------------------------ skeleton and weights
    def _read_skeleton(self):
        doc = self.doc
        nodes = doc.get("nodes", [])
        world, parent = world_matrices(doc)
        self.node_world, self.node_parent = world, parent
        skins = doc.get("skins", [])
        self.joints: list[Joint] = []
        self.joint_of_node: dict = {}
        self.skin_joint_maps: list = []                   # per skin: skin-local joint index -> Figure.joints index
        for s in skins:
            ibm = read_accessor(doc, self.bin, s["inverseBindMatrices"]) if "inverseBindMatrices" in s else None
            jm = []
            for r, ni in enumerate(s.get("joints", [])):
                if ni not in self.joint_of_node:
                    if ibm is not None:
                        IB = ibm[r].reshape(4, 4).T
                        try:
                            B = np.linalg.inv(IB)
                        except np.linalg.LinAlgError:
                            B = world[ni]
                    else:
                        B = world[ni]
                    self.joint_of_node[ni] = len(self.joints)
                    self.joints.append(Joint(ni, nodes[ni].get("name") or f"joint {ni}", -1, B,
                                             (s["inverseBindMatrices"], r) if ibm is not None else None))
                jm.append(self.joint_of_node[ni])
            self.skin_joint_maps.append(jm)
        for j in self.joints:                             # the parent joint: the nearest ancestor that is a joint
            p = parent[j.node]
            while p >= 0 and p not in self.joint_of_node:
                p = parent[p]
            j.parent = self.joint_of_node.get(p, -1)
        for k, j in enumerate(self.joints):
            if j.parent >= 0:
                self.joints[j.parent].children.append(k)
        # weights per point: up to 8 influences, as Figure.joints indices
        self.J = np.zeros((self.N, 8), np.int32)
        self.W = np.zeros((self.N, 8), np.float32)
        skin_of_mesh = {}
        for n in nodes:
            if "mesh" in n and "skin" in n:
                skin_of_mesh.setdefault(n["mesh"], n["skin"])
        for p in self.parts:
            if p.mesh not in skin_of_mesh:
                continue
            jm = np.asarray(self.skin_joint_maps[skin_of_mesh[p.mesh]], np.int32)
            mi, pi = p.prims[0]
            at = doc["meshes"][mi]["primitives"][pi]["attributes"]
            col = 0
            for set_ in range(2):
                jk, wk = f"JOINTS_{set_}", f"WEIGHTS_{set_}"
                if jk not in at or wk not in at:
                    continue
                jj = read_accessor(doc, self.bin, at[jk], as_float=False).astype(np.int64)
                ww = read_accessor(doc, self.bin, at[wk])
                jj = np.clip(jj, 0, max(len(jm) - 1, 0))
                self.J[p.start:p.stop, col:col + 4] = jm[jj] if len(jm) else 0
                self.W[p.start:p.stop, col:col + 4] = ww
                col += 4
        tot = self.W.sum(1, keepdims=True)
        self.W = np.where(tot > 1e-8, self.W / np.maximum(tot, 1e-8), 0).astype(np.float32)
        self.rigged = bool(self.joints) and bool((tot > 1e-8).any())

    # ------------------------------------------------------------------------------ weld
    def _weld(self):
        """Points with the same position bits share one id; the triangles over the ids; the adjacency."""
        key = np.ascontiguousarray(self.X.astype(np.float32)).view(np.dtype((np.void, 12))).ravel()
        _, first, inv = np.unique(key, return_index=True, return_inverse=True)
        self.weld = inv.astype(np.int64)
        self.U = len(first)
        self.weld_first = first
        self.TU = self.weld[self.T] if len(self.T) else self.T

    def adjacency(self):
        """The welded surface's neighbours as a sparse 0/1 matrix (U x U), made once."""
        if getattr(self, "_adj", None) is None:
            from scipy.sparse import coo_matrix
            T = self.TU
            i = np.concatenate([T[:, 0], T[:, 1], T[:, 2], T[:, 1], T[:, 2], T[:, 0]])
            j = np.concatenate([T[:, 1], T[:, 2], T[:, 0], T[:, 0], T[:, 1], T[:, 2]])
            A = coo_matrix((np.ones(len(i), np.float32), (i, j)), shape=(self.U, self.U)).tocsr()
            A.data[:] = 1.0
            self._adj = A
        return self._adj

    # ------------------------------------------------------------------------------ facts
    def layout(self) -> list:
        """What replay checks: each part's mesh name and point count, in file order."""
        return [[p.mesh_name, p.count] for p in self.parts]

    def materials(self) -> list:
        return self.doc.get("materials", [])

    def base_colour_image(self, material: int):
        """The image index of a material's base colour picture, or None."""
        mats = self.materials()
        if material < 0 or material >= len(mats):
            return None
        t = (mats[material].get("pbrMetallicRoughness") or {}).get("baseColorTexture")
        if not t:
            return None
        tex = self.doc.get("textures", [])[t["index"]]
        return tex.get("source")

    def image_bytes(self, image: int) -> bytes:
        im = self.doc["images"][image]
        if "bufferView" not in im:
            raise FigureError("the figure's pictures are outside the GLB")
        bv = self.doc["bufferViews"][im["bufferView"]]
        o = bv.get("byteOffset", 0)
        return self.bin[o:o + bv["byteLength"]]

    def image_array(self, image: int) -> np.ndarray:
        """A picture as uint8 RGB(A), cached."""
        cache = self.__dict__.setdefault("_images", {})
        if image not in cache:
            import io
            from PIL import Image
            with Image.open(io.BytesIO(self.image_bytes(image))) as im:
                im.load()
                cache[image] = np.asarray(im.convert("RGBA" if "A" in im.getbands() else "RGB"))
        return cache[image]


# ====================================================================================================== writing
def _rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-row rotation matrices (n, 3, 3) turning unit vectors a onto b (Rodrigues)."""
    v = np.cross(a, b)
    c = np.einsum("ij,ij->i", a, b)
    s2 = np.einsum("ij,ij->i", v, v)
    K = np.zeros((len(a), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0] = -v[:, 2], v[:, 1], v[:, 2]
    K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -v[:, 0], -v[:, 1], v[:, 0]
    f = np.where(s2 > 1e-20, (1.0 - c) / np.maximum(s2, 1e-20), 0.5)
    R = np.eye(3)[None] + K + (K @ K) * f[:, None, None]
    bad = c < -0.999                                     # opposite: leave as it was (folding is not an edit here)
    R[bad] = np.eye(3)
    return R


def smooth_normals(X: np.ndarray, weld: np.ndarray, U: int, TU: np.ndarray) -> np.ndarray:
    """Area-weighted normals of the welded surface, per welded id (U, 3)."""
    P = np.zeros((U, 3))
    P[weld] = X
    if not len(TU):
        return np.zeros((U, 3))
    a, b, c = P[TU[:, 0]], P[TU[:, 1]], P[TU[:, 2]]
    fn = np.cross(b - a, c - a)
    N = np.zeros((U, 3))
    for k in range(3):
        np.add.at(N, TU[:, k], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-20)


@dataclass
class Changes:
    """What an edit list did, ready to write: new world positions, new target deltas (world, per accessor), joint
    moves (world offset per Figure.joints index), edited pictures (image index -> uint8 array)."""
    X: np.ndarray
    deltas: dict = field(default_factory=dict)
    joint_moves: dict = field(default_factory=dict)
    images: dict = field(default_factory=dict)
    steps: int = 0


def write(fig: Figure, ch: Changes, path: str, note: dict | None = None) -> dict:
    """Write the edited figure to ``path`` (a new file; the original is never touched). Returns what was changed."""
    doc = json.loads(json.dumps(fig.doc))
    buf = bytearray(fig.bin)
    moved = np.linalg.norm(ch.X - fig.X, axis=1) > 0
    report = {"points_moved": int(moved.sum()), "parts_changed": [], "shapes_changed": 0, "joints_moved": 0,
              "pictures_changed": len(ch.images)}
    # normals: turned by the change of the welded smooth normal, only where something moved nearby
    N0 = smooth_normals(fig.X, fig.weld, fig.U, fig.TU)
    N1 = smooth_normals(ch.X, fig.weld, fig.U, fig.TU)
    near = np.zeros(fig.U, bool)
    near[fig.weld[moved]] = True
    if near.any() and len(fig.TU):                      # the moved points' neighbours' normals change too
        hit = near[fig.TU].any(1)
        near[fig.TU[hit].ravel()] = True
    Rw = np.tile(np.eye(3), (fig.U, 1, 1))
    if near.any():
        Rw[near] = _rotation_between(N0[near], N1[near])
    changed_deltas = set()
    for p in fig.parts:                                   # shapes whose deltas the edits really changed
        Li = np.linalg.inv(p.to_world[:3, :3])
        for a in p.target_pos:
            if a in ch.deltas and not np.array_equal((ch.deltas[a] @ Li.T).astype(np.float32),
                                                     read_accessor(doc, fig.bin, a).astype(np.float32)):
                changed_deltas.add(a)
    for p in fig.parts:
        sl = slice(p.start, p.stop)
        if not moved[sl].any() and not near[fig.weld[sl]].any() and not any(a in changed_deltas
                                                                               for a in p.target_pos):
            continue
        if p.mesh_name not in report["parts_changed"]:
            report["parts_changed"].append(p.mesh_name)
        L = p.to_world[:3, :3]
        Li = np.linalg.inv(L)
        P = (ch.X[sl] - p.to_world[:3, 3]) @ Li.T
        write_float_accessor(doc, buf, p.pos, P)
        R = Rw[fig.weld[sl]]                              # world rotations
        Rm = Li[None] @ R @ L[None]                       # the same turn in mesh space (directions)
        Lnt = np.linalg.inv(L).T                          # normals: inverse-transpose
        Rn = np.linalg.inv(Lnt)[None] @ R @ Lnt[None]
        for a in p.normals:
            n = read_accessor(doc, fig.bin, a)
            n2 = np.einsum("nij,nj->ni", Rn, n)
            n2 /= np.maximum(np.linalg.norm(n2, axis=1, keepdims=True), 1e-20)
            keep = ~near[fig.weld[sl]]
            n2[keep] = n[keep]
            write_float_accessor(doc, buf, a, n2)
        for a in p.tangents:
            t = read_accessor(doc, fig.bin, a)
            t2 = t.copy()
            t2[:, :3] = np.einsum("nij,nj->ni", Rm, t[:, :3])
            t2[:, :3] /= np.maximum(np.linalg.norm(t2[:, :3], axis=1, keepdims=True), 1e-20)
            keep = ~near[fig.weld[sl]]
            t2[keep] = t[keep]
            write_float_accessor(doc, buf, a, t2)
        for a in p.target_pos:
            if a in changed_deltas:
                write_float_accessor(doc, buf, a, (ch.deltas[a] @ Li.T).astype(np.float32))
                report["shapes_changed"] += 1
        for a in p.target_nrm:                            # normal deltas: turned with the normal they belong to
            d = read_accessor(doc, fig.bin, a)
            if not d.any():
                continue
            n = read_accessor(doc, fig.bin, p.normals[0]) if p.normals else np.zeros_like(d)
            d2 = np.einsum("nij,nj->ni", Rn, n + d) - np.einsum("nij,nj->ni", Rn, n)
            write_float_accessor(doc, buf, a, d2)
        for a in p.target_tan:
            d = read_accessor(doc, fig.bin, a)
            if d.any():
                write_float_accessor(doc, buf, a, np.einsum("nij,nj->ni", Rm, d))
    if ch.joint_moves:
        report["joints_moved"] = _move_joints(fig, doc, buf, ch.joint_moves)
    binc = bytes(buf)
    if ch.images:
        binc = _swap_images(fig, doc, binc, ch.images)
    ex = doc.setdefault("extras", {}) if isinstance(doc.get("extras", {}), dict) else None
    if ex is not None:
        ex["studio_figure"] = dict({"written_by": MARK, "source_sha256": fig.sha256,
                                    "source": os.path.basename(fig.path), "steps": int(ch.steps)}, **(note or {}))
    write_glb_bytes(path, doc, binc)
    return report


def _move_joints(fig: Figure, doc: dict, buf: bytearray, moves: dict) -> int:
    """Move joints by world offsets: the node's own translation (in its parent's frame), every inverse bind matrix
    (the joint's bind world moves by the offset), and every animation translation key of that node by the same
    local offset. ``moves``: Figure.joints index -> world offset of that joint (a joint's descendants are given
    their own offsets by the caller; here each node's local translation changes by its own offset minus its
    parent's)."""
    nodes = doc["nodes"]
    world, parent = fig.node_world, fig.node_parent
    total = {k: np.asarray(v, float) for k, v in moves.items() if np.linalg.norm(v) > 0}
    if not total:
        return 0
    node_move = {fig.joints[k].node: v for k, v in total.items()}
    local_off: dict = {}
    for ni, v in node_move.items():
        p = parent[ni]
        pv = node_move.get(p, np.zeros(3))
        d_world = v - pv
        if np.linalg.norm(d_world) <= 0:
            continue
        PW = world[p] if p >= 0 else np.eye(4)
        d_local = np.linalg.solve(PW[:3, :3], d_world)
        local_off[ni] = d_local
        n = nodes[ni]
        if "matrix" in n:
            M = list(n["matrix"])
            M[12], M[13], M[14] = M[12] + d_local[0], M[13] + d_local[1], M[14] + d_local[2]
            n["matrix"] = [float(x) for x in M]
        else:
            t = np.asarray(n.get("translation", (0, 0, 0)), float) + d_local
            n["translation"] = [float(x) for x in t]
    # inverse bind matrices: IBM_new = IBM @ translate(-offset)
    done_acc: dict = {}
    for k, v in total.items():
        j = fig.joints[k]
        if j.ibm is None:
            continue
        acc, row = j.ibm
        if acc not in done_acc:
            done_acc[acc] = read_accessor(doc, fig.bin, acc)
        IB = done_acc[acc][row].reshape(4, 4).T
        Tm = np.eye(4)
        Tm[:3, 3] = -v
        done_acc[acc][row] = (IB @ Tm).T.ravel()
    for acc, arr in done_acc.items():
        write_float_accessor(doc, buf, acc, arr)
    # animation translation keys of the moved nodes
    seen = set()
    for an in doc.get("animations", []):
        for c in an.get("channels", []):
            tg = c.get("target", {})
            ni = tg.get("node")
            if tg.get("path") != "translation" or ni not in local_off:
                continue
            out = an["samplers"][c["sampler"]]["output"]
            if out in seen:
                continue
            seen.add(out)
            keys = read_accessor(doc, fig.bin, out)
            interp = an["samplers"][c["sampler"]].get("interpolation", "LINEAR")
            if interp == "CUBICSPLINE":                   # in-tangent, value, out-tangent: only values move
                k3 = keys.reshape(-1, 3, 3)
                k3[:, 1] += local_off[ni]
                keys = k3.reshape(-1, 3)
            else:
                keys = keys + local_off[ni]
            write_float_accessor(doc, buf, out, keys)
    return len(total)


def _swap_images(fig: Figure, doc: dict, binc: bytes, images: dict) -> bytes:
    """Put edited pictures in place of the originals (same format: PNG stays PNG, JPEG stays JPEG). The buffer is
    repacked view by view; every other view's bytes are copied as they were."""
    import io
    from PIL import Image
    new_bytes = {}
    for idx, arr in images.items():
        im = doc["images"][idx]
        mime = im.get("mimeType") or "image/png"
        b = io.BytesIO()
        pic = Image.fromarray(np.ascontiguousarray(arr))
        if mime == "image/jpeg":
            pic.convert("RGB").save(b, "JPEG", quality=95, subsampling=0)
        else:
            pic.save(b, "PNG")
        new_bytes[im["bufferView"]] = b.getvalue()
    views = doc["bufferViews"]
    order = sorted(range(len(views)), key=lambda i: views[i].get("byteOffset", 0))
    out = bytearray()
    for i in order:
        bv = views[i]
        data = new_bytes.get(i)
        if data is None:
            o = bv.get("byteOffset", 0)
            data = binc[o:o + bv["byteLength"]]
        out += b"\0" * ((16 - len(out) % 16) % 16)
        bv["byteOffset"] = len(out)
        bv["byteLength"] = len(data)
        out += data
    doc["buffers"][0]["byteLength"] = len(out)
    return bytes(out)
