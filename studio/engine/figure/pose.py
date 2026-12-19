"""A figure posed at a time of one of its animations (linear blend skinning with its own weights), for checks that
need to see it move (seams.py: loose pieces that swing clear). Read only: nothing here changes the figure."""
from __future__ import annotations

import numpy as np

from . import glb as G


def _sample(doc, bin_, sampler, t: float):
    inp = G.read_accessor(doc, bin_, sampler["input"]).reshape(-1)
    out = G.read_accessor(doc, bin_, sampler["output"])
    n = len(inp)
    out = out.reshape(n * (3 if sampler.get("interpolation") == "CUBICSPLINE" else 1), -1)
    if sampler.get("interpolation") == "CUBICSPLINE":
        out = out[1::3]
    if t <= inp[0]:
        return out[0]
    if t >= inp[-1]:
        return out[-1]
    k = int(np.searchsorted(inp, t) - 1)
    if sampler.get("interpolation") == "STEP":
        return out[k]
    f = (t - inp[k]) / max(inp[k + 1] - inp[k], 1e-9)
    a, b = out[k], out[k + 1]
    if len(a) == 4:                                    # quaternions: shortest way, normalised blend
        if np.dot(a, b) < 0:
            b = -b
        q = a * (1 - f) + b * f
        return q / max(np.linalg.norm(q), 1e-12)
    return a * (1 - f) + b * f


def sample_times(fig, anim: int, frames: int = 6) -> list:
    an = fig.doc["animations"][anim]
    end = 0.0
    for s in an.get("samplers", []):
        inp = G.read_accessor(fig.doc, fig.bin, s["input"]).reshape(-1)
        if len(inp):
            end = max(end, float(inp[-1]))
    return list(np.linspace(0.0, end, max(2, frames)))


def posed(fig, anim: int, t: float) -> np.ndarray:
    """Every point of the figure at time t of animation ``anim`` (world, metres)."""
    doc = fig.doc
    nodes = [dict(n) for n in doc.get("nodes", [])]
    an = doc["animations"][anim]
    for ch in an.get("channels", []):
        tgt = ch.get("target", {})
        ni, path = tgt.get("node"), tgt.get("path")
        if ni is None or path not in ("translation", "rotation", "scale"):
            continue
        v = _sample(doc, fig.bin, an["samplers"][ch["sampler"]], t)
        nodes[ni].pop("matrix", None)
        nodes[ni][path] = [float(x) for x in v]
    world, _ = G.world_matrices({"nodes": nodes})
    M = np.stack([world[j.node] @ np.linalg.inv(j.bind) for j in fig.joints]) if fig.joints else np.eye(4)[None]
    Xh = np.c_[fig.X, np.ones(len(fig.X))]
    out = np.zeros((len(fig.X), 3))
    for c in range(fig.J.shape[1]):
        w = fig.W[:, c]
        if not w.any():
            continue
        out += w[:, None] * np.einsum("nij,nj->ni", M[fig.J[:, c]], Xh)[:, :3]
    still = fig.W.sum(1) < 1e-6
    out[still] = fig.X[still]
    return out
