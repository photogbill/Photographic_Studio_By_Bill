"""Seams and loose pieces of a garment, and a figure posed in its animation (BUILD_PLAN_CHECK.md 0.3.11), on a
made-up tube garment with known truth: a sleeve closed round its arm has two cuffs and no seam; the same sleeve cut
open along its length has an open seam; a separate patch is a loose piece."""
from __future__ import annotations

import numpy as np

from studio.engine.figure import seams as SE


def _tube(n_round=16, n_long=10, r=0.05, length=0.4, cut=False):
    """Points and triangles of a tube along +x (a sleeve), optionally cut open along its length."""
    a = np.linspace(0, 2 * np.pi, n_round, endpoint=False)
    xs = np.linspace(0, length, n_long)
    P = np.array([[x, r * np.cos(t), r * np.sin(t)] for x in xs for t in a])
    T = []
    for i in range(n_long - 1):
        for j in range(n_round):
            if cut and j == n_round - 1:
                continue
            a0, a1 = i * n_round + j, i * n_round + (j + 1) % n_round
            b0, b1 = a0 + n_round, a1 + n_round
            T += [[a0, a1, b1], [a0, b1, b0]]
    return P, np.array(T)


def test_loops_and_coverage():
    P, T = _tube()
    E = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
    u, c = np.unique(E, axis=0, return_counts=True)
    loops = SE._loops(u[c == 1])
    assert len(loops) == 2                                 # the two cuffs
    for lp in loops:
        assert SE._coverage_deg(P[lp], np.zeros(3), np.array([1.0, 0, 0])) > 300
    P, T = _tube(cut=True)
    E = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
    u, c = np.unique(E, axis=0, return_counts=True)
    loops = SE._loops(u[c == 1])
    assert len(loops) == 1                                 # cuffs and the cut make one open boundary
    lp = np.asarray(loops[0])
    along = np.ptp(P[lp] @ np.array([1.0, 0, 0]))
    assert along > 0.35                                    # it runs the sleeve's length: an open seam
