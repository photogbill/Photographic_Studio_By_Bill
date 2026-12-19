"""Cut-out that decides (BUILD_PLAN_PORTRAIT.md section P, Bill 2026-12-11).

A Person mask made for ADJUSTMENTS is a soft probability (people.part_alpha): right for a gain, wrong for a cut-out,
because nothing turns "probably not" into "not", and on a dark busy background the person finders believe much of
the background is the person (P.0: 86 % kept when she is about 60 %). A cut-out is decided instead, in three zones:

* sure person (cyan, measured): inside the body envelope AND the sources agree (> 0.8; SAM > 0.5 when it ran), plus
  the face oval;
* sure background (cyan, measured): outside the body envelope grown by a margin (P.3), or every source < 0.3, or
  SAM < 0.1 with the person probability < 0.6;
* the band (amber, estimated): everything else, a ribbon round the outline, wider round hair.

Only the band is solved from the photo's own colours (P.5: closed-form matting, Levin, Lischinski and Weiss, TPAMI
2008, written here from the paper; or the guided filter, He, Sun and Tang, as the fast fallback). Sure zones are
exactly 1 and 0. The band's share of the subject says how sure the Studio was, and every run is checked (P.7):
coverage against the envelope, and how much the finders saw outside the body.

The sources are combined by AGREEMENT (a weighted geometric mean, P.4), not by max: one unsure model cannot lift a
pixel. SAM 2.1, when installed, is prompted from the pose (points on the nose, shoulders, hips and hair; the four
corners outside the envelope as "not this"; a box round the envelope) and casts the deciding vote in the band.

No GUI imports (rule 2.2). Everything here works on the pixels of one render (masks.Ctx): S-frame positions.
"""
from __future__ import annotations

import threading
import time

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates

from ... import log as slog

log = slog.get("engine.cutout")

_LAST = threading.local()
EDGES = ("closed-form", "guided")
WHO = ("largest", "all")

# what each method is best for / weak at (plan 23.1), shown in the Studio and in docs/CLI.md
METHODS = {
    "sam-large": ("SAM 2.1 Large decides the edge band", "the finest edges: curls, flyaways, thin parts",
                  "slow: about 2 minutes to look at a photo on a desktop CPU"),
    "sam-tiny": ("SAM 2.1 Tiny decides the edge band", "good edges, four times faster than Large",
                 "softer on fine flyaway hair than Large"),
    "classic": ("the Studio's person finders, by agreement", "no model to install",
                "weak on dark, busy backgrounds: the band is wider and less sure"),
    "closed-form": ("closed-form matting in the band", "hair and soft edges: alpha from the photo's own colours",
                    "slower, and needs memory on a large band"),
    "guided": ("guided filter in the band", "fast, any size", "softer edges, background colour can stay in hair"),
}


def last_report() -> dict | None:
    """What the last decided cut-out on this thread found (method, band share, envelope coverage, warnings)."""
    return getattr(_LAST, "rep", None)


def _smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# ------------------------------------------------------------------------------------------ P.3 the body envelope
def _capsule(xs, ys, a, b, r) -> np.ndarray:
    dx, dy = b[0] - a[0], b[1] - a[1]
    n = dx * dx + dy * dy
    if n < 1e-9:
        return np.hypot(xs - a[0], ys - a[1]) <= r
    t = np.clip(((xs - a[0]) * dx + (ys - a[1]) * dy) / n, 0.0, 1.0)
    return np.hypot(xs - (a[0] + t * dx), ys - (a[1] + t * dy)) <= r


def _ellipse_in(xs, ys, c, ax_u, ax_v, ru, rv) -> np.ndarray:
    dx, dy = xs - c[0], ys - c[1]
    u = (dx * ax_u[0] + dy * ax_u[1]) / max(ru, 1e-6)
    v = (dx * ax_v[0] + dy * ax_v[1]) / max(rv, 1e-6)
    return u * u + v * v <= 1.0


def body_envelope(P, face, xs, ys, sw: float, sh: float, spacing: tuple, margin: float = 0.35,
                  hair: float = 1.2) -> dict:
    """One person's envelope on a render's S-frame positions. ``P``: 33 body points as S-frame fractions with how
    sure each is in view; ``face``: the face map's oval (S pixels) or None; ``spacing``: (dy, dx) S pixels per
    render pixel. Returns {"core", "env", "face", "hair", "hw", "shw"}: the body itself (capsules per limb, the
    torso, the neck, the head), the envelope (core grown by ``margin`` x head width, plus the hair zone: ``hair`` x
    head width above and beside the head and down to the shoulders), the face oval and the hair zone, as booleans."""
    from .people import ARMS, L_HIP, L_SH, LEGS, MOUTH_L, MOUTH_R, R_HIP, R_SH, L_EYE, R_EYE, VISIBLE, _person_frame
    P = np.asarray(P, float).reshape(33, 3)
    up, shw, head, hw = _person_frame(P, sw, sh)
    side = np.array([up[1], -up[0]])
    pts = P[:, :2] * np.array([sw, sh])
    vis = P[:, 2]
    eye_d = float(np.hypot(*(pts[L_EYE] - pts[R_EYE])))
    if min(vis[L_EYE], vis[R_EYE]) > 0.5 and eye_d > 1.0:
        hw = min(hw, 2.4 * eye_d)                      # ear points wander on small pictures; the eyes do not
    if face is not None and len(face) > 4:
        f = np.asarray(face, float)
        fc = f.mean(axis=0)
        ru = float(np.max(np.abs((f - fc) @ side))) * 1.05
        rv = float(np.max(np.abs((f - fc) @ up))) * 1.05
    else:
        mouth = pts[[MOUTH_L, MOUTH_R]].mean(axis=0)
        eyes = pts[[L_EYE, R_EYE]].mean(axis=0)
        fc = 0.5 * (mouth + eyes) + up * 0.1 * hw
        ru, rv = 0.52 * hw, 0.72 * hw
    face_in = _ellipse_in(xs, ys, fc, side, up, ru, rv)
    head_in = _ellipse_in(xs, ys, fc + up * 0.15 * rv, side, up, 1.15 * ru, 1.3 * rv)
    sh_c = pts[[L_SH, R_SH]].mean(axis=0)
    core = head_in | _capsule(xs, ys, fc, sh_c, 0.45 * hw)                    # head and neck
    core |= _capsule(xs, ys, pts[L_SH], pts[R_SH], 0.3 * shw)                 # across the shoulders
    for chain in ARMS:
        for k in range(len(chain) - 1):
            a, b = chain[k], chain[k + 1]
            if vis[a] < VISIBLE or vis[b] < VISIBLE:
                break
            core |= _capsule(xs, ys, pts[a], pts[b], (0.24 - 0.1 * k / 3) * shw)
    for chain in LEGS:
        for k in range(len(chain) - 1):
            a, b = chain[k], chain[k + 1]
            if vis[a] < VISIBLE or vis[b] < VISIBLE:
                break
            core |= _capsule(xs, ys, pts[a], pts[b], (0.33 - 0.15 * k / 3) * shw)
    hips_ok = vis[L_HIP] > VISIBLE and vis[R_HIP] > VISIBLE
    bot = pts[[L_HIP, R_HIP]].mean(axis=0) if hips_ok else sh_c - up * 4.0 * shw   # to the frame's edge
    length = float(np.dot(sh_c - bot, up))
    d_up = (xs - bot[0]) * up[0] + (ys - bot[1]) * up[1]
    mid = 0.5 * (sh_c + bot)
    d_side = np.abs((xs - mid[0]) * side[0] + (ys - mid[1]) * side[1])
    core |= (d_up >= -0.1 * shw) & (d_up <= length) & (d_side <= 0.62 * shw)  # the torso
    if hips_ok:
        core |= _capsule(xs, ys, pts[L_HIP], pts[R_HIP], 0.3 * shw)
    # the hair zone: round the top and sides of the head, and down to the shoulders for long hair
    hz = _ellipse_in(xs, ys, fc + up * 0.25 * rv, side, up, ru + hair * hw, rv + hair * hw)
    dx, dy = xs - fc[0], ys - fc[1]
    along = -(dx * up[0] + dy * up[1])
    across = np.abs(dx * side[0] + dy * side[1])
    drop = float(np.dot(fc - sh_c, up)) + 0.5 * hw
    hz |= (along >= 0) & (along <= drop) & (across <= ru + hair * hw)
    d = distance_transform_edt(~core, sampling=spacing)
    env = (d <= margin * hw) | hz
    return {"core": core, "env": env, "face": face_in, "hair": hz & ~core, "hw": hw, "shw": shw}


# ------------------------------------------------------------------------------------------ SAM from the pose (P.4)
def pose_prompts(shape: dict, who: str = "largest") -> tuple[list, list, list]:
    """SAM prompts from a Person shape (S-frame fractions): positive points on the nose, the shoulders, the hips
    when in frame and the middle of the hair zone (only where the finders agree there is person); negative points
    on the picture's corners that lie outside the body envelope; and a box round the envelope. (fg, bg, box)."""
    from .masks import decode_bitmap
    from .people import L_HIP, L_SH, NOSE, R_HIP, R_SH, VISIBLE, _person_frame
    gw, gh = int(shape["w"]), int(shape["h"])
    k = 160.0 / max(gw, gh)
    W, H = max(8, int(round(gw * k))), max(8, int(round(gh * k)))
    sw, sh = float(W), float(H)
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float64) + 0.5
    prob = decode_bitmap(shape["data"], gw, gh).astype(np.float32) / 255.0
    people = [np.asarray(p, float).reshape(33, 3) for p in shape.get("people") or []]
    if not people:
        raise ValueError("no body points to prompt SAM from")
    envs = [body_envelope(P, None, xs, ys, sw, sh, (1.0, 1.0)) for P in people]
    order = np.argsort([-float(e["env"].mean()) for e in envs])
    use = [int(order[0])] if who == "largest" else list(range(len(people)))
    fg = []
    for i in use:
        P = people[i]
        for j in (NOSE, L_SH, R_SH) + ((L_HIP, R_HIP) if min(P[L_HIP, 2], P[R_HIP, 2]) > VISIBLE else ()):
            x, y = float(P[j, 0]), float(P[j, 1])
            if P[j, 2] > 0.3 and 0.01 < x < 0.99 and 0.01 < y < 0.99:
                fg.append([round(x, 5), round(y, 5)])
        up, shw, head, hw = _person_frame(P, sw, sh)
        hp = head + up * 1.0 * hw                       # up the image is -y: up already points that way
        u, v = hp[0] / sw, hp[1] / sh
        if 0.01 < u < 0.99 and 0.01 < v < 0.99:
            pv = float(prob[min(gh - 1, int(v * gh)), min(gw - 1, int(u * gw))])
            if pv > 0.6:
                fg.append([round(u, 5), round(v, 5)])
    env = np.logical_or.reduce([envs[i]["env"] for i in use])
    bg = []
    for u, v in ((0.03, 0.03), (0.97, 0.03), (0.03, 0.97), (0.97, 0.97)):
        if not env[min(H - 1, int(v * H)), min(W - 1, int(u * W))]:
            bg.append([u, v])
    yy, xx = np.nonzero(env)
    box = [round(max(0.0, xx.min() / W), 4), round(max(0.0, yy.min() / H), 4),
           round(min(1.0, (xx.max() + 1) / W), 4), round(min(1.0, (yy.max() + 1) / H), 4)]
    return fg, bg, box


# ------------------------------------------------------------------------------------------ P.4 agreement
def agree(sources: dict, weights: dict | None = None) -> np.ndarray:
    """Weighted geometric mean of the person probabilities present (one unsure model cannot lift a pixel).
    ``weights``: per-source weight maps (0..1, e.g. where the pose crop covers); a source with weight 0 at a pixel
    has no say there."""
    num, den = None, None
    for k, p in sources.items():
        w = np.ones_like(p) if not weights or k not in weights else weights[k]
        lp = np.log(np.clip(p, 1e-3, 1.0)) * w
        num = lp if num is None else num + lp
        den = w if den is None else den + w
    if num is None:
        raise ValueError("no sources to combine")
    return np.exp(num / np.maximum(den, 1e-6)).astype(np.float32)


def trimap(prob: np.ndarray, env: np.ndarray, face: np.ndarray, sources: dict, sam: np.ndarray | None = None,
           extend: np.ndarray | None = None):
    """(sure person, sure background) booleans (P.2). ``extend``: where every source agrees strongly (> 0.9) the
    envelope may be extended (a raised hand, a hat the pose missed: P.13)."""
    inside = env if extend is None else (env | extend)
    fg = inside & (prob > 0.8)
    if sam is not None:
        fg &= sam > 0.5
    lo = np.ones(prob.shape, bool)
    for p in sources.values():
        lo &= p < 0.3
    bg = ~inside | lo
    if sam is not None:
        bg |= (sam < 0.1) & (prob < 0.6)
    fg = (fg & ~bg) | face
    bg &= ~face
    return fg, bg


# ------------------------------------------------------------------------------------------ colour vote (P.6 without the graph cut)
def _kmeans(X: np.ndarray, k: int, iters: int = 12, seed: int = 0):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), size=min(k, len(X)), replace=False)].copy()
    for _ in range(iters):
        d = ((X[:, None, :] - C[None]) ** 2).sum(-1)
        lab = d.argmin(1)
        for j in range(len(C)):
            m = lab == j
            if m.any():
                C[j] = X[m].mean(0)
    return C, lab


def _gmm_loglik(X: np.ndarray, S: np.ndarray, k: int = 4) -> np.ndarray:
    """Log-likelihood of X under a k-component Gaussian mixture fitted to samples S (k-means, then one full
    covariance each): a colour model of one zone."""
    C, lab = _kmeans(S, k)
    out = np.full(len(X), -np.inf)
    for j in range(len(C)):
        m = lab == j
        if m.sum() < 8:
            continue
        mu = S[m].mean(0)
        cov = np.cov(S[m].T) + 1e-4 * np.eye(S.shape[1])
        inv = np.linalg.inv(cov)
        _, logdet = np.linalg.slogdet(cov)
        d = X - mu
        ll = np.log(m.mean()) - 0.5 * (np.einsum("ni,ij,nj->n", d, inv, d) + logdet)
        out = np.logaddexp(out, ll)
    return out


def colour_vote(img: np.ndarray, fg, bg, band, near_px: float, max_samples: int = 6000) -> np.ndarray:
    """P(person) for the band's pixels from two colour models of this photo (the sure person and the sure background
    near the band), in a mixture each: the GrabCut idea's colour half, without its graph cut (patent check, P.6).
    0.5 where there are too few samples. ``img``: display-encoded colours."""
    out = np.full(fg.shape, 0.5, np.float32)
    if not band.any():
        return out
    d_band = distance_transform_edt(~band)
    rng = np.random.default_rng(1)

    def samples(zone):
        idx = np.flatnonzero(zone & (d_band <= near_px))
        if idx.size < 50:
            idx = np.flatnonzero(zone)
        if idx.size > max_samples:
            idx = rng.choice(idx, max_samples, replace=False)
        return img.reshape(-1, 3)[idx].astype(np.float64)
    Sf, Sb = samples(fg), samples(bg)
    if len(Sf) < 50 or len(Sb) < 50:
        return out
    X = img[band].astype(np.float64)
    lf, lb = _gmm_loglik(X, Sf), _gmm_loglik(X, Sb)
    out[band] = (1.0 / (1.0 + np.exp(np.clip(lb - lf, -30, 30)))).astype(np.float32)
    return out


def graph_cut_band(img: np.ndarray, fg, bg, band, iters: int = 3, gamma: float = 50.0, max_px: int = 250_000,
                   prior: np.ndarray | None = None) -> np.ndarray:
    """P.6: the band relabelled person / background by an iterated graph cut on the photo's edges with two colour
    mixtures (the GrabCut idea: Rother, Kolmogorov, Blake, SIGGRAPH 2004; its patent, US 7,660,463, and Boykov and
    Jolly's graph-cut patents are listed as expired: checked 2026-12-11, BUILD_PLAN_PORTRAIT.md P.14). Written here
    from the paper; max-flow by SciPy (Dinic). Only the band's pixels are nodes; their sure neighbours join the
    source (person) or the sink (background). Worked at most ``max_px`` pixels (reduced, then scaled back).
    ``prior``: an optional person probability added to the colour terms. Returns P(person) 0/1 as float32, 0.5 off
    the band."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import maximum_flow
    H, W = fg.shape
    k = min(1.0, (max_px / float(max(1, H * W))) ** 0.5)
    if k < 1.0:
        from ..imgops import resize_linear
        w2, h2 = max(8, int(W * k)), max(8, int(H * k))
        im = resize_linear(img.astype(np.float32), w2, h2)
        f2 = resize_linear(fg.astype(np.float32), w2, h2) > 0.99
        b2 = resize_linear(bg.astype(np.float32), w2, h2) > 0.99
        pr = None if prior is None else resize_linear(prior.astype(np.float32), w2, h2)
    else:
        im, f2, b2, pr, h2, w2 = img, fg, bg, prior, H, W
    u = ~(f2 | b2)
    if not u.any():
        return np.where(fg, 1.0, np.where(bg, 0.0, 0.5)).astype(np.float32)
    n = int(u.sum())
    idx = -np.ones((h2, w2), np.int64)
    idx[u] = np.arange(n)
    X = im[u].astype(np.float64)
    # pairwise weights (4-neighbours): gamma exp(-beta |dI|^2), beta from the picture's own contrast
    dh = ((im[:, 1:] - im[:, :-1]) ** 2).sum(-1)
    dv = ((im[1:] - im[:-1]) ** 2).sum(-1)
    beta = 1.0 / max(2.0 * float(np.mean(np.r_[dh.ravel(), dv.ravel()])), 1e-8)
    wh, wv = gamma * np.exp(-beta * dh), gamma * np.exp(-beta * dv)
    rows, cols, caps = [], [], []
    src_extra = np.zeros(n)
    snk_extra = np.zeros(n)

    def link(ia, ib, wgt, ka, kb):
        """Edges between pixel sets a and b (same shapes) with weights wgt."""
        both = (ia >= 0) & (ib >= 0)
        rows.append(ia[both]); cols.append(ib[both]); caps.append(wgt[both])
        rows.append(ib[both]); cols.append(ia[both]); caps.append(wgt[both])
        for i_u, other_fg, other_bg, wg in ((ia, kb[0], kb[1], wgt), (ib, ka[0], ka[1], wgt)):
            m = (i_u >= 0) & other_fg
            np.add.at(src_extra, i_u[m], wg[m])
            m = (i_u >= 0) & other_bg
            np.add.at(snk_extra, i_u[m], wg[m])
    link(idx[:, :-1], idx[:, 1:], wh, (f2[:, :-1], b2[:, :-1]), (f2[:, 1:], b2[:, 1:]))
    link(idx[:-1], idx[1:], wv, (f2[:-1], b2[:-1]), (f2[1:], b2[1:]))
    R = np.concatenate(rows) if rows else np.zeros(0, np.int64)
    C = np.concatenate(cols) if cols else np.zeros(0, np.int64)
    K = np.concatenate(caps) if caps else np.zeros(0)
    near = 25.0
    Sf = im[f2].reshape(-1, 3).astype(np.float64)
    Sb = im[b2].reshape(-1, 3).astype(np.float64)
    rng = np.random.default_rng(2)
    lab = None
    S_node, T_node = n, n + 1
    for it in range(iters):
        if lab is not None:                              # refit the mixtures with the band's new labels
            Sf = np.r_[im[f2].reshape(-1, 3), X[lab]].astype(np.float64)
            Sb = np.r_[im[b2].reshape(-1, 3), X[~lab]].astype(np.float64)
        sf = Sf[rng.choice(len(Sf), min(len(Sf), 6000), replace=False)] if len(Sf) else Sf
        sb = Sb[rng.choice(len(Sb), min(len(Sb), 6000), replace=False)] if len(Sb) else Sb
        if len(sf) < 30 or len(sb) < 30:
            break
        lf, lb = _gmm_loglik(X, sf, 5), _gmm_loglik(X, sb, 5)
        lf, lb = np.maximum(lf, -near), np.maximum(lb, -near)
        if pr is not None:
            p = np.clip(pr[u].astype(np.float64), 0.02, 0.98)
            lf, lb = lf + np.log(p), lb + np.log(1 - p)
        # t-links: cost of calling a pixel background = its person likelihood, and the other way
        cap_s = (-lb) - np.minimum(-lb, -lf) + src_extra     # source side (person) edge
        cap_t = (-lf) - np.minimum(-lb, -lf) + snk_extra     # sink side (background) edge
        r_all = np.r_[R, np.full(n, S_node), np.arange(n)]
        c_all = np.r_[C, np.arange(n), np.full(n, T_node)]
        k_all = np.r_[K, cap_s, cap_t]
        scale = 1000.0 / max(float(np.percentile(k_all, 99.9)), 1e-6)
        k_int = np.maximum(np.rint(k_all * scale), 0).astype(np.int32)
        G = coo_matrix((k_int, (r_all, c_all)), shape=(n + 2, n + 2)).tocsr()
        G.sum_duplicates()
        flow = maximum_flow(G, S_node, T_node)
        resid = (G - flow.flow).tocsr()
        resid.data = np.maximum(resid.data, 0)
        resid.eliminate_zeros()
        from scipy.sparse.csgraph import breadth_first_order
        reach = breadth_first_order(resid, S_node, directed=True, return_predecessors=False)
        new = np.zeros(n + 2, bool)
        new[reach] = True
        new = new[:n]
        if lab is not None and (new != lab).mean() < 0.002:
            lab = new
            break
        lab = new
    out = np.where(f2, 1.0, np.where(b2, 0.0, 0.5)).astype(np.float32)
    if lab is not None:
        out[u] = lab.astype(np.float32)
    if k < 1.0:
        from ..imgops import resize_linear
        out = resize_linear(out, W, H)
    return out.astype(np.float32)


# ------------------------------------------------------------------------------------------ P.5 the edge
def guided_edge(guide: np.ndarray, init: np.ndarray, fg, bg, r: int, eps: float = 1e-3) -> np.ndarray:
    """The fast edge: the trimap's soft centre filtered with the photo as guide (colour guided filter on the
    channel mean; He, Sun, Tang), sure zones kept exact."""
    from ..detail.finish import guided
    a0 = np.where(fg, 1.0, np.where(bg, 0.0, init)).astype(np.float32)
    g = guide.mean(axis=2) if guide.ndim == 3 else guide
    a = np.clip(guided(g.astype(np.float32), a0, max(1, int(r)), eps), 0.0, 1.0)
    a[fg] = 1.0
    a[bg] = 0.0
    return a.astype(np.float32)


def matting_laplacian_solve(img: np.ndarray, fg, bg, prior: np.ndarray | None = None, prior_w=None,
                            lam: float = 100.0, eps: float = 1e-5, iters: int = 400, tol: float = 1e-5):
    """Closed-form matting (Levin, Lischinski, Weiss, TPAMI 2008), solved over the unknown band only.

    The matting Laplacian L over 3 x 3 windows (eq. 12 of the paper) ties alpha to a local linear model of the
    colours; the known pixels are fixed (fg = 1, bg = 0) and the unknown ones solved from L_uu a_u = -L_uk a_k
    (+ an optional data term ``prior`` with weight ``prior_w``: the hair segmenter's or SAM's answer), by conjugate
    gradients with a Jacobi preconditioner. ``img``: (h, w, 3) display-encoded colours 0..1. Windows whose nine
    pixels are all known are skipped (they add nothing to the unknowns)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import cg
    h, w = fg.shape
    known = fg | bg
    unk = ~known
    if not unk.any():
        return fg.astype(np.float32)
    # windows (centres) that touch an unknown pixel
    from scipy.ndimage import binary_dilation
    cen = binary_dilation(unk, np.ones((3, 3), bool))
    cen[0, :] = cen[-1, :] = cen[:, 0] = cen[:, -1] = False
    cy, cx = np.nonzero(cen)
    nwin = cy.size
    if nwin == 0:
        return fg.astype(np.float32)
    offs = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
    idx = np.stack([(cy + dy) * w + (cx + dx) for dy, dx in offs], 1)             # (n, 9) pixel indices
    I = img.reshape(-1, 3).astype(np.float64)[idx]                                 # (n, 9, 3)
    mu = I.mean(axis=1)                                                            # (n, 3)
    d = I - mu[:, None, :]
    cov = np.einsum("nki,nkj->nij", d, d) / 9.0 + (eps / 9.0) * np.eye(3)[None]
    inv = np.linalg.inv(cov)
    # W_ij = (1 + (I_i - mu)^T inv (I_j - mu)) / 9 ; L = sum_windows (delta_ij - W_ij)
    vals = (1.0 + np.einsum("nki,nij,nlj->nkl", d, inv, d)) / 9.0                  # (n, 9, 9)
    rows = np.repeat(idx, 9, axis=1).ravel()
    cols = np.tile(idx, (1, 9)).ravel()
    Wm = coo_matrix((vals.ravel(), (rows, cols)), shape=(h * w, h * w)).tocsr()
    deg = np.asarray(Wm.sum(axis=1)).ravel()
    from scipy.sparse import diags
    L = diags(deg) - Wm
    u = np.nonzero(unk.ravel())[0]
    k = np.nonzero(known.ravel())[0]
    ak = fg.ravel()[k].astype(np.float64)
    Luu = L[u][:, u]
    b = -(L[u][:, k] @ ak)
    if prior is not None:
        pw = (np.ones(h * w) if prior_w is None else np.asarray(prior_w, float).ravel())[u] * (lam * 1e-3)
        Luu = Luu + diags(pw)
        b = b + pw * prior.ravel()[u]
    else:
        pw = np.full(u.size, 1e-6)
        Luu = Luu + diags(pw)
        b = b + pw * 0.5
    dg = Luu.diagonal()
    M = diags(1.0 / np.maximum(dg, 1e-9))
    x0 = (prior.ravel()[u] if prior is not None else np.full(u.size, 0.5))
    try:
        sol, info = cg(Luu, b, x0=x0, M=M, rtol=tol, maxiter=iters)
    except TypeError:                                    # older SciPy calls it tol
        sol, info = cg(Luu, b, x0=x0, M=M, tol=tol, maxiter=iters)
    a = fg.astype(np.float64).ravel()
    a[u] = np.clip(sol, 0.0, 1.0)
    return a.reshape(h, w).astype(np.float32)


def closed_form_edge(img: np.ndarray, fg, bg, prior: np.ndarray | None = None, prior_w=None,
                     max_px: float = 1.5e6, lam: float = 100.0) -> tuple[np.ndarray, str]:
    """Closed-form matting in the band, coarse-to-fine when the picture is larger than ``max_px``: solved at a
    size that fits, then the result guides a fine pass in a thin band round its own edge. (alpha, how)."""
    h, w = fg.shape
    if h * w <= max_px:
        return matting_laplacian_solve(img, fg, bg, prior, prior_w, lam), "closed-form"
    from ..imgops import resize_linear
    k = (max_px / float(h * w)) ** 0.5
    sw_, sh_ = max(8, int(w * k)), max(8, int(h * k))
    small = lambda a: resize_linear(a.astype(np.float32), sw_, sh_)       # noqa: E731
    fs, bs = small(fg) > 0.99, small(bg) > 0.99
    a_s = matting_laplacian_solve(small(img), fs, bs, None if prior is None else small(prior),
                                  None if prior_w is None else small(np.asarray(prior_w, np.float32)), lam)
    a_up = resize_linear(a_s, w, h)
    fg2 = fg | (~bg & (a_up > 0.98))
    bg2 = bg | (~fg & (a_up < 0.02))
    if (~(fg2 | bg2)).sum() > max_px:                     # still too big for a full-size solve: guided fine pass
        g = img.mean(axis=2)
        return guided_edge(g, a_up, fg2, bg2, 4), "closed-form (coarse) + guided"
    return matting_laplacian_solve(img, fg2, bg2, a_up, None, lam * 0.2), "closed-form (coarse to fine)"


def foreground(img: np.ndarray, alpha: np.ndarray, r: int = 0, iters: int = 3) -> np.ndarray:
    """Colour decontamination (P.5.4): in the band, the subject's own colour, not the photo's. Blur-fusion
    foreground estimation, written from Forte and Pitie, "Approximate Fast Foreground Colour Estimation" (ICIP 2021),
    in the multi-level spirit of Germer et al. (2020): F and B are averaged with alpha weights over a large window,
    then over smaller ones, each time corrected so that alpha F + (1 - alpha) B gives back the photo. Outside the
    band the photo is kept. ``img``: (h, w, 3) colours 0..1 (linear or display, as long as it is one of them)."""
    from scipy.ndimage import uniform_filter
    a = np.clip(alpha, 0.0, 1.0)[..., None].astype(np.float32)
    I = img.astype(np.float32)
    band = (a[..., 0] > 0.005) & (a[..., 0] < 0.995)
    if not band.any():
        return I.copy()
    h, w = a.shape[:2]
    R = r or max(16, int(0.12 * max(h, w)))
    F, B = I.copy(), I.copy()
    rad = R
    while True:
        size = (2 * rad + 1, 2 * rad + 1, 1)
        for _ in range(iters):
            Fs = uniform_filter(F * a, size) / np.maximum(uniform_filter(a, size), 1e-5)
            Bs = uniform_filter(B * (1.0 - a), size) / np.maximum(uniform_filter(1.0 - a, size), 1e-5)
            res = I - a * Fs - (1.0 - a) * Bs
            F = np.clip(Fs + a * res, 0.0, 1.0)
            B = np.clip(Bs + (1.0 - a) * res, 0.0, 1.0)
        if rad <= 3:
            break
        rad = max(3, rad // 3)
    out = I.copy()
    out[band] = F[band]
    return out


# ------------------------------------------------------------------------------------------ P.7 the check
def check(alpha: np.ndarray, core_area: float, env: np.ndarray, sources: dict, sam_ran: bool = False) -> dict:
    """Coverage against the body, and what the finders believed outside it. Fractions of the picture."""
    cov = float(alpha.mean())
    rep = {"coverage": round(cov, 4), "envelope_area": round(float(env.mean()), 4),
           "body_area": round(core_area, 4),
           "envelope_coverage": round(cov / max(core_area, 1e-6), 3), "warnings": []}
    outside = ~env
    if outside.any() and sources:
        busy = max(float((p[outside] > 0.5).mean()) for p in sources.values())
        rep["finders_outside_body"] = round(busy, 3)
        if busy > 0.05:
            if not sam_ran:
                rep["warnings"].append(
                    f"the person finders saw a person over {busy:.0%} of the background outside the body; it was "
                    "cleared by the body's outline. On a busy background SAM (Optional features) gives a surer "
                    "edge")
            else:
                rep.setdefault("notes", []).append(
                    f"busy background: the person finders saw a person over {busy:.0%} of it; the body's outline "
                    "and SAM cleared it")
    if cov > 1.15 * max(core_area, 1e-6) * 1.6:          # the body's capsules are thin: 1.6 x is a full figure
        rep["warnings"].append("the cut-out kept much more than the person's body; the background may be busy: "
                               "install SAM in Optional features, or click the subject (--click)")
    if cov < 0.5 * core_area:
        rep["warnings"].append("the cut-out is much smaller than the person's body: the person may be cut short")
    return rep


# ------------------------------------------------------------------------------------------ the whole decision
def _grid(sh: dict, key: str, c) -> np.ndarray:
    from .masks import decode_bitmap
    data = sh.get(key) if key != "data" else sh["data"]
    bm = decode_bitmap(data, int(sh["w"]), int(sh["h"])).astype(np.float32) / 255.0
    return _sample(bm, c)


def _sample(bm, c, box=None, cval=None):
    if box is None:
        fy = c.ys / c.sh * bm.shape[0] - 0.5
        fx = c.xs / c.sw * bm.shape[1] - 0.5
    else:
        x0, y0, x1, y1 = box
        fy = (c.ys / c.sh - y0) / max(y1 - y0, 1e-9) * bm.shape[0] - 0.5
        fx = (c.xs / c.sw - x0) / max(x1 - x0, 1e-9) * bm.shape[1] - 0.5
    if cval is None:
        return map_coordinates(bm, [fy, fx], order=1, mode="nearest").astype(np.float32)
    return map_coordinates(bm, [fy, fx], order=1, mode="constant", cval=cval).astype(np.float32)


def _colours(c) -> np.ndarray:
    """The render's colours, display-encoded 0..1 (for matting: what the eye separates)."""
    rgb = np.clip(c.rgb, 0.0, None)
    y = np.maximum(rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32), 1e-6)
    scale = 1.0 / max(float(np.percentile(y, 99.5)), 1e-4)
    x = np.clip(rgb * scale, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055).astype(np.float32)


def cfg_get(sh: dict, key: str, default):
    return (sh.get("_cfg") or {}).get(key, default)


def decide(sh: dict, c) -> np.ndarray:
    """A decided cut-out alpha for a Person shape with "decide": True, on a render's pixels (masks.Ctx). Options
    on the shape: "who" (largest | all), "edge" (guided | closed-form), "hair_gaps" (none | gaps | all), "sources" and "pose_w" (bitmaps from
    find_people), "sam" (a bitmap and its model), "hair_maps". The report goes to last_report()."""
    from .masks import decode_bitmap
    t0 = time.perf_counter()
    H, W = c.xs.shape
    dx = float(abs(c.xs[0, 1] - c.xs[0, 0])) if W > 1 else 1.0
    dy = float(abs(c.ys[1, 0] - c.ys[0, 0])) if H > 1 else 1.0
    spacing = (max(dy, 1e-6), max(dx, 1e-6))
    people = [np.asarray(p, float).reshape(33, 3) for p in sh.get("people") or []]
    faces = [np.asarray(f, float).reshape(-1, 2) * np.array([c.sw, c.sh]) for f in sh.get("faces") or []]
    P0 = _grid(sh, "data", c)
    # the sources (P.4): stored separately when the shape was made for a cut-out; else the old combined map
    srcs, wts = {}, {}
    for k, data in (sh.get("sources") or {}).items():
        srcs[k] = _sample(decode_bitmap(data, int(sh["w"]), int(sh["h"])).astype(np.float32) / 255.0, c)
    for k, data in (sh.get("source_w") or {}).items():
        wts[k] = _sample(decode_bitmap(data, int(sh["w"]), int(sh["h"])).astype(np.float32) / 255.0, c)
    if not srcs:
        srcs = {"combined": P0}
    prob = agree(srcs, wts)
    rep = {"people_found": len(people), "notes": []}
    # P.3: one envelope per person; --who largest keeps the biggest (a portrait's sitter)
    envs = []
    for P in people:
        from .people import _person_frame
        _, _, head, hw = _person_frame(P, c.sw, c.sh)
        fo = [f for f in faces if np.hypot(*(f.mean(axis=0) - head)) < 1.2 * hw]
        envs.append(body_envelope(P, fo[0] if fo else None, c.xs, c.ys, c.sw, c.sh, spacing))
    who = sh.get("who", "largest")
    if envs and who == "largest" and len(envs) > 1:
        areas = [float(e["env"].mean()) for e in envs]
        keep = int(np.argmax(areas))
        for i, a in enumerate(areas):
            if i != keep:
                rep["notes"].append(f"dropped a second figure ({a:.0%} of the picture): smaller than the sitter; "
                                    "use --who all to keep everyone")
        envs = [envs[keep]]
    if envs:
        env = np.logical_or.reduce([e["env"] for e in envs])
        core = np.logical_or.reduce([e["core"] for e in envs])
        face = np.logical_or.reduce([e["face"] for e in envs])
        hair = np.logical_or.reduce([e["hair"] for e in envs])
        hw = max(e["hw"] for e in envs)
    else:                                              # no body points: the finders' own map, and say so
        env = P0 > 0.05
        core = P0 > 0.5
        face = np.zeros_like(env)
        hair = np.zeros_like(env)
        hw = 0.05 * c.long
        rep["notes"].append("no body points were found: the cut-out could not be checked against a body outline")
    # a raised hand, a hat or a wide sleeve the pose missed: kept where every source agrees strongly, next to the body
    strong = prob > cfg_get(sh, "extend_p", 0.85)
    near = distance_transform_edt(~env, sampling=spacing) <= cfg_get(sh, "extend_hw", 0.25) * hw
    extend = strong & near
    sam = None
    if sh.get("sam"):
        s = sh["sam"]
        sam = _sample(decode_bitmap(s["data"], int(s["w"]), int(s["h"])).astype(np.float32) / 255.0, c)
        rep["sam_model"] = s.get("model", "")
    cfg = dict(sh.get("_cfg") or {})                   # developer knobs for the bench (not saved by the Studio)
    fg, bg = trimap(prob, env, face, srcs, sam, extend)
    skin = np.zeros((H, W), np.float32)                # the parts model's skin: never hair, never background
    if sh.get("classes"):
        cw_, ch_ = int(sh["cw"]), int(sh["ch"])
        for name in ("face_skin", "body_skin"):
            d = sh["classes"].get(name)
            if d:
                skin = np.maximum(skin, _sample(decode_bitmap(d, cw_, ch_).astype(np.float32) / 255.0, c))
    hair_p = None
    if sh.get("hair_maps"):
        hair_p = np.zeros((H, W), np.float32)
        for hm in sh["hair_maps"]:
            b = decode_bitmap(hm["data"], int(hm["w"]), int(hm["h"])).astype(np.float32) / 255.0
            hair_p = np.maximum(hair_p, _sample(b, c, tuple(float(v) for v in hm["box"]), cval=0.0))
    # where hair can be: the hair zone and wherever the hair model sees hair, a little grown
    hp = hair_p if hair_p is not None else np.zeros((H, W), np.float32)
    hair_reg = hair | (hp > 0.1)
    hair_reg = distance_transform_edt(~hair_reg, sampling=spacing) <= 0.1 * hw
    if sam is not None:                                # SAM casts the deciding vote (P.4)
        bg |= env & (sam < cfg.get("sam_bg", 0.1)) & (prob < cfg.get("sam_bg_prob", 0.9)) & ~face
        fg |= env & (sam > 0.9) & (prob > 0.5) & ~hair_reg & ~bg
    sure_skin = env & (skin > cfg.get("skin", 0.6)) & ~bg
    if sam is not None:
        sure_skin &= sam > 0.5
    fg |= sure_skin
    img = _colours(c)
    hair_band = cfg.get("hair_band", sh.get("hair_gaps", "none"))   # "gaps" did not beat none on P.0 (rule 9)
    gaps = np.zeros((H, W), bool)
    if hair_band == "all":                             # the whole hair decided pixel by pixel (measured: too loose)
        fg &= ~(hair_reg & ~face & ~sure_skin & ~(hp > 0.95))
    elif hair_band == "gaps":                          # only the gaps between curls the photo's colours call background
        cand = fg & hair_reg & ~face & ~sure_skin & (hp < cfg.get("gap_hair", 0.5))
        if cand.any():
            v = colour_vote(img, fg & ~cand, bg, cand, 0.5 * hw / max(spacing))
            gaps = cand & (v < cfg.get("gap_vote", 0.2))
            from scipy.ndimage import binary_dilation
            gaps = binary_dilation(gaps, iterations=1) & cand
            fg &= ~gaps
    band = ~(fg | bg)
    # the edge
    init = sam if sam is not None else prob
    if gaps.any():
        init = np.where(gaps, init * 0.5, init)
    vote = colour_vote(img, fg, bg, band, 0.5 * hw / max(spacing)) if cfg.get("colour", True) else None
    gc_used = False
    band_share0 = float(band.sum()) / max(float((fg | band).sum()), 1.0)
    if sam is None and cfg.get("graph_cut", sh.get("graph_cut", False)) and band_share0 > 0.15:
        # no SAM and a wide band: relabel it by an iterated graph cut on the photo's edges (P.6)
        t_gc = time.perf_counter()
        lab = graph_cut_band(img, fg, bg, band, prior=init)
        init = np.where(band, 0.15 + 0.7 * lab, init).astype(np.float32)
        gc_used = True
        rep["notes"].append(f"no SAM and a wide edge band ({band_share0:.0%} of the subject): the band was relabelled "
                            f"by a graph cut on the photo's colours ({(time.perf_counter() - t_gc):.1f} s)")
    elif sam is None and vote is not None and cfg.get("classic_vote", True):
        # no SAM: the finders' agreement is unsure over the band, so the photo's own colours vote too (P.6, the
        # colour-model half of the GrabCut idea)
        init = np.where(band, np.sqrt(np.clip(init, 0.0, 1.0) * vote), init).astype(np.float32)
    edge = sh.get("edge", "guided")                   # the bench's winner on P.0 (docs/RESULTS.md, P)
    if edge == "closed-form" and band.sum() > 0:
        prior = init.copy()
        pw = np.full((H, W), cfg.get("w_base", 0.05), np.float32)
        if sam is not None:
            pw[:] = cfg.get("w_sam", 0.3)                 # SAM's outline is a strong vote in the band (P.4)
        if vote is not None:                              # the photo's own colours: background or person here
            in_h = (hair_reg & band) | gaps
            prior = np.where(in_h, np.sqrt(np.clip(prior, 0, 1) * vote), prior)
            pw = np.where(in_h, np.maximum(pw, cfg.get("w_col", 1.0)), pw)
        if hair_p is not None:                            # the hair segmenter's data term (P.5.3)
            hz = hair_p > 0.05
            prior = np.where(hz, np.sqrt(np.clip(prior, 0, 1) * np.maximum(hair_p, 0.02)), prior)
            pw = np.where(hz, np.maximum(pw, cfg.get("w_hair", 0.5) * hair_p), pw)
        try:
            alpha, how = closed_form_edge(img, fg, bg, prior, pw, lam=cfg.get("lam", 100.0))
        except MemoryError:
            alpha, how = guided_edge(img, init, fg, bg, max(2, int(0.006 * max(H, W)))), "guided (memory)"
    else:
        r = max(2, int(round(0.006 * max(H, W))))
        alpha = guided_edge(img, init, fg, bg, r)
        if hair.any():
            ah = guided_edge(img, init, fg, bg, 2 * r)
            alpha = np.where(hair, ah, alpha)
        how = "guided"
    alpha = np.clip(alpha, 0.0, 1.0).astype(np.float32)
    alpha[fg] = 1.0
    alpha[bg] = 0.0
    method = f"sam-{rep['sam_model'].split('-')[-1]}" if sam is not None and rep.get("sam_model") else "classic"
    chk = check(alpha, float(core.mean()), env, srcs, sam is not None)
    rep["notes"] += chk.pop("notes", [])
    rep.update(chk)
    rep.update(method=method + ("+graph-cut" if gc_used else ""), edge=how, hair_gaps=round(float(gaps.mean()), 4), band_share=round(float(band.sum()) / max(float(alpha.sum()), 1.0), 4),
               sure_person=round(float(fg.mean()), 4), sure_background=round(float(bg.mean()), 4),
               ms=round((time.perf_counter() - t0) * 1000.0))
    _LAST.rep = rep
    _LAST.maps = {"fg": fg, "bg": bg, "band": band, "env": env, "prob": prob, "vote": vote, "hair": hp,
                  "skin": skin}
    log.info("cut-out decided: %s, edge %s, coverage %.3f, band %.3f of the subject, %d warning(s), %d ms",
             method, how, rep["coverage"], rep["band_share"], len(rep["warnings"]), rep["ms"])
    return alpha


def last_maps() -> dict | None:
    """The last decision's zones (sure person, sure background, band, envelope, combined probability)."""
    return getattr(_LAST, "maps", None)
