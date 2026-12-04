"""
Grid map of the maze: the SLAM map squared up to north-south / east-west and its walls snapped onto one square grid.

The maze is a square grid: every wall runs N-S or E-W, sits on a grid line, and walls are at least one hallway apart.
The SLAM map (slam_map_v1) bends: its headings drift tens of degrees over a drive. This rebuilds it in 4 steps:

  1. WALLS PER FRAME   the floor/wall edge in every recorded picture (wall_view_v1, vectorised here) -> wall pieces and
                       the angle of the walls in that picture (mod 90 deg, ~0.3 deg accurate).
  2. HEADINGS          the SLAM heading of every frame is turned by the smallest angle that makes its walls run exactly
                       N-S / E-W; that correction is smoothed along each drive (the map bends slowly) -> headings
                       that no longer drift.
  3. POSITIONS         re-solved by robust linear least squares: every step of a drive (the SLAM step, turned by the
                       correction), every drive starts at the spawn, and every loop closure (same place seen twice).
  4. WALL GRID         the wall pieces, now axis-aligned, vote for grid lines: the line spacing is the hallway width
                       (the most common distance between parallel walls), the offset the best fit. Every grid edge gets
                       wall votes (pieces on it) and free votes (a drive crossed it); the outer border is a square.
                       Repeated with the map nudged towards the walls (iterations) until it stops changing.

    GridMap.build(frames, Q, closures, cache_dir) -> GridMap (cached in cache_dir/grid_map_*.npz)
    gm.P               (n, 3) poses in the grid map (x, y metres, heading radians CCW, N = +y)
    gm.walls_h/v       boolean wall edges; gm.render(...) draws them

Offline (draws logs/grid_map.png from the cached SLAM map):
    uv run python source/grid_map.py data/fa948e96c322 cache/fa948e96c322
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import wall_view_v1 as W

QUARTER = math.pi / 2
GRID_EVERY = int(os.environ.get("GRID_EVERY", 1))        # wall pieces from every Nth frame (1 = all)
SMOOTH = int(os.environ.get("GRID_SMOOTH", 12))          # heading correction smoothed over +- this many frames
INIT = os.environ.get("GRID_INIT", "plain")              # plain: start from the least-squares positions; dead: from dead reckoning
ZMAX_MAP = 0.9                                            # wall pieces nearer than this go into the map (m)


# ------------------------------------------------------------------------------------------------ 1. walls per frame
def boundary(img: np.ndarray) -> np.ndarray:
    """wall_view_v1.boundary, vectorised (same result, ~20x faster)."""
    if img.shape[1] != 320:
        img = cv2.resize(img, (320, 240))
    H = img.shape[0]
    f = img.astype(np.int32)
    d0 = ((f - W.FLOOR[0].astype(np.int32)) ** 2).sum(2)
    d1 = ((f - W.FLOOR[1].astype(np.int32)) ** 2).sum(2)
    floor = np.minimum(d0, d1) < 18 * 18
    u = np.arange(0, 320, 2)
    top = int(W.CY) + 3                                     # rows below the horizon that can hold the edge
    nonfloor = ~floor[top:, u]
    rev = nonfloor[::-1]
    has = rev.any(0)
    v = (H - 1) - rev.argmax(0)
    ok = has & (v > W.CY + 3) & (v < H - 2)
    ok &= img[np.clip(v, 0, H - 1), u].min(1) <= 245
    return np.stack([u[ok], v[ok] + 0.5], 1).astype(float)


def pieces(img: np.ndarray, zmax: float = W.ZMAX) -> list:
    """wall_view_v1.pieces with the fast boundary."""
    pts = boundary(img)
    if len(pts) < 6:
        return []
    z = W.FX * W.CAM_H / (pts[:, 1] - W.CY)
    g = np.stack([(pts[:, 0] - W.CX) * z / W.FX, z], 1)
    out, start = [], 0
    for i in range(1, len(pts) + 1):
        if i == len(pts) or pts[i, 0] - pts[i - 1, 0] > 4 or abs(pts[i, 1] - pts[i - 1, 1]) > 6:
            run = g[start:i]
            if len(run) >= 6:
                for a, b in W._split(run):
                    if b - a + 1 < 6:
                        continue
                    seg = run[a:b + 1]
                    if np.hypot(*(seg[-1] - seg[0])) < 0.06 or np.min(np.hypot(seg[:, 0], seg[:, 1])) > zmax:
                        continue
                    out.append(seg.astype(np.float32))
            start = i
    return out


def _segments(pcs) -> np.ndarray:
    """Straight wall pieces -> (k, 5) rows (x0, z0, x1, z1, weight) in camera floor coordinates (end points of the
    best-fit line), only the straight, near ones."""
    rows = []
    for seg in pcs:
        rr = np.hypot(seg[:, 0], seg[:, 1])
        if rr.min() > ZMAX_MAP:
            continue
        m = seg.mean(0)
        X = seg - m
        _, S, Vt = np.linalg.svd(X, full_matrices=False)
        if S[1] / math.sqrt(len(seg)) > 0.006:
            continue
        d = Vt[0]
        t = X @ d
        a, b = m + d * t.min(), m + d * t.max()
        L = float(t.max() - t.min())
        if L < 0.05:
            continue
        rows.append((a[0], a[1], b[0], b[1], L / (0.2 + rr.min())))
    return np.array(rows, np.float32).reshape(-1, 5)


def frame_walls(frames, cache_dir: Path, log=print, every: int = GRID_EVERY):
    """Per kept frame: wall angle (mod 90 deg, radians, NaN if none) and straight wall segments. Cached."""
    n = len(frames)
    key = hashlib.md5(("|".join(Path(frames[i].path).parent.name + "/" + Path(frames[i].path).name for i in (0, n // 2, n - 1)) + f"{n}_{every}_v2").encode()).hexdigest()[:10]
    path = Path(cache_dir) / f"grid_walls_{key}.npz"
    if path.exists():
        z = np.load(path)
        return z["angle"], z["segs"], z["seg_frame"]
    t0 = time.time()
    idx = list(range(0, n, every))

    def one(i):
        img = cv2.imread(str(frames[i].path))
        if img is None:
            return i, float("nan"), np.zeros((0, 5), np.float32)
        pcs = pieces(img)
        a = W.piece_angle(pcs)
        return i, (float("nan") if a is None else a), _segments(pcs)

    angle = np.full(n, np.nan)
    segs, owner = [], []
    with ThreadPoolExecutor(max(2, (os.cpu_count() or 4) - 2)) as ex:
        for k, (i, a, s) in enumerate(ex.map(one, idx, chunksize=64)):
            angle[i] = a
            if len(s):
                segs.append(s)
                owner.append(np.full(len(s), i, np.int32))
            if k % 2000 == 0 and k:
                log(f"grid map: walls in {k}/{len(idx)} pictures ({time.time() - t0:.0f}s)")
    segs = np.concatenate(segs) if segs else np.zeros((0, 5), np.float32)
    owner = np.concatenate(owner) if owner else np.zeros(0, np.int32)
    try:
        np.savez_compressed(path, angle=angle, segs=segs, seg_frame=owner)
    except Exception as exc:
        log(f"grid map: could not cache the walls: {exc}")
    log(f"grid map: walls in {len(idx)} pictures ({time.time() - t0:.0f}s)")
    return angle, segs, owner


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def wrap90(a):
    return (np.asarray(a) + QUARTER / 2) % QUARTER - QUARTER / 2


# ------------------------------------------------------------------------------------------------ 2. headings
def heading_correction(angle, Q, bounds, closures=None, smooth: int = SMOOTH, log=print):
    """Per frame: the turn that squares the SLAM heading up with the walls it sees, unwrapped and smoothed along each
    drive (the SLAM map bends slowly, so the correction changes slowly; single wrong wall angles are smoothed away).
    The wall angle repeats every 90 deg, so where the walls are unclear the unwrapping can slip a whole quarter turn.
    The drive is cut into stretches at those places, and each stretch's quarter turns are decided by the loop closures:
    two frames that show the same place need the same correction (the SLAM map already agrees on their relative turn).
    Stretches holding a drive's start are fixed (the spawn faces along the grid)."""
    n = len(Q)
    c_raw = wrap90(-angle - Q[:, 2])
    c = np.zeros(n)
    seg = np.full(n, -1)
    n_seg = 0
    starts = []
    for s0, e0 in bounds:
        idx = np.arange(s0, e0)
        ok = idx[np.isfinite(c_raw[idx])]
        if len(ok) < 3:
            seg[idx] = n_seg
            starts.append(n_seg)
            n_seg += 1
            continue
        z = np.exp(4j * c_raw[ok])
        k = 2 * smooth + 1
        zs = np.convolve(np.pad(z, smooth, mode="edge"), np.ones(k) / k, mode="valid")     # circular mean, 4x angle
        u = np.unwrap(np.angle(zs)) / 4
        u -= round(u[0] / QUARTER) * QUARTER                                                # drive starts at the spawn, on the grid
        c[idx] = np.interp(idx, ok, u)
        # cut where the walls were unclear (weak circular mean), the correction jumped, or frames were missing
        weak = np.abs(zs) < 0.55
        jump = np.r_[False, np.abs(np.diff(u)) > math.radians(8)]
        gap = np.r_[False, np.diff(ok) > 8]
        cut = np.flatnonzero((weak | jump | gap) & ~np.r_[True, (weak | jump | gap)[:-1]])
        lab = np.searchsorted(cut, np.arange(len(ok)), side="right")
        seg_ok = n_seg + lab
        seg[idx] = np.interp(idx, ok, seg_ok).round().astype(int)
        starts.append(n_seg)
        n_seg = int(seg_ok.max()) + 1
    if closures is None or len(closures) == 0 or n_seg <= 1:
        return c
    ca, cb = closures[:, 0].astype(int), closures[:, 1].astype(int)
    sa, sb = seg[ca], seg[cb]
    kq = np.round((c[ca] - c[cb]) / QUARTER).astype(int)           # quarter turns to add to b's stretch, relative to a
    good = np.abs(c[ca] - c[cb] - kq * QUARTER) < math.radians(15)
    from collections import Counter, defaultdict
    votes = defaultdict(Counter)
    for x, y, q, g in zip(sa, sb, kq, good):
        if g and x != y:
            votes[(x, y)][q] += 1
            votes[(y, x)][-q] += 1
    # grow from the fixed stretches, always along the best-supported link (maximum spanning tree with offsets)
    off = {s: 0 for s in starts}
    import heapq
    heap = []
    for s in starts:
        for (x, y), cnt in votes.items():
            if x == s:
                q, m = cnt.most_common(1)[0]
                heapq.heappush(heap, (-m, x, y, q))
    while heap:
        m, x, y, q = heapq.heappop(heap)
        if y in off:
            continue
        off[y] = off[x] + q
        for (x2, y2), cnt in votes.items():
            if x2 == y and y2 not in off:
                q2, m2 = cnt.most_common(1)[0]
                heapq.heappush(heap, (-m2, x2, y2, q2))
    fixed = 0
    for s, k_ in off.items():
        if k_:
            c[seg == s] += k_ * QUARTER
            fixed += int(np.sum(seg == s))
    log(f"grid map: headings: {n_seg} stretches, {len(off)} tied together by loop closures, "
        f"{fixed} frames turned by whole quarter turns")
    return c


# ------------------------------------------------------------------------------------------------ 3. positions
def solve_positions(Q, c, bounds, closures, sig_step=0.02, sig_link=0.08, m_per_ls=0.15, log=print):
    """Robust linear least squares for (x, y) with the corrected headings H = Q.heading + c."""
    import slam_map_v1 as M
    n = len(Q)
    H = Q[:, 2] + c
    q = M._Eqs()
    i0 = np.concatenate([np.arange(s0, e0 - 1) for s0, e0 in bounds])
    i1 = i0 + 1
    d = Q[i1, :2] - Q[i0, :2]
    cc, ss = np.cos(c[i0]), np.sin(c[i0])
    dx, dy = cc * d[:, 0] - ss * d[:, 1], ss * d[:, 0] + cc * d[:, 1]
    sig = sig_step + 0.1 * np.hypot(dx, dy)
    q.add([(i1, 1.0), (i0, -1.0)], dx, sig)
    q.add([(n + i1, 1.0), (n + i0, -1.0)], dy, sig)
    firsts = np.array([s0 for s0, _ in bounds])
    p0 = Q[firsts, :2]
    c0 = c[firsts]
    q.add([(firsts, 1.0)], np.cos(c0) * p0[:, 0] - np.sin(c0) * p0[:, 1], 0.01)
    q.add([(n + firsts, 1.0)], np.sin(c0) * p0[:, 0] + np.cos(c0) * p0[:, 1], 0.01)
    if len(closures):
        a, b = closures[:, 0].astype(int), closures[:, 1].astype(int)
        fwd = m_per_ls * closures[:, 4]
        q.add([(b, 1.0), (a, -1.0)], fwd * np.cos(H[a]), sig_link)
        q.add([(n + b, 1.0), (n + a, -1.0)], fwd * np.sin(H[a]), sig_link)
    x, r = q.solve(2 * n)
    return np.stack([x[:n], x[n:], H], 1), r


# ------------------------------------------------------------------------------------------------ 3b. lock onto the grid
def wall_lines(P, segs, owner):
    """Every straight wall piece relative to its frame, in grid axes: (frame, is_vertical (N-S), offset of its line
    from the frame along x (vertical) or y (horizontal), length, weight, along-start, along-end)."""
    h = P[owner, 2]
    f = np.stack([np.cos(h), np.sin(h)], 1)
    r = np.stack([np.sin(h), -np.cos(h)], 1)
    A = segs[:, 1:2] * f + segs[:, 0:1] * r
    B = segs[:, 3:4] * f + segs[:, 2:3] * r
    v = B - A
    vert = np.abs(v[:, 1]) > np.abs(v[:, 0])
    off = np.where(vert, (A[:, 0] + B[:, 0]) / 2, (A[:, 1] + B[:, 1]) / 2)
    a0 = np.where(vert, np.minimum(A[:, 1], B[:, 1]), np.minimum(A[:, 0], B[:, 0]))
    a1 = np.where(vert, np.maximum(A[:, 1], B[:, 1]), np.maximum(A[:, 0], B[:, 0]))
    return vert, off, np.hypot(v[:, 0], v[:, 1]), segs[:, 4], a0, a1


def hallway_width(P, segs, owner):
    """The most common distance between two parallel walls seen in the same picture = the grid line spacing."""
    vert, off, L, _, _, _ = wall_lines(P, segs, owner)
    keep = L > 0.08
    d = []
    key = owner[keep] * 2 + vert[keep]
    o = off[keep]
    order = np.argsort(key, kind="stable")
    key, o = key[order], o[order]
    cuts = np.flatnonzero(np.diff(key)) + 1
    for g in np.split(o, cuts):
        if len(g) > 1:
            dd = np.abs(g[:, None] - g[None, :])[np.triu_indices(len(g), 1)]
            d.append(dd)
    d = np.concatenate(d) if d else np.zeros(0)
    hist, edges = np.histogram(d, bins=120, range=(0.1, 1.3))
    peak = edges[np.argmax(hist)] + 0.005
    near = d[np.abs(d - peak) < 0.04]
    return float(np.median(near)) if len(near) else 0.39


def grid_offsets(P, vert, off, wgt, keep, Lw, owner=None):
    """Where the grid lines sit (x and y offset, mod the line spacing): circular mean of all wall coordinates."""
    out = []
    own = _OWNER[0]
    for axis, sel in ((0, keep & vert), (1, keep & ~vert)):
        coord = P[own[sel], axis] + off[sel]
        z = np.sum(wgt[sel] * np.exp(2j * np.pi * coord / Lw))
        out.append(float(np.angle(z) / (2 * np.pi) * Lw))
    return out


_OWNER = [None]


def lock_to_grid(Q, c, bounds, closures, segs, owner, k0, Lw, iters=6, log=print, m_per_ls=0.15, P_init=None, walls=None,
                 offsets=(0.0, 0.0), freeze_lines=False, sig0=0.06):
    """Positions in true metres: every drive's SLAM steps (turned by the heading correction, scaled by that drive's
    unknown step scale), the spawn, loop closures, and every wall piece pulled onto a grid line (which line: the
    nearest one for the current estimate, decided again every round). Returns poses (n, 3), offsets (ox, oy)."""
    import slam_map_v1 as M
    n = len(Q)
    _OWNER[0] = owner
    H = Q[:, 2] + c
    nd = len(bounds)
    drive = np.zeros(n, int)
    for d, (s0, e0) in enumerate(bounds):
        drive[s0:e0] = d
    i0 = np.concatenate([np.arange(s0, e0 - 1) for s0, e0 in bounds])
    i1 = i0 + 1
    d = Q[i1, :2] - Q[i0, :2]
    cc, ss = np.cos(c[i0]), np.sin(c[i0])
    step = np.stack([cc * d[:, 0] - ss * d[:, 1], ss * d[:, 0] + cc * d[:, 1]], 1)
    firsts = np.array([s0 for s0, _ in bounds])
    P = np.zeros((n, 3))
    P[:, 2] = H
    if P_init is not None:
        P[:, :2] = P_init[:, :2]
    else:
        for s0, e0 in bounds:                               # start: dead reckoning with the measured scale
            P[s0, :2] = 0.0
            P[s0 + 1:e0, :2] = np.cumsum(step[(i0 >= s0) & (i0 < e0 - 1)] * k0, 0)
    vert, off, L, wgt, a0, a1 = wall_lines(P, segs, owner)
    keep = L > 0.06
    ox, oy = offsets
    if offsets is None or P_init is not None and walls is None:
        ox, oy = grid_offsets(P, vert, off, wgt, keep, Lw)
    k = np.full(nd, k0)
    if len(closures):
        ca, cb = closures[:, 0].astype(int), closures[:, 1].astype(int)
        cf = m_per_ls * k0 * closures[:, 4]
    frozen = {}
    for it in range(iters):
        sig_wall = max(0.012, sig0 / (it + 1))
        for axis in (0, 1):
            q = M._Eqs()
            X = 0                                           # unknowns: n coordinates, then offset, then nd scales
            OFF, KS = n, n + 1
            q.add([(i1, 1.0), (i0, -1.0), (KS + drive[i0], -step[:, axis])], np.zeros(len(i0)),
                  0.003 + 0.15 * k0 * np.abs(step[:, axis]))
            q.add([(firsts, 1.0)], np.zeros(len(firsts)), 0.005)
            if len(closures):
                q.add([(cb, 1.0), (ca, -1.0)], cf * (np.cos(H[ca]) if axis == 0 else np.sin(H[ca])), 0.03)
            sel = keep & (vert if axis == 0 else ~vert)
            fi, of = owner[sel], off[sel]
            o_cur = ox if axis == 0 else oy
            g = (P[fi, axis] + of - o_cur) / Lw
            m = np.round(g)
            if freeze_lines:                                # keep each piece on the line it was nearest at the start
                key_ = (axis, it > 0)
                if it == 0:
                    frozen[axis] = m
                m = frozen[axis]
            ww = np.clip(wgt[sel], 0.05, 4)
            if walls is not None:                           # prefer the nearest line that HAS a wall there
                V_, H_, lat_ = walls
                along = (P[fi, 1 - axis] + (a0[sel] + a1[sel]) / 2 - (lat_.oy if axis == 0 else lat_.ox)) / Lw
                e = np.clip(np.floor(along).astype(int), 0, lat_.N - 1)
                base = (lat_.ox if axis == 0 else lat_.oy)
                g2 = (P[fi, axis] + of - base) / Lw
                A_ = V_ if axis == 0 else H_
                best = np.full(len(fi), np.nan)
                for dm in (0, -1, 1):
                    li = np.round(g2).astype(int) + dm
                    okl = (li >= 0) & (li <= lat_.N)
                    has = np.zeros(len(fi), bool)
                    has[okl] = A_[li[okl], e[okl]]
                    better = has & (np.isnan(best) | (np.abs(g2 - li) < np.abs(g2 - best)))
                    best[better] = li[better]
                found = np.isfinite(best) & (np.abs(g2 - best) < 0.75)
                m = np.where(found, best + (base - o_cur) / Lw, m)
                ww = np.where(found, ww, ww * 0.2)
            q.add([(fi, 1.0), (np.full(len(fi), OFF), -1.0)], m * Lw - of, sig_wall / np.sqrt(ww))
            q.add([(KS + np.arange(nd), 1.0)], np.full(nd, k0), 0.05 * k0)      # scale prior
            x, r = q.solve(n + 1 + nd)
            P[:, axis] = x[:n]
            if axis == 0:
                ox = float(x[OFF])
            else:
                oy = float(x[OFF])
            k = x[KS:]
            nw = len(fi)
            res_w = np.abs(P[fi, axis] + of - (x[OFF] + m * Lw))
        log(f"grid map: round {it + 1}/{iters}: step scale {np.round(k / k0, 3)}, walls within 3 cm of a line "
            f"{np.mean(res_w < 0.03) * 100:.0f}%")
    return P, (ox, oy)


# ------------------------------------------------------------------------------------------------ 4. wall grid
class Lattice:
    """Grid lines x = ox + i * s, y = oy + j * s for i, j in 0..N. Vertical edge (i, j): on line x_i between y_j and
    y_j+1; horizontal edge (i, j): on line y_j between x_i and x_i+1."""

    def __init__(self, s, ox, oy, N):
        self.s, self.ox, self.oy, self.N = float(s), float(ox), float(oy), int(N)

    def gx(self, x):
        return (np.asarray(x) - self.ox) / self.s

    def gy(self, y):
        return (np.asarray(y) - self.oy) / self.s


def _add_cover(V, line, a0, a1, w):
    """Spread weight w over the edges [a0, a1] (grid units along the line) covers on line `line`."""
    N = V.shape[0] - 1
    for li, u0, u1, ww in zip(line, a0, a1, w):
        if not (0 <= li <= N):
            continue
        for e in range(max(0, int(math.floor(u0))), min(N, int(math.ceil(u1)))):
            cover = min(u1, e + 1) - max(u0, e)
            if cover > 0.15:
                V[li, e] += ww * cover


def vote_edges(P, segs, owner, lat: Lattice, snap_tol=0.3):
    """Wall votes (pieces on the edge) and free votes (a drive crossed it / the camera saw through it), per edge.
    Arrays [line, edge]: vertical edges Vw/Vf (line = x index), horizontal Hw/Hf (line = y index)."""
    N = lat.N
    Vw, Vf, Hw, Hf = (np.zeros((N + 1, N)) for _ in range(4))
    vert, off, L, wgt, a0, a1 = wall_lines(P, segs, owner)
    keep = L > 0.06
    for is_v, Wv in ((True, Vw), (False, Hw)):
        sel = keep & (vert == is_v)
        fi = owner[sel]
        if is_v:
            pos = lat.gx(P[fi, 0] + off[sel]); base = lat.gy(P[fi, 1])
        else:
            pos = lat.gy(P[fi, 1] + off[sel]); base = lat.gx(P[fi, 0])
        li = np.round(pos)
        ok = np.abs(pos - li) < snap_tol
        u0 = base + a0[sel] / lat.s
        u1 = base + a1[sel] / lat.s
        _add_cover(Wv, li[ok].astype(int), u0[ok], u1[ok], wgt[sel][ok])
    # free: the camera's rays to every wall piece (points along it) and the drives' own steps
    h = P[owner, 2]
    f = np.stack([np.cos(h), np.sin(h)], 1)
    r = np.stack([np.sin(h), -np.cos(h)], 1)
    starts, ends, hits = [], [], []
    for t in (0.1, 0.3, 0.5, 0.7, 0.9):
        x = segs[:, 0] * (1 - t) + segs[:, 2] * t
        z = segs[:, 1] * (1 - t) + segs[:, 3] * t
        d = np.hypot(x, z)
        shrink = np.clip((d - 0.04) / np.maximum(d, 1e-6), 0, 1)                     # stop 4 cm before the wall
        tgt = P[owner, :2] + (z * shrink)[:, None] * f + (x * shrink)[:, None] * r
        starts.append(P[owner, :2]); ends.append(tgt)
        hits.append(P[owner, :2] + z[:, None] * f + x[:, None] * r)
    for s0, e0 in [(P[:-1, :2], P[1:, :2])]:
        starts.append(s0); ends.append(e0)
    A = np.concatenate(starts); B = np.concatenate(ends)
    ax, ay, bx, by = lat.gx(A[:, 0]), lat.gy(A[:, 1]), lat.gx(B[:, 0]), lat.gy(B[:, 1])
    for (p0, p1, q0, q1, F) in ((ax, bx, ay, by, Vf), (ay, by, ax, bx, Hf)):
        lo, hi = np.minimum(p0, p1), np.maximum(p0, p1)
        k0, k1 = np.ceil(lo).astype(int), np.floor(hi).astype(int)
        for kk in range(0, 3):                                   # at most a few lines crossed per ray
            k = k0 + kk
            m = (k <= k1) & (hi - lo > 1e-9) & (hi - lo < 4)
            if not m.any():
                continue
            t = (k[m] - p0[m]) / (p1[m] - p0[m])
            q = q0[m] + t * (q1[m] - q0[m])
            e = np.floor(q).astype(int)
            good = (k[m] >= 0) & (k[m] <= N) & (e >= 0) & (e < N)
            np.add.at(F, (k[m][good], e[good]), 1.0)
    # ray hits: where each ray stopped, on the nearest edge of the nearest line of the piece's direction
    Vh, Hh_ = np.zeros_like(Vw), np.zeros_like(Hw)
    Hp = np.concatenate(hits)
    vv = np.tile(vert & keep, 5)
    for is_v, Hit in ((True, Vh), (False, Hh_)):
        m = vv if is_v else (np.tile(~vert & keep, 5))
        if is_v:
            li = np.round(lat.gx(Hp[m, 0])); e = np.floor(lat.gy(Hp[m, 1])); d = np.abs(lat.gx(Hp[m, 0]) - li)
        else:
            li = np.round(lat.gy(Hp[m, 1])); e = np.floor(lat.gx(Hp[m, 0])); d = np.abs(lat.gy(Hp[m, 1]) - li)
        g = (d < 0.3) & (li >= 0) & (li <= N) & (e >= 0) & (e < N)
        np.add.at(Hit, (li[g].astype(int), e[g].astype(int)), 1.0)
    return Vw, Vf, Hw, Hf, Vh, Hh_


def decide_walls(Vw, Vf, Hw, Hf, min_wall=0.6, free_ratio=0.35):
    """A wall where the wall votes are strong and hardly anything was seen or driven through it."""
    V = (Vw > min_wall) & (Vf < free_ratio * Vw + 1.5)
    Hh = (Hw > min_wall) & (Hf < free_ratio * Hw + 1.5)
    N = V.shape[1]
    V[0, :] = V[N, :] = True                                      # the square border
    Hh[0, :] = Hh[N, :] = True
    return V, Hh


def prune_floating(V, Hh, Vw, Hw, keep_vote=6.0):
    """Walls in a maze hang together and reach the border. A wall group that touches neither the border nor any other
    wall and has little evidence is noise: removed."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    N = V.shape[1]
    node = lambda i, j: i * (N + 1) + j                           # noqa: E731  lattice corner (x i, y j)
    ui, uj = np.nonzero(V)
    hi, hj = np.nonzero(Hh)
    a = np.concatenate([node(ui, uj), node(hj, hi)])            # Hh is [y line, x edge]
    b = np.concatenate([node(ui, uj + 1), node(hj + 1, hi)])
    M_ = (N + 1) ** 2
    G_ = coo_matrix((np.ones(len(a)), (a, b)), shape=(M_, M_))
    _, lab = connected_components(G_, directed=False)
    border = set(lab[[node(0, 0)]])
    ev = np.zeros(lab.max() + 1)
    np.add.at(ev, lab[a[:len(ui)]], Vw[ui, uj])
    np.add.at(ev, lab[a[len(ui):]], Hw[hi, hj])
    drop = np.array([l not in border and ev[l] < keep_vote for l in range(len(ev))])
    V2, H2 = V.copy(), Hh.copy()
    V2[ui, uj] &= ~drop[lab[a[:len(ui)]]]
    H2[hi, hj] &= ~drop[lab[a[len(ui):]]]
    return V2, H2


def measure_scale(Q, segs, owner, frames) -> float:
    """True metres per SLAM metre: how fast the wall straight ahead gets closer on FORWARD frames, against the SLAM
    step (on the server maze the SLAM steps were 4.7x too long; the wall geometry is calibrated on the simulator)."""
    n = len(Q)
    front = np.full(n, np.nan)
    x0, z0, x1, z1 = segs[:, 0], segs[:, 1], segs[:, 2], segs[:, 3]
    cross = (np.minimum(x0, x1) < 0) & (np.maximum(x0, x1) > 0) & (np.abs(z1 - z0) < 0.3 * np.abs(x1 - x0))
    z = z0 + (z1 - z0) * (0 - x0) / np.where(np.abs(x1 - x0) > 1e-9, x1 - x0, 1e-9)
    order = np.argsort(-z)
    for i, zz in zip(owner[order][cross[order]], z[order][cross[order]]):
        front[i] = zz                                         # nearest wins (written last)
    acts = np.array([f.action == "FORWARD" for f in frames])
    traj = np.array([f.trajectory for f in frames])
    i = np.arange(n - 1)
    ok = acts[i + 1] & (traj[i] == traj[i + 1]) & np.isfinite(front[i]) & np.isfinite(front[i + 1])
    dz = front[i[ok]] - front[i[ok] + 1]
    dq = np.hypot(*(Q[i[ok] + 1, :2] - Q[i[ok], :2]).T)
    g = (dz > 0) & (dz < 0.5) & (dq > 1e-4)
    if g.sum() < 50:
        return 1.0
    return float(np.median(dz[g]) / np.median(dq[g]))


def decide(Vh, Vf, Hh, Hf, min_seen=6, ratio=0.5):
    """Wall where most camera rays that reached the edge stopped on it."""
    out = []
    for h, f in ((Vh, Vf), (Hh, Hf)):
        seen = h + f
        out.append((seen >= min_seen) & (h > ratio * np.maximum(seen, 1e-9)))
    return out


def fill_gaps(V, H, Vh, Vf, Hh, Hf, unseen=6, rounds=2):
    """Walls run from junction to junction: an edge nobody saw, between two walls on the same line, is a wall."""
    V, H = V.copy(), H.copy()
    for _ in range(rounds):
        for A, h, f in ((V, Vh, Vf), (H, Hh, Hf)):
            seen = h + f
            nb = np.zeros_like(A)
            nb[:, 1:-1] = A[:, :-2] & A[:, 2:]
            A |= nb & (seen < unseen)
    return V, H


class GridMap:
    """The result: poses P (n, 3) in true metres on the grid, the lattice and the wall edges."""

    def __init__(self, P, lat: Lattice, V, H, info: dict):
        self.P, self.lat, self.V, self.H, self.info = P, lat, V, H, info

    def save(self, path: Path):
        np.savez_compressed(path, P=self.P, V=self.V, H=self.H,
                            lat=np.array([self.lat.s, self.lat.ox, self.lat.oy, self.lat.N]),
                            info=json.dumps(self.info))

    @classmethod
    def load(cls, path: Path):
        z = np.load(path)
        s, ox, oy, N = z["lat"]
        return cls(z["P"], Lattice(s, ox, oy, int(N)), z["V"], z["H"], json.loads(str(z["info"])))

    def segments(self):
        """All wall edges as world segments (k, 2, 2)."""
        L, out = self.lat, []
        for i, j in zip(*np.nonzero(self.V)):
            x = L.ox + i * L.s
            out.append(((x, L.oy + j * L.s), (x, L.oy + (j + 1) * L.s)))
        for j, i in zip(*np.nonzero(self.H)):
            y = L.oy + j * L.s
            out.append(((L.ox + i * L.s, y), (L.ox + (i + 1) * L.s, y)))
        return np.array(out, float).reshape(-1, 2, 2)

    def render(self, size=900, goal=None, candidates=None, route=None, title=""):
        """The whole maze, north up: walls (white), where the drives went (grey), spawn (green), goal (red),
        numbered goal candidates (yellow), an optional route (green line)."""
        L = self.lat
        pad, top = 30, 46
        sc = (size - 2 * pad) / (L.N * L.s)
        img = np.full((size + top, size, 3), 26, np.uint8)
        X = lambda x: int(round(pad + (x - L.ox) * sc))                       # noqa: E731
        Y = lambda y: int(round(top + pad + (L.oy + L.N * L.s - y) * sc))     # noqa: E731
        for i in range(L.N):                                                  # faint cell grid
            for j in range(L.N):
                cv2.rectangle(img, (X(L.ox + i * L.s) + 1, Y(L.oy + (j + 1) * L.s) + 1),
                              (X(L.ox + (i + 1) * L.s) - 1, Y(L.oy + j * L.s) - 1), (34, 34, 34), -1)
        for p in self.P[::3]:
            cv2.circle(img, (X(p[0]), Y(p[1])), 2, (75, 75, 75), -1)
        if route is not None and len(route) > 1:
            pts = np.array([[X(p[0]), Y(p[1])] for p in route], np.int32)
            cv2.polylines(img, [pts], False, (90, 210, 90), 3, cv2.LINE_AA)
        for (a, b) in self.segments():
            cv2.line(img, (X(a[0]), Y(a[1])), (X(b[0]), Y(b[1])), (235, 235, 235), 3, cv2.LINE_AA)
        cv2.circle(img, (X(0.0), Y(0.0)), 8, (80, 200, 80), -1, cv2.LINE_AA)
        cv2.putText(img, "start", (X(0.0) + 10, Y(0.0) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 200, 80), 1, cv2.LINE_AA)
        for k, xy in enumerate(candidates or []):
            if xy is None:
                continue
            cv2.circle(img, (X(xy[0]), Y(xy[1])), 11, (40, 200, 230), 2, cv2.LINE_AA)
            cv2.putText(img, str(k + 1), (X(xy[0]) - 5, Y(xy[1]) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 200, 230), 2, cv2.LINE_AA)
        if goal is not None:
            cv2.circle(img, (X(goal[0]), Y(goal[1])), 9, (60, 60, 235), -1, cv2.LINE_AA)
            cv2.putText(img, "goal", (X(goal[0]) + 11, Y(goal[1]) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 60, 235), 2, cv2.LINE_AA)
        cv2.putText(img, title or "grid map", (pad, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 1, cv2.LINE_AA)
        cv2.putText(img, "N", (size - 26, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (160, 160, 160), 2, cv2.LINE_AA)
        bar = int(L.s * sc)
        cv2.line(img, (pad, size + top - 10), (pad + bar, size + top - 10), (160, 160, 160), 2)
        cv2.putText(img, f"1 hallway = {L.s:.2f} m", (pad + bar + 6, size + top - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (160, 160, 160), 1, cv2.LINE_AA)
        return img


def _window(P, Vh, Vf, Hh, Hf, N, lat_big: Lattice, min_inside=0.99):
    """Where the N x N square sits on the big lattice: it must hold (nearly) all poses, and among those, the one whose
    border lies on the most strongly seen walls."""
    gx, gy = lat_big.gx(P[:, 0]), lat_big.gy(P[:, 1])
    Mx, My = Vh.shape[0] - 1, Hh.shape[0] - 1
    pv = Vh / np.maximum(Vh + Vf, 1)
    ph = Hh / np.maximum(Hh + Hf, 1)
    best = None
    for i0 in range(0, max(1, Mx - N + 1)):
        for j0 in range(0, max(1, My - N + 1)):
            inside = np.mean((gx >= i0) & (gx <= i0 + N) & (gy >= j0) & (gy <= j0 + N))
            if inside < min_inside:
                continue
            border = (pv[i0, j0:j0 + N].sum() + pv[min(i0 + N, Mx), j0:j0 + N].sum()
                      + ph[j0, i0:i0 + N].sum() + ph[min(j0 + N, My), i0:i0 + N].sum())
            sc = (inside, border)
            if best is None or sc > best[0]:
                best = (sc, i0, j0)
    if best is None:                                           # maze bigger than N: centre it on the poses
        return int(round((gx.min() + gx.max() - N) / 2)), int(round((gy.min() + gy.max() - N) / 2))
    return best[1], best[2]


def build(frames, bounds, Q, closures, cache_dir: Path, n_cells: int = 20, rounds: int = 5, log=print) -> GridMap:
    """The whole pipeline (see the top of this file). Cached in cache_dir."""
    cache_dir = Path(cache_dir)
    Q = np.asarray(Q, float)
    closures = np.asarray(closures, float).reshape(-1, 5)
    key = hashlib.md5(f"{len(Q)}_{np.round(Q[::97], 3).tobytes().hex()[:400]}_{len(closures)}_{n_cells}_{rounds}_{INIT}_v9".encode()).hexdigest()[:10]
    path = cache_dir / f"grid_map_{key}.npz"
    if path.exists():
        try:
            gm = GridMap.load(path)
            log(f"grid map: loaded {path.name}")
            return gm
        except Exception:
            pass
    t0 = time.time()
    angle, segs, owner = frame_walls(frames, cache_dir, log)
    c = heading_correction(angle, Q, bounds, closures, log=log)
    k0 = measure_scale(Q, segs, owner, frames)
    P0 = np.zeros_like(Q)
    P0[:, 2] = Q[:, 2] + c
    Lw = hallway_width(P0, segs, owner)
    log(f"grid map: SLAM steps x {k0:.3f} = true metres, hallway width {Lw:.3f} m, maze {n_cells} x {n_cells} hallways")
    Qs = Q.copy()
    Qs[:, :2] *= k0                                          # SLAM steps in true metres
    P0, _ = solve_positions(Qs, c, bounds, closures, m_per_ls=0.15 * k0, log=None)
    if INIT == "plain":
        P, (ox, oy) = lock_to_grid(Q, c, bounds, closures, segs, owner, k0, Lw, iters=3, log=log, P_init=P0,
                                   freeze_lines=True)
    else:
        P, (ox, oy) = lock_to_grid(Q, c, bounds, closures, segs, owner, k0, Lw, iters=6, log=log)
    best, best_score, since = None, None, 0
    for rnd in range(rounds + 1):
        gx, gy = (P[:, 0] - ox) / Lw, (P[:, 1] - oy) / Lw
        bi, bj = int(np.floor(gx.min())) - 3, int(np.floor(gy.min())) - 3
        M = int(max(np.ceil(gx.max()) - bi, np.ceil(gy.max()) - bj)) + 3
        M = max(M, n_cells + 2)
        big = Lattice(Lw, ox + bi * Lw, oy + bj * Lw, M)
        Vw, Vf, Hw, Hf, Vh, Hh = vote_edges(P, segs, owner, big)
        i0, j0 = _window(P, Vh, Vf, Hh, Hf, n_cells, big)
        N = n_cells
        cut = lambda A, a, b: A[a:a + N + 1, b:b + N]          # noqa: E731
        pad_to = lambda A: np.pad(A, ((0, N + 1 - A.shape[0]), (0, N - A.shape[1])))   # noqa: E731
        Vh_, Vf_ = pad_to(cut(Vh, i0, j0)), pad_to(cut(Vf, i0, j0))
        Hh_, Hf_ = pad_to(cut(Hh, j0, i0)), pad_to(cut(Hf, j0, i0))
        lat = Lattice(Lw, big.ox + i0 * Lw, big.oy + j0 * Lw, N)
        V, H = decide(Vh_, Vf_, Hh_, Hf_)
        V, H = fill_gaps(V, H, Vh_, Vf_, Hh_, Hf_)
        V[0, :] = V[N, :] = True
        H[0, :] = H[N, :] = True
        V, H = prune_floating(V, H, Vh_, Hh_)
        gm = GridMap(P.copy(), lat, V, H, {})
        pl = plausibility(gm, bounds)
        hits_all = Vh_.sum() + Hh_.sum()
        pl["explained"] = round(float((Vh_[V].sum() + Hh_[H].sum()) / max(hits_all, 1)), 3)   # camera rays stopping on a wall edge
        score = pl["through_walls"] + 0.2 * pl["hugging_walls"] + pl["outside"] - 0.05 * pl["explained"]
        log(f"grid map: iteration {rnd + 1}: {int(V.sum() + H.sum())} wall edges, drive steps through a wall "
            f"{pl['through_walls'] * 100:.2f}%, positions on a wall {pl['hugging_walls'] * 100:.1f}%, "
            f"camera rays explained by walls {pl['explained'] * 100:.0f}%")
        if best is None or score < best_score:
            best, best_score, since = gm, score, 0
            best.info = dict(pl)
        else:
            since += 1
        if rnd == rounds or since >= 2:
            break
        P, (ox, oy) = lock_to_grid(Q, c, bounds, closures, segs, owner, k0, Lw, iters=3, log=log, P_init=P,
                                   walls=(V, H, lat), offsets=(ox, oy))
    gm = best
    gm.info.update({"scale": k0, "hallway": Lw, "cells": n_cells, "seconds": round(time.time() - t0, 1)})
    try:
        gm.save(path)
    except Exception as exc:
        log(f"grid map: could not cache: {exc}")
    log(f"grid map: built in {time.time() - t0:.0f}s")
    return gm


def plausibility(gm: GridMap, bounds) -> dict:
    """How believable the map is: share of drive steps that pass through a wall, share of poses hugging a wall
    (< 6 cm), share of poses outside the square."""
    L, P = gm.lat, gm.P
    gx, gy = L.gx(P[:, 0]), L.gy(P[:, 1])
    i0 = np.concatenate([np.arange(s0, e0 - 1) for s0, e0 in bounds])
    a, b = i0, i0 + 1
    through = 0
    for p0, p1, q0, q1, A in ((gx, gx, gy, gy, gm.V), (gy, gy, gx, gx, gm.H)):
        lo, hi = np.minimum(p0[a], p1[b]), np.maximum(p0[a], p1[b])
        k = np.ceil(lo).astype(int)
        m = (k <= np.floor(hi)) & (hi - lo > 1e-9)
        t = (k[m] - p0[a][m]) / (p1[b][m] - p0[a][m])
        q = np.floor(q0[a][m] + t * (q1[b][m] - q0[a][m])).astype(int)
        ok = (k[m] >= 0) & (k[m] <= L.N) & (q >= 0) & (q < L.N)
        through += int(A[k[m][ok], q[ok]].sum())
    segs = gm.segments()
    near = 0
    if len(segs):
        from scipy.spatial import cKDTree
        pts = np.concatenate([segs[:, 0] + (segs[:, 1] - segs[:, 0]) * t for t in np.linspace(0, 1, 9)])
        d, _ = cKDTree(pts).query(P[:, :2])
        near = float(np.mean(d < 0.06))
    inside = np.mean((gx >= 0) & (gx <= L.N) & (gy >= 0) & (gy <= L.N))
    return {"through_walls": round(through / len(a), 4), "hugging_walls": round(near, 3), "outside": round(1 - inside, 4)}


if __name__ == "__main__":
    import sys
    from vlad import load_frames
    data, cache = Path(sys.argv[1]), Path(sys.argv[2])
    n_cells = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    frames, bounds = load_frames(data)
    slam = sorted(cache.glob("slam_v1*_%d_*.json" % len(frames)), key=lambda p: p.stat().st_mtime)
    d = json.loads(slam[-1].read_text())
    gm = build(frames, bounds, d["poses"], d["closures"], cache, n_cells)
    out = Path("logs") / "grid_map.png"
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), gm.render(title=f"grid map: {cache.name}"))
    print("wrote", out)

