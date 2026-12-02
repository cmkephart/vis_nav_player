"""
Walls in a picture, for drawing them on the mini map.

The floor is two flat colours and every wall is a thin vertical panel standing on it, running north-south or
east-west. So in each image column the first non-floor pixel above the bottom is where a wall meets the floor; with the
camera's height and focal length that pixel is a point on the floor in front of the camera. Straight runs of those
points are wall pieces. (Measured on local maze 22 against the simulator's truth: the angle of the pieces gives the
heading to the maze grid within ~0.3 degrees; see source/gridmap_research/README.md.)

    pieces(img)            -> list of (k, 2) float arrays: wall pieces in camera floor coordinates (x right, z forward, metres)
    piece_angle(pcs)       -> angle of the walls in that frame (mod 90 degrees), or None
    to_world(pcs, x, y, h) -> the same pieces as world polylines for a camera at (x, y) facing h (radians, CCW)
"""

from __future__ import annotations

import math

import cv2
import numpy as np

FX, CX, CY = 92.0, 160.0, 120.0     # simulator camera at 320 x 240
CAM_H = 0.21                         # camera height above the floor (m), measured
FLOOR = np.array([[219, 181, 157], [232, 232, 232]], float)   # the two floor colours (BGR)
ZMAX = 1.2                           # walls further than this are too imprecise to draw


def boundary(img: np.ndarray) -> np.ndarray:
    """(u, v) of the floor/wall edge in every other column (BGR image)."""
    if img.shape[1] != 320:
        img = cv2.resize(img, (320, 240))
    d = np.min(np.linalg.norm(img[:, :, None, :].astype(np.float32) - FLOOR[None, None].astype(np.float32), axis=3), axis=2)
    floor = d < 18
    H, W = floor.shape
    pts = []
    for u in range(0, W, 2):
        col = floor[:, u]
        v = H - 1
        while v > CY + 2 and col[v]:
            v -= 1
        if v <= CY + 3 or v >= H - 2 or img[v, u].min() > 245:
            continue
        pts.append((u, v + 0.5))
    return np.array(pts, float).reshape(-1, 2)


def _split(d: np.ndarray, tol: float = 0.01):
    out, stack = [], [(0, len(d) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            out.append((a, b)); continue
        p, q = d[a], d[b]; v = q - p; L = float(np.hypot(*v))
        if L < 1e-9:
            out.append((a, b)); continue
        dist = np.abs((d[a:b + 1, 0] - p[0]) * v[1] - (d[a:b + 1, 1] - p[1]) * v[0]) / L
        k = int(np.argmax(dist))
        if dist[k] > tol:
            stack += [(a, a + k), (a + k, b)]
        else:
            out.append((a, b))
    return out


def pieces(img: np.ndarray, zmax: float = ZMAX) -> list:
    pts = boundary(img)
    if len(pts) < 6:
        return []
    z = FX * CAM_H / (pts[:, 1] - CY)
    g = np.stack([(pts[:, 0] - CX) * z / FX, z], 1)
    out, start = [], 0
    for i in range(1, len(pts) + 1):
        if i == len(pts) or pts[i, 0] - pts[i - 1, 0] > 4 or abs(pts[i, 1] - pts[i - 1, 1]) > 6:
            run = g[start:i]
            if len(run) >= 6:
                for a, b in _split(run):
                    if b - a + 1 < 6:
                        continue
                    seg = run[a:b + 1]
                    if np.hypot(*(seg[-1] - seg[0])) < 0.06 or np.min(np.hypot(seg[:, 0], seg[:, 1])) > zmax:
                        continue
                    out.append(seg.astype(np.float32))
            start = i
    return out


def piece_angle(pcs: list, zmax: float = 1.0):
    """Angle of the walls in the camera floor frame, mod 90 degrees (radians), or None. Camera heading relative to the
    maze grid is -angle (mod 90 degrees)."""
    ang, w = [], []
    for seg in pcs:
        rr = np.hypot(seg[:, 0], seg[:, 1])
        L = float(np.hypot(*(seg[-1] - seg[0])))
        if rr.min() > zmax or L < 0.08:
            continue
        X = seg - seg.mean(0)
        _, S, Vt = np.linalg.svd(X, full_matrices=False)
        if S[1] / math.sqrt(len(seg)) > 0.004:
            continue
        ang.append(math.atan2(Vt[0][1], Vt[0][0])); w.append(L ** 2 / (0.1 + rr.min()) ** 2)
    if not ang:
        return None
    a = np.array(ang) * 4; w = np.array(w)
    return math.atan2(np.sum(np.sin(a) * w), np.sum(np.cos(a) * w)) / 4


def snap_heading(h: float, pcs: list, tol: float = math.radians(30)) -> float:
    """h moved onto the nearest heading that makes this frame's walls run exactly N-S / E-W (if within tol)."""
    a = piece_angle(pcs)
    if a is None:
        return h
    base = -a
    k = round((h - base) / (math.pi / 2))
    h2 = base + k * math.pi / 2
    return h2 if abs(math.atan2(math.sin(h2 - h), math.cos(h2 - h))) < tol else h


def to_world(pcs: list, x: float, y: float, h: float) -> list:
    fwd = np.array([math.cos(h), math.sin(h)]); right = np.array([math.sin(h), -math.cos(h)])
    return [np.array([x, y]) + seg[:, 1:2] * fwd + seg[:, 0:1] * right for seg in pcs]
