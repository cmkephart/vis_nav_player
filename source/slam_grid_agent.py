"""
slam_final_agent.py (Louie's SLAM hints + goal picker + phase B) with the GRID MAP: the maze rebuilt as one square of
N-S / E-W walls on a grid (grid_map.py), shown on the big map / mini map and as a picture before the run.

    uv run python source/slam_grid_agent.py                    # challenge (41 x 41 maze = 20 x 20 hallways)
    uv run python source/slam_grid_agent.py --maze-size 31     # another maze size (grid cells per side, walls included)
    uv run python source/slam_grid_agent.py --local 22         # rehearse

How the grid map is made (once per maze, ~2 min, then cached in cache/<challenge>/grid_*.npz):
  1. the floor/wall edge in every recorded picture gives that frame's walls and their angle (mod 90 deg);
  2. the SLAM headings are turned so every frame's walls run exactly N-S / E-W (smoothed along each drive);
  3. positions re-solved: SLAM steps (rescaled to the walls' metres), the spawn, all loop closures, and every wall
     pulled onto a grid line; the line spacing is the hallway width (most common distance between parallel walls);
  4. every grid edge is a wall if most camera rays that reached it stopped there; the border is a square; short unseen
     gaps in a straight wall are filled; floating scraps are dropped; then positions are pulled onto the decided walls
     and it all repeats, keeping the most plausible map (fewest drive steps through a wall).
logs/grid_map.png opens at the start (with the goal and the numbered goal candidates) and is redrawn when you pick.

Everything else is slam_final_agent.py unchanged: route, hints, goal picker (1-5), N key, phase B, SPACE guard.
Only the map drawing changed: the walls on the big map / mini map are the grid walls (no slanted or stacked walls),
your live walls are snapped onto the grid lines, and the route and you are drawn in grid-map coordinates.
    GRID_VIEW_M=1.2   metres shown from you to the edge of the big map (env)
    --no-grid         back to the old wall drawing
"""

from __future__ import annotations

import json
import math
import os
import traceback
from pathlib import Path

import cv2
import numpy as np

import cli
import grid_map as GM
import slam_agent_v1 as S
import slam_final_agent as F
import tracking_agent_v1 as T
import wall_view_v1 as W
from slam_final_agent import SlamFinalAgent
from vis_nav_sdk import run

GRID_VIEW_M = float(os.environ.get("GRID_VIEW_M", 1.2))
LOGS = Path("logs")


class SlamGridAgent(SlamFinalAgent):
    def __init__(self, data_dir: Path, *, maze_size: int = 41, grid: bool = True, **kwargs) -> None:
        self.grid = None
        self._grid_opened = False
        super().__init__(data_dir, **kwargs)
        if not grid:
            return
        try:
            self._build_grid((maze_size - 1) // 2)
        except Exception:
            traceback.print_exc()
            print("grid map: not available, using the old map drawing", flush=True)
            self.grid = None

    # -- build
    def _build_grid(self, n_cells: int) -> None:
        n = len(self.frames)
        Q = self._slam_P
        if Q is None or len(Q) != n:
            print("grid map: no SLAM map to start from", flush=True)
            return
        found = sorted(self._cache_dir.glob(f"slam_v*_{n}_*.json"), key=lambda p: p.stat().st_mtime)
        closures = json.loads(found[-1].read_text()).get("closures", []) if found else []
        bounds, s0 = [], 0
        for i in range(1, n + 1):
            if i == n or self.frames[i].trajectory != self.frames[i - 1].trajectory:
                bounds.append((s0, i))
                s0 = i
        print("grid map: loading, or building it (first run on a maze: about 2 minutes) ...", flush=True)
        self.grid = GM.build(self.frames, bounds, Q, closures, self._cache_dir, n_cells)
        pl = self.grid.info
        print(f"grid map: {n_cells} x {n_cells} hallways of {self.grid.lat.s:.2f} m, "
              f"{int(self.grid.V.sum() + self.grid.H.sum())} wall edges, drive steps through a wall "
              f"{pl.get('through_walls', 0) * 100:.1f}%", flush=True)
        self._write_grid_picture(open_it=False)

    # -- the picture before the run
    def _write_grid_picture(self, open_it: bool = False) -> None:
        if self.grid is None:
            return
        try:
            P = self.grid.P
            goal = P[self.goal, :2] if self.goal is not None and 0 <= self.goal < len(P) else None
            cands = [P[int(c.node), :2] for c in self._picks] if self._picks else None
            title = "grid map -- red = goal" + (", yellow = goal candidates (tap 1-%d)" % len(cands) if cands else "")
            LOGS.mkdir(exist_ok=True)
            path = LOGS / "grid_map.png"
            cv2.imwrite(str(path), self.grid.render(goal=goal, candidates=cands, title=title))
            if open_it and self.open_picture and hasattr(os, "startfile"):
                os.startfile(str(path.resolve()))
        except Exception:
            traceback.print_exc()

    def setup(self, info) -> None:
        super().setup(info)
        targets = list(getattr(info, "targets", []) or [])
        real = bool(targets) and not any(F.GP.is_noise(t) for t in targets)
        if self.grid is not None and real:
            self._write_grid_picture(open_it=not self._grid_opened)
            self._grid_opened = True

    def _choose(self, i: int, save: bool = True) -> None:
        super()._choose(i, save)
        self._write_grid_picture(open_it=False)

    # -- map drawing on the grid map
    def _grid_heading(self, cur: int) -> float:
        P = self.grid.P
        th = float(P[cur, 2]) + self.align_dx / T.TURN_PX * S.TURN_RAD
        if self._follow and self._h_user is not None and self._slam_P is not None:
            th = float(self._h_user) + float(P[cur, 2] - self._slam_P[cur, 2])
        return th

    def _snapped_live(self, cur: int, th: float):
        """Your live walls as grid-aligned segments on the nearest grid line: [(a, b)], and the heading squared up."""
        if self._live is None or self.lost:
            return [], th
        live = GM.pieces(self._live)
        th = W.snap_heading(th, live)
        L = self.grid.lat
        x, y = float(self.grid.P[cur, 0]), float(self.grid.P[cur, 1])
        out = []
        for line in W.to_world(live, x, y, th):
            if len(line) < 2:
                continue
            d = line[-1] - line[0]
            if abs(d[0]) >= abs(d[1]):                           # E-W wall: on a y line
                g = L.gy(line[:, 1].mean())
                k = round(float(g))
                if abs(g - k) > 0.35:
                    continue
                yy = L.oy + k * L.s
                out.append(((line[:, 0].min(), yy), (line[:, 0].max(), yy)))
            else:                                                # N-S wall: on an x line
                g = L.gx(line[:, 0].mean())
                k = round(float(g))
                if abs(g - k) > 0.35:
                    continue
                xx = L.ox + k * L.s
                out.append(((xx, line[:, 1].min()), (xx, line[:, 1].max())))
        return out, th

    def _grid_walls_near(self, o, radius):
        segs = getattr(self, "_grid_segs", None)
        if segs is None:
            segs = self._grid_segs = self.grid.segments()
        mid = segs.mean(1)
        return segs[np.hypot(mid[:, 0] - o[0], mid[:, 1] - o[1]) < radius + self.grid.lat.s]

    def big_map(self, W_: int, H: int):
        if self.grid is None:
            return super().big_map(W_, H)
        Q = self.grid.P
        img = np.full((H, W_, 3), 24, np.uint8)
        side = min(H, W_ - 230)
        if self.current is None or len(Q) != len(self.database) or side < 80:
            cv2.putText(img, "map: waiting for a position fix", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160, 160, 160), 1, cv2.LINE_AA)
            return img
        cx, cy = side // 2, H // 2
        scale = (side / 2 - 10) / GRID_VIEW_M
        cur = int(self.current)
        o = Q[cur, :2]
        full = img
        img = np.full((H, side, 3), 24, np.uint8)               # the map part (nothing spills into the text column)

        def scr(P):
            d = np.asarray(P, float)[:, :2] - o
            return np.stack([cx + d[:, 0] * scale, cy - d[:, 1] * scale], 1)

        near = np.nonzero(np.hypot(Q[:, 0] - o[0], Q[:, 1] - o[1]) < GRID_VIEW_M * 1.5)[0]
        for x, y in scr(Q[near]).astype(int):
            if 0 <= x < side and 0 <= y < H:
                cv2.circle(img, (int(x), int(y)), 2, (48, 48, 48), -1)
        th = self._grid_heading(cur)
        try:
            for a, b in self._grid_walls_near(o, GRID_VIEW_M * 1.6):
                p = scr(np.array([a, b])).astype(int)
                cv2.line(img, tuple(map(int, p[0])), tuple(map(int, p[1])), (170, 170, 170), 3, cv2.LINE_AA)
            live, th = self._snapped_live(cur, th)
            for a, b in live:
                p = scr(np.array([a, b])).astype(int)
                cv2.line(img, tuple(map(int, p[0])), tuple(map(int, p[1])), (255, 255, 255), 4, cv2.LINE_AA)
        except Exception as exc:
            if not getattr(self, "_grid_warned", False):
                print("grid walls skipped:", exc)
                self._grid_warned = True
        if self.path and len(self.path) >= 2 and not self.lost:
            rp = scr(Q[self.path[:200]]).astype(int)
            for i in range(len(rp) - 1, 0, -1):
                t = 1.0 - min(1.0, i / 60.0)
                col = (int(60 + 50 * t), int(120 + 115 * t), int(60 + 50 * t))
                cv2.line(img, tuple(map(int, rp[i - 1])), tuple(map(int, rp[i])), col, 6 if i < 25 else 3, cv2.LINE_AA)
        if self.goal is not None and 0 <= self.goal < len(Q):
            g = scr(Q[[self.goal]])[0]
            if 0 <= g[0] < side and 0 <= g[1] < H:
                cv2.circle(img, (int(g[0]), int(g[1])), 9, (60, 60, 235), -1, cv2.LINE_AA)
            else:
                v = g - np.array([cx, cy])
                v = v / (np.linalg.norm(v) + 1e-9)
                cv2.arrowedLine(img, tuple((np.array([cx, cy]) + v * (side / 2 - 40)).astype(int)),
                                tuple((np.array([cx, cy]) + v * (side / 2 - 8)).astype(int)), (60, 60, 235), 4,
                                cv2.LINE_AA, tipLength=0.5)
        f = np.array([math.cos(th), -math.sin(th)])
        lv = np.array([-f[1], f[0]])
        tip, base = np.array([cx, cy]) + f * 16, np.array([cx, cy]) - f * 10
        tri = np.array([tip, base + lv * 10, base - lv * 10], np.int32)
        cv2.fillPoly(img, [tri], (255, 255, 255) if not self.lost else (80, 80, 230), cv2.LINE_AA)
        cv2.putText(img, "N", (side - 22, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 2, cv2.LINE_AA)
        bar = int(self.grid.lat.s * scale)
        cv2.line(img, (10, H - 12), (10 + bar, H - 12), (160, 160, 160), 2)
        cv2.putText(img, "1 hallway", (14 + bar, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 160, 160), 1, cv2.LINE_AA)
        cv2.rectangle(img, (0, 0), (side - 1, H - 1), (70, 70, 70), 1)
        full[:, :side] = img
        self._text_column(full, side, H)
        return full

    def _text_column(self, img, side: int, H: int) -> None:
        """Right side of the big map: steps to the goal and the next move (same as slam_agent_v1)."""
        x0 = side + 16
        steps, metres = self._steps_to_goal()
        if self.lost:
            big, col = "LOST", (80, 80, 230)
        elif self._wrong:
            big, col = "WRONG WAY", (80, 80, 230)
        else:
            big, col = f"{steps} steps", (120, 235, 120)
        cv2.putText(img, "to the goal on this route:", (x0, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (170, 170, 170), 1, cv2.LINE_AA)
        cv2.putText(img, big, (x0, 68), cv2.FONT_HERSHEY_SIMPLEX, 1.1, col, 2, cv2.LINE_AA)
        if not self.lost and self._wrong:
            cv2.putText(img, f"({steps} steps from here)", (x0, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        hint = self._hint() or ""
        y = 132
        cv2.putText(img, "next:", (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (170, 170, 170), 1, cv2.LINE_AA)
        line = ""
        for w_ in hint.split():
            if line and len(line) + len(w_) + 1 > 26:
                y += 22
                if y > H - 40:
                    line = ""
                    break
                cv2.putText(img, line, (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 235, 235), 1, cv2.LINE_AA)
                line = w_
            else:
                line = (line + " " + w_).strip()
        if line and y + 22 <= H - 22:
            cv2.putText(img, line, (x0, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 235, 235), 1, cv2.LINE_AA)
        cv2.putText(img, "grid map: white = walls, green = route", (x0, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (140, 140, 140), 1, cv2.LINE_AA)

    def _minimap_tile(self):
        """The small mini map tile (when the big map has no room): same grid map, turned so you face up."""
        if self.grid is None:
            return super()._minimap_tile()
        Q = self.grid.P
        if self.current is None or len(Q) != len(self.database):
            return None
        Wt, Ht, cx, cy = 320, 240, 160, 170
        scale = (cy - 12) / GRID_VIEW_M
        img = np.full((Ht, Wt, 3), 22, np.uint8)
        cur = int(self.current)
        th = self._grid_heading(cur)
        live, th = self._snapped_live(cur, th)
        view = round(th / (math.pi / 2)) * (math.pi / 2)        # the map turns only in quarter turns: walls stay N-S / E-W
        c, s_ = math.cos(view), math.sin(view)
        o = Q[cur, :2]

        def scr(P):
            d = np.asarray(P, float)[:, :2] - o
            fwd = d[:, 0] * c + d[:, 1] * s_
            left = -d[:, 0] * s_ + d[:, 1] * c
            return np.stack([cx - left * scale, cy - fwd * scale], 1)

        for a, b in self._grid_walls_near(o, GRID_VIEW_M * 1.6):
            p = scr(np.array([a, b])).astype(int)
            cv2.line(img, tuple(map(int, p[0])), tuple(map(int, p[1])), (170, 170, 170), 3, cv2.LINE_AA)
        for a, b in live:
            p = scr(np.array([a, b])).astype(int)
            cv2.line(img, tuple(map(int, p[0])), tuple(map(int, p[1])), (255, 255, 255), 4, cv2.LINE_AA)
        route = list(self.path[:160]) if self.path else []
        if len(route) >= 2 and not self.lost:
            rp = scr(Q[route]).astype(int)
            for i in range(len(rp) - 1, 0, -1):
                t = 1.0 - min(1.0, i / 60.0)
                col = (int(60 + 50 * t), int(120 + 110 * t), int(60 + 50 * t))
                cv2.line(img, tuple(map(int, rp[i - 1])), tuple(map(int, rp[i])), col, 5 if i < 25 else 3, cv2.LINE_AA)
        if self.goal is not None and 0 <= self.goal < len(Q):
            g = scr(Q[[self.goal]])[0]
            if 0 <= g[0] < Wt and 0 <= g[1] < Ht:
                cv2.circle(img, (int(g[0]), int(g[1])), 8, (60, 60, 235), -1, cv2.LINE_AA)
        r = th - view                                           # your arrow: the rest of the turn (CCW = left)
        f = np.array([-math.sin(r), -math.cos(r)])
        lv = np.array([-f[1], f[0]])
        tip, base = np.array([cx, cy]) + f * 12, np.array([cx, cy]) - f * 8
        tri = np.array([tip, base + lv * 8, base - lv * 8], np.int32)
        cv2.fillPoly(img, [tri], (255, 255, 255) if not self.lost else (80, 80, 230), cv2.LINE_AA)
        label = "lost -- route hidden" if self.lost else ("WRONG WAY -- back to the green line" if self._wrong else "follow the green line")
        return img, f"grid map · {label}", S._TILE["lost" if (self.lost or self._wrong) else "ok"]


if __name__ == "__main__":
    parser = cli.parser(__doc__)
    parser.add_argument("--data", help="exploration data directory (default: download)")
    parser.add_argument("--subsample", type=int, default=1, help="keep every Nth frame")
    parser.add_argument("--n-clusters", type=int, default=128, help="VLAD codebook size")
    parser.add_argument("--top-k", type=int, default=100, help="unused (kept for the same command line)")
    parser.add_argument("--handoff", type=int, default=5, help="phase B measures every frame within this many route steps")
    parser.add_argument("--every", type=int, default=8, help="far from the goal, phase B measures every Nth frame")
    parser.add_argument("--probe", action="store_true", help="phase B measures only, never moves")
    parser.add_argument("--auto-checkin", action="store_true", help="phase B checks in by itself")
    parser.add_argument("--single-space", action="store_true", help="disable the double-SPACE guard")
    parser.add_argument("--no-pick", action="store_true", help="no goal candidate picker (Louie's vote decides)")
    parser.add_argument("--no-open", action="store_true", help="don't open the goal / grid map pictures automatically")
    parser.add_argument("--maze-size", type=int, default=41, help="maze grid cells per side, walls included (41 = 20 x 20 hallways)")
    parser.add_argument("--no-grid", action="store_true", help="no grid map (old wall drawing)")
    args = parser.parse_args()

    challenge = cli.challenge(args)
    agent = SlamGridAgent(
        cli.exploration_data(args, args.data),
        maze_size=args.maze_size,
        grid=not args.no_grid,
        handoff_hops=args.handoff,
        probe=args.probe,
        confirm=not args.auto_checkin,
        measure_every=args.every,
        guard_space=not args.single_space,
        pick=not args.no_pick,
        open_picture=not args.no_open,
        n_clusters=args.n_clusters,
        subsample=args.subsample,
        top_k_shortcuts=args.top_k,
        cache_dir=Path("cache") / challenge.replace(":", "-"),
    )
    opts = cli.run_options(args)
    if opts.get("viewer") is True and S.MINIMAP:
        try:
            opts["viewer"] = S.guide_viewer()
        except Exception as exc:
            print("big map not available, using the normal viewer:", exc)
    run(agent, challenge, **opts)
