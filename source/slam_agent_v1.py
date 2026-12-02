"""
SLAM agent: route_agent.py + a SLAM map of the maze, so the route can use EVERY place where the drives cross.

    uv run python source/slam_agent_v1.py --local 22

Why
---
route_agent only links two drives where its strict overlap check finds them (a few hundred pairs, many near the spawn).
Everywhere else the route has to follow a recorded drive -- with all of the explorer's detours -- until it reaches one of
those links. Most places where two drives pass through the same corridor were never linked.

What this adds (slam_map.py does the work, once per maze, cached)
----------------------------------------------------------------
1. A pose for every recorded frame by robust least squares over: the robot's motion model (learned from the local
   simulator's physics: slam_calibrate.py), the rotation between neighbouring frames measured from their pictures
   (planar-motion visual odometry, ~0.35 degrees median), route_agent's verified links, and the shared spawn.
2. Loop-closure search: frame pairs the map puts within SLAM_CLOSE_M of each other are checked by their pictures;
   the real ones become new links, the map is solved again, and that finds more.
3. Those new links go into route_agent's graph exactly like its own verified links, so the shortest path (Dijkstra,
   from every frame to the goal, computed once) can cross between drives anywhere they meet.

Measured offline on maze 22 against the simulator's truth (cache/slam_truth, never used by the agent): median route
from a frame to the goal 156 -> 95 frames, true walking distance 10.1 m -> 7.6 m; routes that would cross a wall
47 -> 54 of 419.

Changes after the 51x51 run (all measured on maze 22 with an autopilot that presses the keys the hints say):
- SLAM links are used only if the frames around them match too (SLAM_SUPPORT): this removed all 16 links that joined
  frames through a wall. Autopilot from the spawn: route_agent 2026 ticks, this version 819 (best possible 535).
- WRONG WAY warning (GUIDE=2): red compass + top line when your confirmed position is clearly further from the goal than
  your best so far; the arrow shows the fastest way from where you are (back, or a better way if there is one).
- Kept as options because they tested WORSE: GUIDE=1 (one committed route + lead back to it), STRONG_RESET=1 (a strong
  picture wipes the position belief), SPOT=1 (map-guessed turn-around links, checked by the camera when you turn).
- The compass now draws turns at their real size (one recorded turn frame is ~12 degrees).

Everything else -- localisation, hints, goal vote, keys -- is route_agent's, unchanged.
First start on a maze: route_agent's own caches + about 4-6 minutes of SLAM. Later starts load cache/<maze>/slam_*.json.
A picture of the map is written to cache/<maze>/slam_map.png (white = route from the spawn to the goal, red = goal).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cli
import cv2
import numpy as np
from vis_nav_sdk import run

import route_agent_v1 as R
import slam_map_v1 as M
import tracking_agent_v1 as T
import wall_view_v1 as W
from baseline_agent_v1 import _distance
from route_agent_v1 import RouteAgent, _env

SLAM = _env("SLAM", 1)                          # 0 = behave exactly like route_agent (for comparison)
SLAM_CACHE_VERSION = 1                          # bump to force the SLAM map to be rebuilt
SLAM_MIN_INL = _env("SLAM_LINK_MIN_INL", 30)    # a SLAM closure becomes a route link only with this many keypoint matches
SLAM_LINK_EXTRA = _env("SLAM_LINK_EXTRA", 0.5)  # extra route cost of a SLAM link over a route_agent link (they are a little less certain)
SLAM_SUPPORT = _env("SLAM_SUPPORT", 3)          # a SLAM closure is used only if this many neighbouring frame pairs match too (0 = off)
COMPASS = _env("COMPASS", 1)                    # 1 = compass tile under the camera (points where the hint says to go)
HIGHLIGHT = _env("HIGHLIGHT", 1)                # 1 = copy of your live view with "head here" marked on it
MINIMAP = _env("MINIMAP", 1)                    # 1 = mini map of the maze around you (from the SLAM map), the route on it, you in the middle facing up
MAP_WALLS = _env("MAP_WALLS", 1)                # 1 = draw walls on the big map (from your camera and the recorded frames near you)
MAP_WALL_BACK = _env("MAP_WALL_BACK", 15)       # ...recorded frames this far back along your drive
MAP_WALL_AHEAD = _env("MAP_WALL_AHEAD", 15)     # ...and this far ahead
MAP_WALL_ROUTE = _env("MAP_WALL_ROUTE", 40)     # ...plus this many frames of the route ahead
MAP_WALL_NEW = _env("MAP_WALL_NEW", 12)         # frames whose walls are worked out for the first time per step (keeps steps fast)
MINIMAP_M = _env("MINIMAP_M", 1.2)              # ...metres shown from you to the top edge

# ---- "same spot" links from the map (these remove the explorer's dead-end detours from the route)
SPOT = _env("SPOT", 0)                          # 1 = link frames the map puts on the same spot, even when they face different ways
SPOT_M = _env("SPOT_M", 0.06)                   # ...at most this far apart in the map (maze cells are 0.2 m)
SPOT_SPAN = _env("SPOT_SPAN", 40)               # ...same drive: at most this many frames apart (measured on maze 22: the map is only
                                                #    accurate to ~0.15 m over 20 frames, ~0.25 m over 40, so longer spans are guesses)
SPOT_GAP = 8                                    # ...and at least this many (closer ones are already neighbours)
SPOT_ANCHOR = _env("SPOT_ANCHOR", 20)           # ...two drives: both frames within this many frames of a picture-verified link between them
SPOT_MIN_DEG = _env("SPOT_MIN_DEG", 45.0)       # ...only for turns of at least this much (smaller turns are left to picture links)
SPOT_COST = _env("SPOT_COST", 3.0)              # route cost of a spot link (it is a guess), plus 1 per recorded turn step needed
SPOT_WAIT = _env("SPOT_WAIT", 6)                # after you have turned (most of) the way, frames to wait for the view to match the far side
                                                #    before the spot link is dropped and the route re-planned through the recording
SPOT_RETRIES = 10                               # a spot link is dropped only after this many failed arrivals (turning on the spot takes a while)
PRUNE_M = _env("PRUNE_M", 0.0)                  # > 0: drop links whose two frames the map puts further apart than this (likely false)

# ---- guidance: one committed route, "wrong way" when you leave it
FOLLOW = _env("FOLLOW", 0)                      # 1 = you may drive FORWARD along a stretch the route says to reverse: your heading is
                                                #     tracked on the map, so key presses move you the right way along the recording
FOLLOW_ANCHOR_INL = _env("FOLLOW_ANCHOR_INL", 35)   # ...a picture match this good resets your tracked heading
FOLLOW_OPP_DEG = _env("FOLLOW_OPP_DEG", 110.0)      # ...facing at least this far from the recorded frame = following it the other way
FOLLOW_MAX_TICKS = _env("FOLLOW_MAX_TICKS", 600)    # ...trust the counted heading at most this many steps after the last reset
FOLLOW_LOOK_M = _env("FOLLOW_LOOK_M", 0.3)          # ...hints aim at the route this far ahead on the map
FOLLOW_FWD_DEG = _env("FOLLOW_FWD_DEG", 25.0)       # ...within this angle the hint says FORWARD
OVERLAP = _env("OVERLAP", 1)                   # 1 = before the run, link places where the route passes back near itself (picture-checked)
OVERLAP_M = _env("OVERLAP_M", 0.5)              # ...map distance that counts as "near itself"
OVERLAP_GAP = _env("OVERLAP_GAP", 40)           # ...only if the route graph has them at least this far apart
OVERLAP_W = _env("OVERLAP_W", 10)               # ...frames either side searched for the best-matching pair
OVERLAP_MIN_INL = _env("OVERLAP_MIN_INL", 30)   # ...matches needed
OVERLAP_PAIR_M = _env("OVERLAP_PAIR_M", 0.6)    # ...pairs further apart than this on the map also need a matching neighbour pair
OVERLAP_MAX_DX = _env("OVERLAP_MAX_DX", 40)     # ...and the two pictures at most this many px apart sideways (maze 22: bigger turns
                                                #    were where a wall corner sat on the straight line, 4 of 15 vs 1 of 38)
SKIP = _env("SKIP", 1)                        # 1 = if the live picture clearly shows a place further along the route, go straight there
SKIP_M = _env("SKIP_M", 2.0)                    # ...only places the map puts within this many metres of you are tried
SKIP_MIN_AHEAD = _env("SKIP_MIN_AHEAD", 25)     # ...and at least this many route frames ahead (closer ones are just the route)
SKIP_TRIES = _env("SKIP_TRIES", 6)              # ...at most this many picture checks per step
SKIP_MIN_INL = _env("SKIP_MIN_INL", 30)         # ...matches needed to believe it is in view
SKIP_MAX_FAR = _env("SKIP_MAX_FAR", 1.2)        # ...size cue: not much further than this (log2 scale) from you
SKIP_EVERY = _env("SKIP_EVERY", 2)              # ...look every this many steps while no shortcut is in use
ROUTE_RULE = _env("ROUTE_RULE", 1)             # your 5% rule: fewest reverse steps on a route at most ROUTE_RULE_PCT longer than the shortest
ROUTE_RULE_PCT = _env("ROUTE_RULE_PCT", 5.0)
ROUTE_RULE_MAX_LAM = _env("ROUTE_RULE_MAX_LAM", 1000.0) # largest extra cost per reverse step used in the run (see _apply_route_rule)
GUIDE = _env("GUIDE", 2)                        # 2 = fastest route from wherever you are (re-planned every frame) + WRONG WAY warning
                                                #     when a confirmed position is clearly further from the goal than your best so far
                                                # 1 = one committed route, led back to it when you leave it (tested on maze 22 with an
                                                #     autopilot: slower -- it would not re-plan when the position estimate wobbled)
                                                # 0 = route_agent's behaviour, no warning
WRONG_MARGIN = _env("WRONG_MARGIN", 6.0)        # GUIDE=2: route cost above your best so far that counts as going the wrong way
STRONG_RESET = _env("STRONG_RESET", 0)          # 1 = every strong fix wipes the position belief down to that frame (tested: worse -- the
                                                #     belief already follows strong pictures, and wiping it lost the backup places)
STRONG_INL = _env("STRONG_INL", 45)             # a live picture with this many verified matches to a frame is a STRONG fix
NEAR_R = _env("NEAR_R", 3)                      # frames within this many recorded steps of the route (or the same place via a link) count as "on the route"
OFF_CONFIRM = _env("OFF_CONFIRM", 2)            # confident off-route frames in a row before it says WRONG WAY
REPLAN_MARGIN = _env("REPLAN_MARGIN", 15.0)     # off the route + a strong fix: plan a new route if it is this much shorter than going back
REPLAN_AFTER = _env("REPLAN_AFTER", 25)         # ...or after this many off-route frames, if a new route is any shorter

TURN_RAD = abs(M.motion(("RIGHT",) * 3)[2]) or 0.21   # rotation of one recorded turn frame (~12 degrees)
T.DEG_PER_PX = math.degrees(TURN_RAD) / T.TURN_PX     # on-screen degrees per pixel of shift (the old 0.28 was half the real value)

_GREEN, _AMBER, _RED, _GREY = (90, 200, 110), (60, 180, 245), (80, 80, 230), (140, 140, 140)   # BGR
_BLUE = (250, 170, 70)                                                                         # BGR: reversing
REVERSE_TEXT = "REVERSE: hold DOWN, keep facing this way (do not turn round)"
REVERSE_HOLD_DEG = _env("REVERSE_HOLD_DEG", 0.0)   # > 0: while reversing, hide turn corrections smaller than this (tested at 30:
                                                   #      the autopilot then missed the goal -- the small corrections matter)
_TILE = {"ok": (90, 200, 110), "turn": (245, 180, 60), "lost": (230, 80, 80)}                  # RGB for labels


def _hint_state(text: str):
    """(kind, colour key) from the hint text the agent shows."""
    t = text or ""
    for k in ("LEFT", "RIGHT", "FORWARD", "BACKWARD"):
        if t.startswith(k):
            return k, ("turn" if k in ("LEFT", "RIGHT") else "ok")
    if t.startswith(("lost", "not sure", "blocked", "no known route")):
        return "LOST", "lost"
    return "GOAL", "ok"


def _arrow(img, centre, angle_deg, length, colour, thick=6):
    """Arrow from centre; angle 0 = straight up (ahead), + = to the right."""
    a = math.radians(angle_deg)
    tip = (int(centre[0] + length * math.sin(a)), int(centre[1] - length * math.cos(a)))
    cv2.arrowedLine(img, (int(centre[0]), int(centre[1])), tip, colour, thick, cv2.LINE_AA, tipLength=0.3)


class SlamAgent(RouteAgent):
    _slam_P = None
    _slam_D = None
    _live = None
    # committed route
    _cplan = None            # the route (frame indices) being followed
    _plan_goal = -1
    _plan_pos: dict = {}    # frame -> index in the plan
    _plan_near: dict = {}   # frame -> plan indices it counts as "on the route" for
    _plan_rem = None        # cost from plan[k] to the goal along the plan
    _plan_pd = None         # cost to the goal for every frame: back to the plan, then along it
    _plan_strong = False    # was the plan made from a strong fix?
    _progress = 0
    _off = 0                # confident off-route frames in a row
    _wrong = False
    _rejoin_steps = 0
    _in_live = False
    _strong = False
    _fixes = 0
    _spot_arrivals: dict = {}

    # ------------------------------------------------------------------ which way you face, on the map
    # route_agent moves its position estimate one recorded frame "forward" per FORWARD press, i.e. the way the recording
    # was driven. Drive forward along a stretch that was recorded the other way and the estimate slides the wrong way, the
    # pictures stop matching (they all face you), and it jumps to a look-alike. So: your heading on the SLAM map is
    # tracked (reset by every good picture match, then turn presses, corrected by the angle of the walls you see --
    # walls run only N-S / E-W), and where you face against a recorded frame, FORWARD moves you to its earlier frames.
    _h_user = None          # your heading on the map (radians, CCW), or None
    _h_tick = -10**9        # tick of the last reset from a picture
    _h_phi = None           # map heading minus wall heading (mod 90 deg) at the last reset: the map's local tilt
    _h_conflict = 0
    _follow = False         # True = you face against the recorded frame you are at
    _live_pcs = None

    def _turn_rad(self) -> float:
        return self.px_per_press / T.TURN_PX * TURN_RAD

    def _follow_valid(self) -> bool:
        return FOLLOW and self._h_user is not None and self._slam_P is not None and self._tick - self._h_tick <= FOLLOW_MAX_TICKS

    def _belief_predict(self, name: str, ticks: int) -> None:
        if FOLLOW and self._h_user is not None and name in ("LEFT", "RIGHT"):
            self._h_user += (1 if name == "LEFT" else -1) * self._turn_rad() * max(1, int(ticks))
        Q = self._slam_P
        if not self._follow_valid() or name not in ("FORWARD", "BACKWARD") or not R.DIRECTIONAL_MOTION \
                or Q is None or len(Q) != len(self._bel):
            return super()._belief_predict(name, ticks)
        opp = (np.abs(M.wrap(self._h_user - Q[:, 2])) > math.pi / 2).astype(float)   # frames you face against
        if not opp.any():
            return super()._belief_predict(name, ticks)
        K1 = self._bel_KT_dir[name]
        K2 = self._bel_KT_dir["BACKWARD" if name == "FORWARD" else "FORWARD"]
        m, b = R.BELIEF_MOVE, self._bel
        for _ in range(max(1, int(ticks))):
            b = (1.0 - m) * b + m * (K1 @ (b * (1.0 - opp)) + K2 @ (b * opp))
        self._bel = b / b.sum()

    def _wall_heading(self):
        """Heading of the walls in your view (mod 90 deg, map frame incl. its local tilt), or None."""
        if self._live_pcs is None:
            try:
                self._live_pcs = W.pieces(self._live)
            except Exception:
                self._live_pcs = []
        a = W.piece_angle(self._live_pcs) if self._live_pcs else None
        return None if a is None else -a

    def _update_heading(self) -> None:
        """After a picture: reset the tracked heading from a good match that agrees (or keeps contradicting it), else
        square it up with the walls in view."""
        Q = self._slam_P
        if not FOLLOW or Q is None or self.current is None or len(Q) != len(self.database):
            return
        cur = int(self.current)
        good = (not self.lost and self.weak == 0 and self.match_inliers * self._gain(cur) >= FOLLOW_ANCHOR_INL)
        if good:
            h_frame = float(Q[cur, 2]) + self.align_dx / T.TURN_PX * TURN_RAD
            if self._h_user is None or not self._follow_valid() or abs(float(M.wrap(h_frame - self._h_user))) < math.radians(60) \
                    or self._h_conflict >= 2:
                self._h_user, self._h_tick, self._h_conflict = h_frame, self._tick, 0
                wh = self._wall_heading()
                self._h_phi = None if wh is None else float(M.wrap(4 * (h_frame - wh))) / 4
                return
            self._h_conflict += 1          # a clear picture says you face the other way: believe it if it keeps saying so
        else:
            self._h_conflict = 0
        if self._follow_valid() and self._h_phi is not None:
            wh = self._wall_heading()
            if wh is not None:
                base = wh + self._h_phi
                k = round((self._h_user - base) / (math.pi / 2))
                h2 = base + k * math.pi / 2
                if abs(float(M.wrap(h2 - self._h_user))) < math.radians(15):
                    self._h_user = h2

    def _follow_fix(self) -> None:
        """Called just before the route is planned for this picture. If you face against the recorded frame you are at,
        a picture that does not match (you cannot match a frame that faces you) is not 'lost': the position follows
        your key presses (the belief), and no look-alike is needed."""
        Q = self._slam_P
        self._follow = False
        if not self._follow_valid() or self.current is None or len(Q) != len(self.database):
            return
        top = int(np.argmax(self._bel)) if getattr(self, "_bel", None) is not None else int(self.current)
        cur = int(self.current) if not (self.lost or self.weak > 0) else top
        if abs(float(M.wrap(self._h_user - Q[cur, 2]))) < math.radians(FOLLOW_OPP_DEG):
            return
        self._follow = True
        if self.lost or self.weak > 0:
            self.current, self.lost, self.weak = cur, False, 0
            self._last_good = cur
            self.match_inliers, self.align_dx = 0, 0.0

    def _follow_hint(self):
        """(text, degrees to turn right) toward the route FOLLOW_LOOK_M ahead on the map, from your tracked heading."""
        Q, path = self._slam_P, self.path or []
        if len(path) < 2:
            return None
        o, tgt, run = Q[path[0], :2], None, 0.0
        for a, b in zip(path[:-1], path[1:]):
            run += float(np.hypot(*(Q[b, :2] - Q[a, :2])))
            tgt = Q[b, :2]
            if run >= FOLLOW_LOOK_M or float(np.hypot(*(tgt - o))) >= FOLLOW_LOOK_M:
                break
        d = tgt - o
        if float(np.hypot(*d)) < 0.05:
            return None
        right = -math.degrees(float(M.wrap(math.atan2(d[1], d[0]) - self._h_user)))
        if abs(right) <= FOLLOW_FWD_DEG:
            return "FORWARD -- follow the green line (you face against the recording here; that is fine)", right
        presses = max(1, round(math.radians(abs(right)) / max(self._turn_rad(), 1e-3)))
        side = "RIGHT" if right > 0 else "LEFT"
        return f"{side} (about {presses} presses, ~{abs(right):.0f} deg) -- then FORWARD along the green line", right

    # ------------------------------------------------------------------ localisation: a strong fix resets the belief
    def _localise(self, image: np.ndarray) -> None:
        self._live = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if T.LIVE_IMAGE_IS_RGB else image
        self._live_pcs = None
        self._in_live = True
        try:
            super()._localise(image)
        finally:
            self._in_live = False
        if STRONG_RESET and self._strong and getattr(self, "_bel", None) is not None:
            # where the key presses say you are was confirmed by a clear picture: start again from exactly here
            # (the belief no longer carries probability left over from look-alike places)
            b0 = np.zeros_like(self._bel)
            b0[self.current] = 1.0
            b = 0.6 * b0 + 0.4 * (self._bel_K_T @ b0)
            self._bel = 0.995 * b / b.sum() + 0.005 * self._bel
            self._crumbs.clear()
            self._fixes += 1

    def _is_strong(self) -> bool:
        return (not self.lost and self.weak == 0 and self.current is not None
                and self.match_inliers * self._gain(int(self.current)) >= STRONG_INL)

    # ------------------------------------------------------------------ one committed route
    def _optimal(self, node: int) -> list[int]:
        """The fastest route from a frame (route_agent's table), ignoring any route followed so far."""
        self._route, self._route_pos = [], {}
        return RouteAgent._route_from(self, node)

    def _plan_valid(self) -> bool:
        p = self._cplan
        if not p or self._plan_goal != self.goal or p[-1] != self.goal:
            return False
        return all(self.graph.has_edge(a, b) for a, b in zip(p[:-1], p[1:]))

    def _set_plan(self, path: list[int], strong: bool, why: str) -> None:
        import heapq
        G = self.graph
        self._cplan, self._plan_goal, self._plan_strong = list(path), self.goal, strong
        self._plan_pos = {}
        for k, v in enumerate(path):
            self._plan_pos.setdefault(v, k)
        rem = np.zeros(len(path))
        for k in range(len(path) - 2, -1, -1):
            rem[k] = rem[k + 1] + G[path[k]][path[k + 1]]["weight"]
        self._plan_rem = rem
        # cost to the goal for every frame if it must first get back onto the plan (reverse Dijkstra from the plan)
        n = len(self.database)
        pd = np.full(n, np.inf)
        heap = []
        for k, v in enumerate(path):
            if rem[k] < pd[v]:
                pd[v] = rem[k]
                heap.append((rem[k], v))
        heapq.heapify(heap)
        while heap:
            d, v = heapq.heappop(heap)
            if d > pd[v]:
                continue
            for u, _, data in G.in_edges(v, data=True):
                nd = d + data["weight"]
                if nd < pd[u]:
                    pd[u] = nd
                    heapq.heappush(heap, (nd, u))
        self._plan_pd = pd
        # frames that count as "on the route": a few recorded steps either side of it, and the same place via a link
        traj = self._traj
        near: dict = {}
        r_near = int(NEAR_R)

        def along(x, r):
            return [y for y in range(x - r, x + r + 1) if 0 <= y < n and traj[y] == traj[x]]

        for k, v in enumerate(path):
            s = set(along(v, r_near))
            for y in list(s):
                for z, d in G[y].items():
                    if d.get("visual"):
                        s.update(along(z, 1))
            for y in s:
                near.setdefault(y, []).append(k)
        self._plan_near = near
        self._progress, self._off, self._wrong = 0, 0, False
        steps = sum(1 for a, b in zip(path[:-1], path[1:]) if not G[a][b].get("visual"))
        print(f"route planned from frame {path[0]} ({why}): {steps} recorded steps, cost {rem[0]:.0f}")

    def _rejoin(self, node: int) -> list[int]:
        """Fastest way from a frame back onto the plan, then along the plan to the goal."""
        pd, G, path, seen = self._plan_pd, self.graph, [node], {node}
        cur = node
        for _ in range(4000):
            k = self._plan_pos.get(cur)
            if k is not None and k >= self._progress - 2 * NEAR_R and abs(pd[cur] - self._plan_rem[k]) < 1e-6:
                return path + self._cplan[k + 1:]
            best = None
            for v, data in G[cur].items():
                c = data["weight"] + pd[v]
                if v not in seen and (best is None or c < best[0]):
                    best = (c, v)
            if best is None or not np.isfinite(best[0]):
                break
            cur = best[1]
            seen.add(cur)
            path.append(cur)
            if cur == self.goal:
                return path
        return path

    _best_cost = None

    def _route_from(self, node: int) -> list[int]:
        if FOLLOW and self._in_live:
            try:
                self._update_heading()
                self._follow_fix()
            except Exception as exc:              # the heading tracker must never stop a run
                if not getattr(self, "_follow_warned", False):
                    print("follow tracking skipped:", exc)
                    self._follow_warned = True
                self._follow = False
            node = self.current if node is not None else node
        if not GUIDE or not self._in_live or self._dist is None or node is None:
            return super()._route_from(node)
        if GUIDE == 2:
            return self._route_warn(node)
        path = self._route_live(node)
        if SPOT and self._spot_watch(path):
            path = self._route_live(node)          # the turn-around guess failed: new route without it
        return path

    # ------------------------------------------------------------------ "I can see it from here" shortcuts
    _skip = None            # (from frame, to frame, matches, shift px, size cue, tick) of the shortcut in use
    _skip_edge = None

    def _find_skip(self, node: int, path: list[int]):
        """The farthest frame further along the route that the live picture clearly shows (and that the map puts near),
        or None. A recording can loop far away and come back right next to where you are; you can see it, the route
        cannot (no recording went straight there)."""
        Q, qf = self._slam_P, getattr(self, "_qf", None)
        if not SKIP or Q is None or qf is None or len(path) <= SKIP_MIN_AHEAD or self.lost:
            return None
        here = Q[node, :2]
        cand = [(k, v) for k, v in enumerate(path) if k >= SKIP_MIN_AHEAD and float(np.hypot(*(Q[v, :2] - here))) < SKIP_M]
        if not cand:
            return None
        qv = getattr(self, "_qv", None)
        if qv is None:                                                        # whole-picture look-alike score of the live view
            vl = getattr(self.extractor, "_vlad", None)
            qv = vl(qf[1] if len(qf[1]) else None) if vl is not None else None
        if qv is not None:
            sim = self.database[[v for _, v in cand]] @ qv
            order = np.argsort(-sim)[:SKIP_TRIES]                            # the ones that look most like your view
            cand = [cand[i] for i in order]
        else:
            cand = cand[::-1][:: max(1, len(cand) // SKIP_TRIES)][:SKIP_TRIES]
        best = None
        for k, v in cand:
            inl, dx, ls = R.match_scale(qf, self._node_feats(v), self._live_width)
            if inl >= SKIP_MIN_INL and ls > -SKIP_MAX_FAR and (best is None or k > best[0]):
                best = (k, v, inl, dx, ls)                                    # farthest one in view wins
        return best

    def _apply_skip(self, node: int, path: list[int]) -> list[int]:
        if self._skip_edge is not None:                                       # drop last step's temporary link
            a, b = self._skip_edge
            if self.graph.has_edge(a, b) and self.graph[a][b].get("skip"):
                self.graph.remove_edge(a, b)
            self._skip_edge = None
        if not SKIP or self._tick % SKIP_EVERY and self._skip is None:
            return path
        s = self._find_skip(node, path)
        if s is None:
            self._skip = None
            return path
        k, v, inl, dx, ls = s
        if v == node or self.graph.has_edge(node, v):
            return path
        # a link you can see: "go to that frame"; the hints steer you to its keypoints
        self.graph.add_edge(node, v, weight=1.0 + 2.0 * max(0.0, ls), visual=True, dx=float(dx), skip=True)
        self._skip_edge = (node, v)
        if self._skip is None or self._skip[1] != v:
            saved = k - 1
            print(f"shortcut in view: frame {v} is {k} route frames ahead but visible from here ({inl} matches) -- going straight there")
            self._notice, self._notice_n = f"SHORTCUT: you can see a place {saved} route steps ahead -- heading straight there", T.NOTICE_TICKS
        self._skip = (node, v, inl, dx, ls, self._tick)
        return [node] + path[k:]

    def _compute_steer(self, qf):
        if self._skip is not None and self.path and len(self.path) > 1 and self.path[1] == self._skip[1]:
            _, v, inl, dx, ls, _ = self._skip
            return dx, ls, v, inl                                            # steer straight at the place you can see
        return super()._compute_steer(qf)

    def _route_warn(self, node: int) -> list[int]:
        """Fastest route from where you are; WRONG WAY when you are confidently moving away from the goal."""
        path = super()._route_from(node)
        G = self.graph
        if any(not G.has_edge(a, b) for a, b in zip(path[:-1], path[1:])):
            # route_agent's kept route still runs through a link that is gone (e.g. last step's "in view" shortcut)
            self._route, self._route_pos = [], {}
            path = super()._route_from(node)
        path = self._apply_skip(node, path)
        self._strong = self._is_strong()
        if self.lost or self.weak > 0 or len(path) < 2:
            return path
        G = self.graph
        cost = sum((G.get_edge_data(a, b) or {}).get("weight", 1.0) for a, b in zip(path[:-1], path[1:]))
        if self._best_cost is None or cost < self._best_cost or (self._strong and not self._wrong and cost < self._best_cost + 1):
            self._best_cost = cost
        if cost > self._best_cost + WRONG_MARGIN:
            self._off += 1
        else:
            self._off = 0
        self._wrong = self._off >= OFF_CONFIRM
        if self._wrong:
            self._rejoin_steps = int(round(cost - self._best_cost))
            if self._off >= REPLAN_AFTER:      # you have settled on another way: measure from here
                self._best_cost, self._off, self._wrong = cost, 0, False
        return path

    def _route_live(self, node: int) -> list[int]:
        if getattr(self, "_traj", None) is None:
            self._traj = np.array([f.trajectory for f in self.frames])
        self._strong = self._is_strong()
        strong = self._strong
        fresh = float(self._dist[node * (R.JUMP_GAP + 1) + R.JUMP_GAP]) if R.JUMP_GAP == 0 else float(np.min(
            self._dist[node * (R.JUMP_GAP + 1): (node + 1) * (R.JUMP_GAP + 1)]))
        if not self._plan_valid():
            if self.lost:
                return super()._route_from(node)
            p = self._optimal(node)
            if len(p) >= 2 or node == self.goal:
                self._set_plan(p, strong, "strong fix" if strong else "first fix")
            return p
        # where are you on the plan?
        ks = self._plan_near.get(node)
        if ks:
            k = min(ks, key=lambda k_: (abs(k_ - self._progress), -k_))
            if not self._plan_strong and strong:
                self._plan_strong = True
            self._progress, self._off, self._wrong = k, 0, False
            if self._plan_pos.get(node) == k:
                return self._cplan[k:]
            return self._rejoin(node)
        # off the plan
        if self.lost or self.weak > 0:
            return self._rejoin(node)              # not sure enough to say "wrong way": just lead back
        if strong and not self._plan_strong:
            # the plan came from an uncertain first fix and this clear picture says you are elsewhere: plan from here
            p = self._optimal(node)
            self._set_plan(p, True, "first strong fix")
            return p
        self._off += 1
        back = float(self._plan_pd[node])
        if (strong and fresh + REPLAN_MARGIN < back) or (self._off >= REPLAN_AFTER and fresh + 1.0 < back) or not np.isfinite(back):
            p = self._optimal(node)
            self._set_plan(p, strong, f"you left the route; going back would cost {back:.0f}, a new route {fresh:.0f}")
            self._notice, self._notice_n = "NEW ROUTE: a faster way from where you are now", T.NOTICE_TICKS
            return p
        self._wrong = self._off >= OFF_CONFIRM
        path = self._rejoin(node)
        G = self.graph
        k_back = next((i for i, v in enumerate(path) if v in self._plan_pos), len(path))
        self._rejoin_steps = sum(1 for a, b in zip(path[:k_back], path[1:k_back + 1]) if not G[a][b].get("visual"))
        return path

    # ------------------------------------------------------------------ the 5% route rule
    # Before the run (and when the goal changes) the route from the spawn is planned with reverse steps costing the same as
    # forward ones; then reverse steps get an increasing extra cost, and the largest one whose route is still at most
    # ROUTE_RULE_PCT longer is kept for every route in the run: no reverse steps if that costs <= 5%, else as few as possible.
    _rule_lam = None
    _rule_goal = None
    _rev_edges = None

    def _apply_route_rule(self) -> None:
        import networkx as nx
        G = self.graph
        if self._rev_edges is None:
            self._rev_edges = {(u, v): d["weight"] for u, v, d in G.edges(data=True)
                               if not d.get("visual") and self._edge_action(u, v) == "BACKWARD"}
        rev = {k: w for k, w in self._rev_edges.items() if G.has_edge(*k)}
        if self._rule_goal != self.goal:
            src = self._starts[0]
            length = lambda p: sum(1.0 if (u, v) in rev else G[u][v]["weight"] for u, v in zip(p[:-1], p[1:]))
            nrev = lambda p: sum((u, v) in rev for u, v in zip(p[:-1], p[1:]))

            def route(lam):
                for (u, v) in rev:
                    G[u][v]["weight"] = 1.0 + lam
                try:
                    return nx.dijkstra_path(G, src, self.goal, weight="weight")
                except nx.NetworkXNoPath:
                    return None

            best, lam = route(0.0), None
            if best is not None:
                L0, pick, lam = length(best), best, 0.0
                for cand in (0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 1e6):
                    p = route(cand)
                    if p is not None and length(p) <= (1 + ROUTE_RULE_PCT / 100) * L0 and nrev(p) <= nrev(pick):
                        pick, lam = p, cand
                print(f"route rule: shortest route from the spawn {L0:.0f} steps with {nrev(best)} reverse; picked "
                      f"{length(pick):.0f} steps with {nrev(pick)} reverse (at most {ROUTE_RULE_PCT:g}% longer)")
            self._rule_lam, self._rule_goal = lam, self.goal
        # the penalty chosen for the route from the spawn also applies to every re-plan from wherever you are. A big one
        # means detours to avoid reverse steps (51 maze, before the overlap links: re-plans up to 264% longer), a small one
        # means long reverse stretches. Maze 22 autopilot: cap 1000 -> 819 ticks, 4 -> timeout, 0.25 -> 1827 ticks, so the
        # cap stays at 1000 by default (ROUTE_RULE_MAX_LAM). On the 51 maze it does not matter: no forward-only route from
        # the spawn is within 5%, so the rule picks a small penalty anyway.
        for (u, v), w in rev.items():
            G[u][v]["weight"] = w if self._rule_lam is None else 1.0 + min(self._rule_lam, ROUTE_RULE_MAX_LAM)

    def _build_table(self) -> None:
        held = None
        if self._skip_edge is not None:                 # keep a temporary "in view" shortcut out of the route table
            a, b = self._skip_edge
            if self.graph.has_edge(a, b) and self.graph[a][b].get("skip"):
                held = (a, b, dict(self.graph[a][b]))
                self.graph.remove_edge(a, b)
        try:
            self._build_table_inner()
        finally:
            if held is not None:                        # ...but the current route may still use it this step
                self.graph.add_edge(held[0], held[1], **held[2])

    def _build_table_inner(self) -> None:
        if ROUTE_RULE and self.goal is not None and self.goal >= 0 and getattr(self, "_starts", None):
            try:
                self._apply_route_rule()
            except Exception as exc:          # the rule must never stop a run
                print("route rule skipped:", exc)
        super()._build_table()
        self._best_cost = None
        self._cplan = None               # links changed: the committed route is re-planned on the next frame

    def _drop_failing_link(self) -> None:
        """Same as route_agent's, but a same-spot link (turning round on the spot takes a while, and you are seen at
        its near end again and again meanwhile) is only dropped after SPOT_RETRIES arrivals."""
        if len(self.path) >= 2 and self.graph.has_edge(self.path[0], self.path[1]) \
                and self.graph[self.path[0]][self.path[1]].get("spot"):
            if self.current != self._prev_node:
                key = (self.path[0], self.path[1])
                self._spot_arrivals[key] = self._spot_arrivals.get(key, 0) + 1
                if self._spot_arrivals[key] >= SPOT_RETRIES:
                    a, b = key
                    self.graph.remove_edge(a, b)
                    if self.graph.has_edge(b, a):
                        self.graph.remove_edge(b, a)
                    self._spot_arrivals.pop(key, None)
                    print(f"same-spot link {a} <-> {b} dropped (could not get across it)")
                    self._graph_changed()
                    self.path = self._route_from(self.current)
            self._prev_node = self.current
            return
        super()._drop_failing_link()
        self._check_path("after a link was dropped")

    def _check_path(self, when: str) -> None:
        """If the route runs through a link that no longer exists, plan it again (and say which link, once)."""
        G, p = self.graph, self.path or []
        gone = [(a, b) for a, b in zip(p[:-1], p[1:]) if not G.has_edge(a, b)]
        if not gone:
            return
        if not getattr(self, "_path_warned", False):
            print(f"route ran through a removed link {gone[0]} ({when}); re-planned")
            self._path_warned = True
        self._skip, self._skip_edge = None, None
        self._route, self._route_pos = [], {}
        self.path = RouteAgent._route_from(self, self.current) if self.current is not None else []
        p = self.path
        if any(not G.has_edge(a, b) for a, b in zip(p[:-1], p[1:])):
            self.path = p[:1]                      # still broken: no route this step rather than a crash

    def hud(self) -> list[str]:
        lines = super().hud()
        if self.path and not self.lost:
            steps, metres = self._steps_to_goal()
            lines.insert(0, f"GOAL: about {steps} steps ({metres:.1f} m) on the route you are on")
        if GUIDE == 2 and self._wrong:
            lines.insert(0, f"WRONG WAY -- you are moving away from the goal (about {self._rejoin_steps} steps lost). Follow the arrow")
        elif GUIDE == 1 and self._cplan:
            G = self.graph
            left = sum(1 for a, b in zip(self.path[:-1], self.path[1:]) if G.has_edge(a, b) and not G[a][b].get("visual"))
            if self._wrong:
                lines.insert(0, f"WRONG WAY -- you left the route. Follow the arrow back ({self._rejoin_steps} steps to the route)")
            else:
                total = len(self._cplan) - 1
                lines.insert(0, f"on the route: {min(self._progress, total)}/{total} | about {left} recorded steps to the goal"
                                f"{' | strong fix' if self._strong else ''}")
        return lines

    # ------------------------------------------------------------------ on-screen guidance
    _reversing = False

    def _raw_hint(self) -> str:
        """route_agent's hint, but reversing is spelled out (a lone "BACKWARD" made people turn round, and then nothing
        they saw matched the recording any more), and small heading corrections do not interrupt a reverse."""
        self._check_path("before the hint")
        if self._follow and not self.lost:
            fh = self._follow_hint()
            if fh is not None:
                self._reversing = False
                self.turn_need = fh[1] / math.degrees(TURN_RAD)
                return fh[0]
        h = super()._raw_hint()
        if h.startswith("BACKWARD"):
            self._reversing = True
            return "BACKWARD -- " + REVERSE_TEXT + h[len("BACKWARD"):]
        if self._reversing and h.startswith(("LEFT", "RIGHT"))                 and abs(self.turn_need) * math.degrees(TURN_RAD) < REVERSE_HOLD_DEG:
            return "BACKWARD -- " + REVERSE_TEXT
        if not h.startswith(("LEFT", "RIGHT")):
            self._reversing = False
        return h

    def _go_angle(self) -> tuple[str, str, float]:
        """(kind, colour key, degrees to turn: 0 = straight ahead, + = right) -- the same advice as the hint text."""
        kind, col = _hint_state(self._hint())
        if self._wrong and kind != "LOST":
            col = "lost"
        deg = float(np.clip(self.turn_need * math.degrees(TURN_RAD), -170, 170))
        if kind == "FORWARD":
            deg = float(np.clip(deg, -30, 30))
        elif kind == "BACKWARD":
            deg = 180.0
        elif kind in ("LEFT", "RIGHT"):
            deg = (1 if kind == "RIGHT" else -1) * max(abs(deg), 20.0)    # never draw a turn as "straight on"
        return kind, col, deg

    def _compass_tile(self):
        kind, col, deg = self._go_angle()
        img = np.full((240, 320, 3), 30, np.uint8)
        c, r = (160, 130), 95
        cv2.circle(img, c, r, (70, 70, 70), 2, cv2.LINE_AA)
        for k in range(12):                                        # ticks every 30 degrees, longer at front/side/back
            a = math.radians(k * 30)
            L = 14 if k % 3 == 0 else 7
            p1 = (int(c[0] + r * math.sin(a)), int(c[1] - r * math.cos(a)))
            p2 = (int(c[0] + (r - L) * math.sin(a)), int(c[1] - (r - L) * math.cos(a)))
            cv2.line(img, p1, p2, (110, 110, 110), 2, cv2.LINE_AA)
        if kind != "BACKWARD":
            cv2.putText(img, "ahead", (c[0] - 22, c[1] - r - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1, cv2.LINE_AA)
        colour = {"ok": _GREEN, "turn": _AMBER, "lost": _RED}[col]
        if kind == "BACKWARD":
            # reversing along a recording: the camera must keep facing the way it faces now, so no "turn" arrow
            cv2.putText(img, "REVERSE", (c[0] - 62, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, _BLUE, 2, cv2.LINE_AA)
            cv2.arrowedLine(img, (c[0], c[1] - 30), (c[0], c[1] + r - 12), _BLUE, 8, cv2.LINE_AA, tipLength=0.3)
            cv2.putText(img, "hold DOWN", (c[0] + 14, c[1] + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, _BLUE, 2, cv2.LINE_AA)
            cv2.putText(img, "keep facing", (c[0] - 150, c[1] - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
            cv2.putText(img, "this way", (c[0] - 150, c[1] - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
            if self._wrong:
                cv2.circle(img, c, r, _RED, 4, cv2.LINE_AA)
            label = "don't turn round -- reverse"
            words = label
            cv2.putText(img, words, (8, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1, cv2.LINE_AA)
            return img, "REVERSE (hold DOWN)", (70, 170, 250)
        if self._wrong and kind != "LOST":
            cv2.circle(img, c, r, _RED, 4, cv2.LINE_AA)
            cv2.putText(img, "WRONG WAY", (c[0] - 78, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, _RED, 2, cv2.LINE_AA)
        if kind == "LOST":
            cv2.putText(img, "?", (c[0] - 14, c[1] + 16), cv2.FONT_HERSHEY_SIMPLEX, 1.6, _RED, 3, cv2.LINE_AA)
            label = "lost -- look around"
        elif kind == "GOAL":
            cv2.circle(img, c, 26, _GREEN, -1, cv2.LINE_AA)
            label = "at the goal?"
        else:
            _arrow(img, c, deg, r - 18, colour)
            cv2.circle(img, c, 7, (220, 220, 220), -1, cv2.LINE_AA)
            label = self._hint()
        if self._wrong and kind != "LOST":
            label = f"back to the route: {label}"
        words = label if len(label) <= 34 else label[:33] + "."
        cv2.putText(img, words, (8, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1, cv2.LINE_AA)
        title = "WRONG WAY" if (self._wrong and kind != "LOST") else f"compass · {kind.lower()}"
        return img, title, _TILE[col]

    TICKS_PER_FRAME = 5                     # the drives saved one frame every 5 ticks

    def _steps_to_goal(self) -> tuple[int, float]:
        """(steps, metres) left on the route you are on now. A step = one tick of a held key (the viewer's step counter):
        every recorded move or turn frame is 5 of them, and turning to cross a link counts its turn frames."""
        G, frames, metres = self.graph, 0.0, 0.0
        for a, b in zip(self.path[:-1], self.path[1:]):
            e = G.get_edge_data(a, b) or {}
            if e.get("visual"):
                frames += abs(e.get("dx", 0.0)) / T.TURN_PX
            else:
                frames += 1
                if self._edge_action(a, b) in ("FORWARD", "BACKWARD"):
                    metres += 0.15
        return int(round(frames * self.TICKS_PER_FRAME)), metres

    def big_map(self, W: int, H: int):
        """North-up map of the maze around you for the space under the camera: the map stays still and slides with you
        (you are always in the middle), only your arrow turns. Right side: steps to the goal and the next move."""
        Q = self._slam_P
        img = np.full((H, W, 3), 24, np.uint8)
        side = min(H, W - 230)
        if Q is None or self.current is None or len(Q) != len(self.database) or side < 80:
            cv2.putText(img, "map: waiting for a position fix", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160, 160, 160), 1, cv2.LINE_AA)
            return img
        cx, cy = side // 2, H // 2
        scale = (side / 2 - 10) / MINIMAP_M
        cur = int(self.current)
        o = Q[cur, :2]

        def scr(P):                                                   # world -> screen, north (map +y) up, no rotation
            d = P[:, :2] - o
            return np.stack([cx + d[:, 0] * scale, cy - d[:, 1] * scale], 1)

        near = np.nonzero(np.hypot(Q[:, 0] - o[0], Q[:, 1] - o[1]) < MINIMAP_M * 1.5)[0]
        r_free = max(3, int(0.07 * scale))
        for x, y in scr(Q[near]).astype(int):
            if 0 <= x < side and 0 <= y < H:
                cv2.circle(img, (int(x), int(y)), r_free, (60, 60, 60), -1)
        th = float(Q[cur, 2]) + self.align_dx / T.TURN_PX * TURN_RAD       # your heading (the frame's, corrected by the view shift)
        if self._follow and self._h_user is not None:
            th = float(self._h_user)                                    # facing against the recording: the tracked heading
        if MAP_WALLS:
            try:
                th = self._draw_walls(img, scr, cur, th, side, H)
            except Exception as exc:          # walls are a drawing aid: never break the run
                if not getattr(self, "_wall_warned", False):
                    print("map walls skipped:", exc)
                    self._wall_warned = True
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
        bar = int(0.5 * scale)
        cv2.line(img, (10, H - 12), (10 + bar, H - 12), (160, 160, 160), 2)
        cv2.putText(img, "0.5 m", (14 + bar, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 160, 160), 1, cv2.LINE_AA)
        cv2.rectangle(img, (0, 0), (side - 1, H - 1), (70, 70, 70), 1)
        # text column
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
        if not self.lost:
            cv2.putText(img, f"about {metres:.1f} m of walking", (x0, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
            if self._wrong:
                cv2.putText(img, f"({steps} steps from here)", (x0, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        hint = self._hint() or ""
        y = 132
        cv2.putText(img, "next:", (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (170, 170, 170), 1, cv2.LINE_AA)
        line = ""
        for w_ in hint.split():                                        # wrap the hint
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
        cv2.putText(img, "green = route (bright = soon), red = goal", (x0, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (140, 140, 140), 1, cv2.LINE_AA)
        return img

    _big_map_shown = False
    _wall_pcs: dict = {}

    def _frame_pieces(self, j: int):
        """Wall pieces of recorded frame j (computed the first time they are needed, then kept)."""
        pcs = self._wall_pcs.get(j)
        if pcs is None:
            img = cv2.imread(str(self.frames[j].path))
            pcs = W.pieces(img) if img is not None else []
            if len(self._wall_pcs) > 20000:
                self._wall_pcs.clear()
            self._wall_pcs[j] = pcs
        return pcs

    def _draw_walls(self, img, scr, cur: int, th: float, side: int, H: int) -> float:
        """Walls on the map: the ones your camera sees now (bright, exact) and the ones the recorded frames around you and
        along the route ahead saw (dimmer). Every frame's walls are squared up to north-south / east-west by its own wall
        angle. Returns your heading, squared up by the walls you see."""
        Q = self._slam_P
        traj = self.frames[cur].trajectory
        near = [j for j in range(cur - MAP_WALL_BACK, cur + MAP_WALL_AHEAD + 1)
                if 0 <= j < len(Q) and self.frames[j].trajectory == traj]
        near += [j for j in (self.path or [])[:MAP_WALL_ROUTE] if j not in near]
        new = 0
        for j in near:                                               # recorded walls
            if j not in self._wall_pcs:
                if new >= MAP_WALL_NEW:                              # spread the first-time work over several frames
                    continue
                new += 1
            pcs = self._frame_pieces(j)
            if not pcs:
                continue
            h = W.snap_heading(float(Q[j, 2]), pcs)
            for line in W.to_world(pcs, float(Q[j, 0]), float(Q[j, 1]), h):
                p = scr(line).astype(np.int32)
                cv2.polylines(img, [p], False, (150, 150, 150), 2, cv2.LINE_AA)
        if self._live is not None and not self.lost:                 # what you see right now
            live = W.pieces(self._live)
            th = W.snap_heading(th, live)
            for line in W.to_world(live, float(Q[cur, 0]), float(Q[cur, 1]), th):
                p = scr(line).astype(np.int32)
                cv2.polylines(img, [p], False, (235, 235, 235), 3, cv2.LINE_AA)
        return th

    def _minimap_tile(self):
        """The recorded places around you (grey: where the drives went = where you can walk), the planned route (green,
        brighter = sooner), the goal (red), and you (white triangle) facing up. Drawn from the SLAM map: shapes are right
        locally, a few tens of cm off over several metres, so trust the next turns more than the far end."""
        Q = self._slam_P
        if Q is None or self.current is None or len(Q) != len(self.database):
            return None
        W, H, cx, cy = 320, 240, 160, 170
        scale = (cy - 12) / MINIMAP_M
        img = np.full((H, W, 3), 22, np.uint8)
        cur = int(self.current)
        th = float(Q[cur, 2]) + self.align_dx / T.TURN_PX * TURN_RAD     # your heading: the frame's, corrected by the view shift
        c, s_ = math.cos(th), math.sin(th)

        def scr(P):
            d = P[:, :2] - Q[cur, :2]
            fwd = d[:, 0] * c + d[:, 1] * s_
            left = -d[:, 0] * s_ + d[:, 1] * c
            return np.stack([cx - left * scale, cy - fwd * scale], 1)

        near = np.nonzero(np.hypot(Q[:, 0] - Q[cur, 0], Q[:, 1] - Q[cur, 1]) < MINIMAP_M * 1.6)[0]
        pts = scr(Q[near]).astype(int)
        r_free = max(3, int(0.07 * scale))
        for x, y in pts:                                                 # walkable: everywhere a drive went
            cv2.circle(img, (int(x), int(y)), r_free, (58, 58, 58), -1)
        route = [v for v in self.path[:160]] if self.path else []
        if len(route) >= 2 and not self.lost:
            rp = scr(Q[route]).astype(int)
            k = len(rp)
            for i in range(k - 1, 0, -1):
                t = 1.0 - min(1.0, i / 60.0)
                col = (int(60 + 50 * t), int(120 + 110 * t), int(60 + 50 * t))
                cv2.line(img, tuple(map(int, rp[i - 1])), tuple(map(int, rp[i])), col, 5 if i < 25 else 3, cv2.LINE_AA)
        if self.goal is not None and 0 <= self.goal < len(Q):
            g = scr(Q[[self.goal]])[0]
            if 0 <= g[0] < W and 0 <= g[1] < H:
                cv2.circle(img, (int(g[0]), int(g[1])), 8, (60, 60, 235), -1, cv2.LINE_AA)
            else:                                                        # off the map: arrow on the edge towards it
                v = g - np.array([cx, cy]); v = v / (np.linalg.norm(v) + 1e-9)
                tip = np.array([cx, cy]) + v * 100
                cv2.arrowedLine(img, tuple((np.array([cx, cy]) + v * 70).astype(int)), tuple(tip.astype(int)),
                                (60, 60, 235), 3, cv2.LINE_AA, tipLength=0.4)
        tri = np.array([[cx, cy - 11], [cx - 8, cy + 8], [cx + 8, cy + 8]], np.int32)
        cv2.fillPoly(img, [tri], (255, 255, 255) if not self.lost else (80, 80, 230), cv2.LINE_AA)
        bar = int(0.5 * scale)                                           # 0.5 m scale bar (= 2.5 maze cells)
        cv2.line(img, (10, H - 12), (10 + bar, H - 12), (160, 160, 160), 2)
        cv2.putText(img, "0.5 m", (14 + bar, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 160, 160), 1, cv2.LINE_AA)
        label = "lost -- route hidden" if self.lost else ("WRONG WAY -- back to the green line" if self._wrong else "follow the green line")
        return img, f"mini map · {label}", _TILE["lost" if (self.lost or self._wrong) else "ok"]

    def _highlight_tile(self):
        """Your live view with the part a route frame further ahead also sees boxed ("head here")."""
        if self._live is None:
            return None
        img = self._live.copy()
        h, w = img.shape[:2]
        kind, col, deg = self._go_angle()
        steer = getattr(self, "_steer", None)
        label = "no route frame in view"
        if steer is not None and self._qf is not None and not self.lost:
            target = steer[2]
            try:
                A, _ = T._inlier_points(self._qf, self._node_feats(target))
            except Exception:
                A = np.zeros((0, 3))
            if len(A) >= 4:
                x0, x1 = np.percentile(A[:, 0], [10, 90])
                y0, y1 = np.percentile(A[:, 1], [10, 90])
                cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), _GREEN, 3, cv2.LINE_AA)
                for x, y in A[:, :2]:
                    cv2.circle(img, (int(x), int(y)), 2, _GREEN, -1, cv2.LINE_AA)
                ahead = self.path.index(target) if target in self.path else 0
                label = f"head here ({ahead} steps ahead)"
                if kind == "FORWARD":           # walking: point the arrow at the box
                    cx = (x0 + x1) / 2
                    deg = float(np.clip((cx - w / 2) / (w / 2) * 45, -45, 45))
        if kind == "BACKWARD":
            cv2.putText(img, "REVERSE - keep facing this way", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, _BLUE, 2, cv2.LINE_AA)
            cv2.arrowedLine(img, (w // 2, h - 60), (w // 2, h - 8), _BLUE, 5, cv2.LINE_AA, tipLength=0.35)
            label = "REVERSE (hold DOWN) -- don't turn round"
        elif kind not in ("LOST", "GOAL"):
            colour = {"ok": _GREEN, "turn": _AMBER, "lost": _RED}[col]
            _arrow(img, (w // 2, h - 12), deg, min(h, w) * 0.28, colour, 4)
        elif kind == "LOST":
            label = "lost -- look around"
        return img, label, _TILE[col]

    def _render_panel(self):
        tiles = list(super()._render_panel())
        extra = []
        try:
            if MINIMAP and not self._big_map_shown:
                t = self._minimap_tile()
                if t is not None:
                    extra.append(t)
            if COMPASS:
                extra.append(self._compass_tile())
            if HIGHLIGHT:
                t = self._highlight_tile()
                if t is not None:
                    extra.append(t)
        except Exception as exc:          # guidance tiles must never break the run
            print("guidance tiles skipped:", exc)
        return extra + tiles

    def _build_graph(self, bounds, top_k):
        graph = super()._build_graph(bounds, top_k)
        if not SLAM:
            print("SLAM=0: route_agent graph only")
            return graph
        n = len(self.database)
        links = {(min(a, b), max(a, b)): (0, float(d.get("dx", 0.0)) if a < b else -float(d.get("dx", 0.0)))
                 for a, b, d in graph.edges(data=True)
                 if d.get("visual") and not d.get("same") and not d.get("ext")}
        cache = self._cache_dir / f"slam_v{SLAM_CACHE_VERSION}{R.CACHE_TAG}_{n}_{len(links)}.json"
        found, poses = None, None
        if cache.exists():
            try:
                data = json.loads(cache.read_text())
                found, poses = [tuple(x) for x in data["closures"]], np.array(data["poses"], float)
                print(f"slam: loaded the map and {len(found)} loop closures from {cache.name}")
            except Exception:
                found = None
        if found is None:
            t0 = time.time()
            print("slam: building the map of the maze (first run on this maze: a few minutes) ...", flush=True)
            D, P, Q, pairs = M.build(self.frames, self._node_feats, links, width=self._width)
            self._save_store()
            found = []
            for a, b in pairs:
                A, B = T._inlier_points(self._node_feats(a), self._node_feats(b))
                inl, dx, ls = T._scale_stats(A, B)
                found.append((int(a), int(b), int(inl), float(dx), float(ls)))
            poses = Q
            try:
                cache.write_text(json.dumps({"closures": found, "poses": np.round(Q, 4).tolist()}))
            except Exception as exc:
                print("slam: could not cache the map:", exc)
            print(f"slam: map built in {time.time() - t0:.0f}s")
        self._slam_P = poses
        added = skipped = 0
        Q = np.asarray(poses, float)
        if PRUNE_M > 0 and len(Q) == n:
            drop = [(a, b) for a, b, d in graph.edges(data=True) if a < b and d.get("visual") and not d.get("same")
                    and float(np.hypot(*(Q[a, :2] - Q[b, :2]))) > PRUNE_M]
            for a, b in drop:
                graph.remove_edge(a, b)
                if graph.has_edge(b, a):
                    graph.remove_edge(b, a)
            print(f"slam: dropped {len(drop)} links the map puts more than {PRUNE_M} m apart")
        support = self._closure_support(found) if SLAM_SUPPORT > 0 else [99] * len(found)
        unsupported = 0
        for (a, b, inl, dx, ls), sup in zip(found, support):
            if sup < SLAM_SUPPORT:
                unsupported += 1
                continue
            if inl < SLAM_MIN_INL or abs(ls) > R.LINK_MAX_DEPTH or graph.has_edge(a, b):
                skipped += 1
                continue
            w = R.LINK_WEIGHT + SLAM_LINK_EXTRA + 0.5 * _distance(float(self.database[a] @ self.database[b])) + R.LINK_DEPTH_COST * abs(ls)
            graph.add_edge(a, b, weight=w, visual=True, dx=dx, slam=True)
            graph.add_edge(b, a, weight=w, visual=True, dx=-dx, slam=True)
            added += 1
        print(f"slam: {added} new links between places the drives share added to the route graph "
              f"({unsupported} dropped: the frames around them do not match as well; "
              f"{skipped} skipped: too few matches, too different in distance, or already linked)")
        if SPOT and len(Q) == n:
            self._spot_links(graph, Q)
        if OVERLAP and len(Q) == n:
            self._overlap_links(graph, Q)
        return graph

    def _overlap_links(self, graph, Q) -> None:
        """Where the route doubles back on itself: the map puts two parts of the recordings within OVERLAP_M of each
        other, but the route graph has them far apart (the explorer looped away and came back). For each such place, the
        most alike-looking pair of frames around it is picture-checked; a clear match becomes a link, so the shortest
        route can cut straight across. Measured on maze 22 against the truth: 1 of 274 checked overlaps was false
        (through a wall); it was 0.94 m apart on the map and no neighbouring pair matched. So a link the map puts more
        than OVERLAP_PAIR_M apart also needs a neighbouring frame pair to match (0 false on maze 22). Cached per maze."""
        import networkx as nx
        from scipy.spatial import cKDTree
        n = len(Q)
        cache = self._cache_dir / f"slam_overlap_v2{R.CACHE_TAG}_{n}_{graph.number_of_edges()}_{OVERLAP_M:g}.json"
        found = None
        if cache.exists():
            try:
                found = [tuple(x) for x in json.loads(cache.read_text())]
            except Exception:
                found = None
        if found is None:
            t0 = time.time()
            print("slam: looking for places where the route doubles back on itself (once per maze) ...", flush=True)
            traj = np.array([f.trajectory for f in self.frames])
            blocks = {}
            for x, y in cKDTree(Q[:, :2]).query_pairs(OVERLAP_M):
                if traj[x] == traj[y] and abs(x - y) < OVERLAP_GAP:
                    continue
                blocks.setdefault((x // 6, y // 6), (x, y))
            near = {}
            far = []
            for x, y in blocks.values():
                if x not in near:
                    near[x] = nx.single_source_dijkstra_path_length(graph, x, cutoff=OVERLAP_GAP, weight="weight")
                if y not in near[x]:
                    far.append((x, y))
            W, Dv, found = OVERLAP_W, self.database, []
            for x, y in far:
                ia = np.arange(max(0, x - W), min(n, x + W + 1)); ia = ia[traj[ia] == traj[x]]
                ib = np.arange(max(0, y - W), min(n, y + W + 1)); ib = ib[traj[ib] == traj[y]]
                S = Dv[ia] @ Dv[ib].T
                best = None
                for p in np.argsort(-S.ravel())[:4]:                       # the most alike-looking pairs around it
                    u, v = int(ia[p // S.shape[1]]), int(ib[p % S.shape[1]])
                    inl, dx, ls = R.match_scale(self._node_feats(u), self._node_feats(v), self._width)
                    if best is None or inl > best[2]:
                        best = (u, v, int(inl), float(dx), float(ls))
                if best is not None and best[2] >= OVERLAP_MIN_INL:
                    found.append(best)
            # support: do neighbouring frame pairs match too (route_agent's own test for its links)?
            memo = {}

            def ok(x, y):
                key = (min(x, y), max(x, y))
                if key not in memo:
                    memo[key] = R.match_wide(self._node_feats(key[0]), self._node_feats(key[1]), self._width)[0] >= R.RUN_PAIR_MIN_INLIERS
                return memo[key]
            out = []
            for u, v, inl, dx, ls in found:
                sup = 0
                if float(np.hypot(*(Q[u, :2] - Q[v, :2]))) > OVERLAP_PAIR_M:      # only needed when the map has them apart
                    for direction in (1, -1):
                        cnt = 0
                        for d in range(-R.RUN_HALF, R.RUN_HALF + 1):
                            x, y = u + d, v + direction * d
                            if d == 0 or not (0 <= x < n and 0 <= y < n) or traj[x] != traj[u] or traj[y] != traj[v]:
                                continue
                            cnt += ok(x, y)
                        sup = max(sup, cnt)
                out.append((u, v, inl, dx, ls, sup))
            found = out
            self._save_store()
            try:
                cache.write_text(json.dumps(found))
            except Exception as exc:
                print("slam: could not cache the overlap links:", exc)
            print(f"slam: {len(far)} overlap places checked in {time.time() - t0:.0f}s")
        added = 0
        for u, v, inl, dx, ls, sup in found:
            if inl < OVERLAP_MIN_INL or abs(ls) > R.LINK_MAX_DEPTH or abs(dx) > OVERLAP_MAX_DX or graph.has_edge(u, v):
                continue
            if float(np.hypot(*(Q[u, :2] - Q[v, :2]))) > OVERLAP_PAIR_M and sup < 1:
                continue                     # far apart on the map and nothing around it matches: not trusted
            w = R.LINK_WEIGHT + SLAM_LINK_EXTRA + 0.5 * _distance(float(self.database[u] @ self.database[v])) + R.LINK_DEPTH_COST * abs(ls)
            graph.add_edge(u, v, weight=w, visual=True, dx=dx, overlap=True)
            graph.add_edge(v, u, weight=w, visual=True, dx=-dx, overlap=True)
            added += 1
        print(f"slam: {added} overlap links added (places where the route passes back near itself and the pictures match)")

    def _closure_support(self, found) -> list[int]:
        """For every SLAM closure: how many neighbouring frame pairs (+-RUN_HALF along both drives, same or opposite
        direction) match as well -- route_agent's test for its own links. A real place makes its neighbours match too;
        a look-alike seen from the other side of a wall does not. Measured on maze 22 against the truth: with >= 3 of
        them, none of the 16 closures that joined frames through a wall was left (165 of 553 kept). Cached."""
        n = len(self.database)
        cache = self._cache_dir / f"slam_support_v1{R.CACHE_TAG}_{n}_{len(found)}.json"
        if cache.exists():
            try:
                sup = json.loads(cache.read_text())
                if len(sup) == len(found):
                    return sup
            except Exception:
                pass
        t0 = time.time()
        print(f"slam: checking the neighbours of {len(found)} loop closures (once per maze) ...", flush=True)
        traj = [f.trajectory for f in self.frames]
        memo = {}

        def ok(x, y):
            key = (min(x, y), max(x, y))
            if key not in memo:
                memo[key] = R.match_wide(self._node_feats(key[0]), self._node_feats(key[1]), self._width)[0] >= R.RUN_PAIR_MIN_INLIERS
            return memo[key]

        sup = []
        for a, b, *_ in found:
            best = 0
            for direction in (1, -1):
                cnt = 0
                for d in range(-R.RUN_HALF, R.RUN_HALF + 1):
                    x, y = a + d, b + direction * d
                    if d == 0 or not (0 <= x < n and 0 <= y < n) or x == y or traj[x] != traj[a] or traj[y] != traj[b]:
                        continue
                    cnt += ok(x, y)
                best = max(best, cnt)
            sup.append(int(best))
        self._save_store()
        try:
            cache.write_text(json.dumps(sup))
        except Exception as exc:
            print("slam: could not cache the closure check:", exc)
        print(f"slam: closure neighbours checked in {time.time() - t0:.0f}s")
        return sup

    def _spot_links(self, graph, Q) -> None:
        """Frames the map puts on the same spot become links even when they face different ways (no picture can show
        that: a drive that went into a dead end comes back out facing the other way). Only where the map is accurate:
        inside one drive over a short stretch, or near a picture-verified link between two drives. Crossing one means
        turning on the spot, so it costs the turn."""
        from scipy.spatial import cKDTree
        t0 = time.time()
        n = len(Q)
        traj = np.array([f.trajectory for f in self.frames])
        pairs = set()
        for a, b in cKDTree(Q[:, :2]).query_pairs(SPOT_M):
            if traj[a] == traj[b] and SPOT_GAP < b - a <= SPOT_SPAN:
                pairs.add((a, b))
        within = len(pairs)
        if SPOT_ANCHOR > 0:
            W = int(SPOT_ANCHOR)
            anchors = {(a, b) for a, b, d in graph.edges(data=True)
                       if a < b and d.get("visual") and not d.get("same") and traj[a] != traj[b]}
            done = set()
            for a, b in sorted(anchors):
                key = (a // 4, b // 4)            # neighbouring anchors cover the same frames
                if key in done:
                    continue
                done.add(key)
                ia = np.arange(max(0, a - W), min(n, a + W + 1)); ia = ia[traj[ia] == traj[a]]
                ib = np.arange(max(0, b - W), min(n, b + W + 1)); ib = ib[traj[ib] == traj[b]]
                d = np.hypot(Q[ia, None, 0] - Q[None, ib, 0], Q[ia, None, 1] - Q[None, ib, 1])
                for x, y in zip(*np.nonzero(d < SPOT_M)):
                    u, v = int(ia[x]), int(ib[y])
                    pairs.add((min(u, v), max(u, v)))
        added = 0
        for a, b in pairs:
            if graph.has_edge(a, b):
                continue
            dyaw = float(M.wrap(Q[b, 2] - Q[a, 2]))          # + = b faces further LEFT than a
            if abs(math.degrees(dyaw)) < SPOT_MIN_DEG:
                continue
            w = SPOT_COST + abs(dyaw) / TURN_RAD
            dx = -dyaw / TURN_RAD * T.TURN_PX                 # route_agent's convention: + px = turn RIGHT
            graph.add_edge(a, b, weight=w, visual=True, spot=True, dx=dx)
            graph.add_edge(b, a, weight=w, visual=True, spot=True, dx=-dx)
            added += 1
        print(f"slam: {added} same-spot turn links (candidates: {within} inside one drive, {len(pairs) - within} near links "
              f"between drives) in {time.time() - t0:.1f}s -- each is checked by your camera when you turn there")

    # ------------------------------------------------------------------ live check of same-spot links
    _spot_key = None
    _spot_turned = 0.0
    _spot_frames = 0

    def _spot_watch(self, path: list[int]) -> bool:
        """The route turns round on the spot just ahead (a link the map guessed, no picture could confirm it).
        Once you have turned most of the way, the live view must match the far side within SPOT_WAIT frames;
        if it does not, the guess was wrong: drop it and re-plan. Returns True if it was dropped."""
        G = self.graph
        key = None
        for a, b in zip(path[:3], path[1:4]):
            if G.has_edge(a, b) and G[a][b].get("spot"):
                key = (a, b)
                break
        if key is None:
            self._spot_key = None
            return False
        if key != self._spot_key:
            self._spot_key, self._spot_turned, self._spot_frames = key, 0.0, 0
        a, b = key
        need = abs(G[a][b].get("dx", 0.0)) / T.TURN_PX * TURN_RAD
        if self._last_name in ("LEFT", "RIGHT"):
            self._spot_turned += self.px_per_press / T.TURN_PX * TURN_RAD
        if self._spot_turned >= 0.75 * need:
            self._spot_frames += 1
        if self._spot_frames <= SPOT_WAIT:
            return False
        gone = 0
        for x0, y0 in ((a, b), (b, a)):
            for x in range(x0 - 2, x0 + 3):
                if x not in G:
                    continue
                for y in [y for y, d in G[x].items() if d.get("spot") and abs(y - y0) <= 2]:
                    G.remove_edge(x, y)
                    gone += 1
        print(f"same-spot link {a} <-> {b}: the view after turning did not match -- dropped ({gone} edges), re-planning")
        self._notice, self._notice_n = "that turn-around did not check out -- new route", T.NOTICE_TICKS
        self._spot_key = None
        self._build_table()
        return True

    def _report_route(self) -> None:
        super()._report_route()
        if self._slam_P is None:
            return
        keep = {k: getattr(self, k) for k in ("_rs_node", "_rs_g", "_rs_path", "_route", "_route_goal", "_route_pos",
                                               "_jump_tick", "_last_jump")}
        try:
            route = list(self._route_from(self._starts[0])) if self._dist is not None else []
            for k, v in keep.items():          # drawing the map must not change what the route follower remembers
                setattr(self, k, v)
            Q = self._slam_P
            out = self._cache_dir / "slam_map.png"
            M.draw(Q, [f.trajectory for f in self.frames], out,
                   route=Q[route] if len(route) > 1 else None, goal=Q[self.goal] if 0 <= self.goal < len(Q) else None)
            jumps = sum(1 for a, b in zip(route[:-1], route[1:]) if self.graph[a][b].get("slam"))
            print(f"slam: route from the spawn to the goal: {max(0, len(route) - 1)} steps ({jumps} through SLAM links); "
                  f"map picture: {out}")
        except Exception as exc:
            print("slam: could not draw the map:", exc)


def guide_viewer():
    """The SDK viewer, plus the agent's big map in the empty space under the camera (beside the status column).
    Draws over the normal layout just before the window is shown; if anything goes wrong it shows the normal one."""
    from vis_nav_sdk import viewer as V

    class GuideViewer(V.Viewer):
        def update(self, obs, telemetry, agent):
            pg = self._pg
            if pg is None or not hasattr(agent, "big_map"):
                return super().update(obs, telemetry, agent)
            real_flip = pg.display.flip
            pg.display.flip = lambda *a, **k: None
            try:
                super().update(obs, telemetry, agent)
            finally:
                pg.display.flip = real_flip
            try:
                h, w = obs.image.shape[:2]
                view_w, view_h = w * self.scale, h * self.scale
                top_h, n_lines = 44, len(agent.hud())
                column_h = (2 * self._thumb[1] + 2 * 16 + 30) + V.GAP + (30 + 6 * 22 + 56)
                if n_lines:
                    column_h += V.GAP + 30 + 20 * n_lines + 8
                y = top_h + view_h + 24 + V.GAP
                free = top_h + max(view_h + 24, column_h) - y
                agent._big_map_shown = free >= 160
                if agent._big_map_shown:
                    img = agent.big_map(view_w, free)
                    self._card((V.PAD, y, view_w, free))
                    self._screen.blit(self._surface(img), (V.PAD, y))
            except Exception as exc:
                agent._big_map_shown = False
                if not getattr(self, "_warned", False):
                    print("big map skipped:", exc)
                    self._warned = True
            real_flip()

    return GuideViewer()


if __name__ == "__main__":
    parser = cli.parser(__doc__)
    parser.add_argument("--data", help="exploration data directory (default: download)")
    parser.add_argument("--subsample", type=int, default=1, help="keep every Nth frame")
    parser.add_argument("--n-clusters", type=int, default=128, help="VLAD codebook size")
    parser.add_argument("--top-k", type=int, default=100, help="unused (kept for the same command line)")
    args = parser.parse_args()

    challenge = cli.challenge(args)
    agent = SlamAgent(
        cli.exploration_data(args, args.data),
        n_clusters=args.n_clusters,
        subsample=args.subsample,
        top_k_shortcuts=args.top_k,
        cache_dir=Path("cache") / challenge.replace(":", "-"),
    )
    opts = cli.run_options(args)
    if opts.get("viewer") is True and MINIMAP:
        try:
            opts["viewer"] = guide_viewer()
        except Exception as exc:
            print("big map not available, using the normal viewer:", exc)
    run(agent, challenge, **opts)
