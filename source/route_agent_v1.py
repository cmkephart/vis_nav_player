"""
Route agent: the same camera-only tracker as tracking_agent.py, but the MAP is rebuilt so the route is real.

What was wrong before
---------------------
The maze reuses the same wall posters in many places. A single frame pair that "matches" is therefore often two
DIFFERENT places showing the same poster. Those false shortcuts made the goal look ~30 steps away from almost
anywhere, so the hints led you towards a place that does not connect to the goal.

What this file changes
----------------------
A visual link between two frames is only kept if it is part of an OVERLAP: when two drives really pass through the
same corridor, the frames next to the linked pair match each other as well, in a long run
(i-6..i+6 against j-6..j+6, in the same or the opposite direction). One matching poster gives a lone pair; a real
overlap gives a whole diagonal of matches. Only the diagonals become links (every verified pair in the run is
added, so the route can cross at any point of the overlap, not just at one frame).

Everything else (localisation, depth cue, press calibration, H key, hint wording) is inherited from
tracking_agent.py unchanged. Run it exactly like the tracking agent:

    uv run python source/route_agent_v1.py ...

The first start builds and caches the verified links (about 2-4 minutes). Later starts load them from cache/.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import os
import time
from pathlib import Path

import cli
import cv2
import networkx as nx
import numpy as np
from vis_nav_sdk import run

import tracking_agent_v1 as T
from tracking_agent_v1 import TrackingAgent, _distance, _ransac, _ratio_pairs, _scale_stats, match_scale, match_wide, rootsift


# ===============================================================================================================
# SETTINGS -- everything you may want to change between test runs is in THIS block.
# Two ways to change one:  (1) edit the default value here, or (2) set an environment variable of the same name for
# a single run, e.g. in PowerShell:   $env:LINK_LOOSENESS=3 ; uv run python source/route_agent_v1.py --local 24
# (clear it again with  Remove-Item Env:LINK_LOOSENESS).  Every run prints the settings that differ from the defaults.
# ===============================================================================================================
def _env(name, default):
    v = os.environ.get(name)
    if v is None:
        return default
    try:
        return type(default)(v) if not isinstance(default, bool) else v not in ("0", "", "false", "False")
    except ValueError:
        return default


# --- NEW in this version -------------------------------------------------------------------------------------
DIRECTIONAL_MOTION = _env("DIRECTIONAL_MOTION", 1)  # 1 = a FORWARD/BACKWARD key press moves the position estimate in the direction the recording was driven (fixes the estimate sliding the wrong way along parts of the maze that were recorded backwards). 0 = old symmetric guess
ROUTE_EXTEND = _env("ROUTE_EXTEND", 4)              # after a verified shortcut, also link this many following frames where both recordings made the same moves (0 = off). Stops the route sending you BACK to the link end after you take one step past it
JUMP_CONFIRM = _env("JUMP_CONFIRM", 2)              # a position jump to a far-away place must be seen in this many pictures in a row before it is believed (1 = believe at once; higher = fewer look-alike jumps but slower recovery when truly lost)
MATCH_RATIO = _env("MATCH_RATIO", 0.8)              # keypoint matching strictness (Lowe ratio). LOWER (0.7) = fewer, cleaner matches; HIGHER (0.85) = more matches, more false ones. Applies to everything
ACCEPT_TRACK = _env("ACCEPT_TRACK", 10)             # matches needed before the live picture counts as "the same place" while tracking (lower = more willing to trust weak matches)
SIFT_CONTRAST = _env("SIFT_CONTRAST", 0.04)         # keypoint detector threshold. LOWER (0.02) = MORE keypoints per picture (slower, finds more in blank walls); HIGHER (0.06) = fewer. Changing it rebuilds the feature cache and the shortcut cache once (several minutes), and each value keeps its own cache

# --- MODES  (switch whole behaviours on/off) ---------------------------------------------------------------
TRACKER = os.environ.get("TRACKER", "belief")       # "belief" (default) or "old" (the hard-threshold tracker)
NO_SHORTCUTS = os.environ.get("NO_SHORTCUTS", "0") == "1"   # 1 = use ONLY the recorded drives (no visual shortcuts at all): the safe baseline
LIVE_CHECK = os.environ.get("LIVE_CHECK", "0") == "1"   # 1 = also test each shortcut against the live view just before taking it (off: it re-routed you mid-walk)
BAN_AFTER_LOST = os.environ.get("BAN_AFTER_LOST", "0") == "1"  # 1 = ban a shortcut if you get lost right after crossing it (off: being lost there usually just means you are not turned the same way yet)
NARROW_WINDOW = os.environ.get("NARROW_WINDOW", "0") == "1"   # 1 = look for your position only along the recordings (tried: it made you "lost" too often)

# --- SHORTCUTS  (more shortcuts = shorter routes but more risk of a wrong one; fewer = safer) --------------
LINK_LOOSENESS = int(os.environ.get("LINK_LOOSENESS", "1"))
LINK_MAX_DEPTH = _env("LINK_MAX_DEPTH", 0.9)      # a link whose two frames see the scene at very different SIZES (log2) are not at the same spot (0.9 = ~0.4 m apart): dropped
LINK_DEPTH_COST = _env("LINK_DEPTH_COST", 2.5)     # route cost added per unit of size difference: the walking you still have to do after crossing
LINK_WEIGHT = _env("LINK_WEIGHT", 2.0)         # route cost of crossing a verified link (a recorded step costs 1.0)
ROUTE_BACKWARD_COST = _env("ROUTE_BACKWARD_COST", 8.0) # walking backwards along a recording is blind (frames face the other way): last resort
JUMP_GAP = int(os.environ.get("JUMP_GAP", "0"))    # after taking a shortcut, you must make this many NET forward steps (0.15 m each) before the next one
LINK_CHECK_FAILS = _env("LINK_CHECK_FAILS", 6)      # a shortcut whose far side does not match the live view this many frames in a row is banned
BAN_SPAN = _env("BAN_SPAN", 2)              # a banned shortcut also removes its neighbours within this many frames at both ends

MATCH_THREADS = _env("MATCH_THREADS", 4)    # how many frames are compared with the live picture at the same time (uses several CPU cores; 1 = one at a time, the old way). More = faster steps; the answers are identical
AUTO_OPEN = _env("AUTO_OPEN", 1)            # 1 = learn from the recorded map which places are hard to match (big open areas: far-away walls give few keypoints) and count matches there for more. Measured once per maze (about 30-60 s the first time, then cached). 0 = every place judged by the same match counts
OPEN_REF = _env("OPEN_REF", 25.0)           # matches a well-textured place gives between neighbouring recorded frames. A place whose neighbours match with only 15 counts live matches double (up to OPEN_GAIN)
OPEN_IN_BELIEF = _env("OPEN_IN_BELIEF", 0)  # 1 = the boost also raises the probability of frames in hard-to-match places (found to let in more wrong fixes in lab tests); 0 = the boost is only used for the tracking/turn decisions
OPEN_GAIN = _env("OPEN_GAIN", 2.0)          # the most a live match count is boosted in a hard-to-match place (1 = no boost). HIGHER = trusts weak matches more in open areas but also lets look-alikes in
HINT_DX_MIN_INL = _env("HINT_DX_MIN_INL", 16)   # a sideways "turn RIGHT/LEFT" correction is only taken from the live picture if it shares at least this many matches with the recorded frame. With fewer (8-15) the measured sideways offset is unreliable: your last log showed "RIGHT about 20 presses" from 8-12 matches while you were on the right course. Below this, the hint follows the recorded route moves instead. LOWER = reacts to weak matches; HIGHER = turns only when sure
STEP_MIN_MS = _env("STEP_MIN_MS", 0)        # minimum time per step in milliseconds (0 = as fast as the code runs, ~6 steps/s now). IDLE steps (no key held) COUNT AS STEPS in the score: in your last log 43% of the steps were idle. A slower step (e.g. 250 = 4 steps/s) gives you more time to press the next key before an idle step is spent. Only the pace changes, not the route or the hints
VIEW_STEER = _env("VIEW_STEER", 1)          # 0 = off (hints come only from the recorded route). 1 = when the live picture shares many matches with a frame further along the route, steer by those keypoints (turn until they line up, then walk). 2 = same, and also while the position is only "weak". Strongest evidence wins; with fewer matches than VIEW_STEER_MIN_INL it falls back to the route hint
VIEW_STEER_MIN_INL = _env("VIEW_STEER_MIN_INL", 30)  # matches (after the geometric check) needed with a later route frame before its keypoints are used for steering. LOWER = steers in more places but trusts weaker matches (more false steering); HIGHER = rarely steers
MATCH_EFFORT = _env("MATCH_EFFORT", 2)    # ONE DIAL for how many frames are compared with the live picture each step: 1 = light (fastest), 2 = default, 3 = more, 4 = most (about +30% time per level). The four numbers below follow it unless you set them yourself. On the lab mazes level 2 gave the fewest wrong fixes; levels 3-4 only cost time
_EFFORT = {1: (24, 64, 14, 10), 2: (40, 96, 24, 16), 3: (60, 140, 36, 24), 4: (90, 200, 50, 32)}.get(MATCH_EFFORT, (40, 96, 24, 16))

# --- POSITION TRACKER  (how it decides where you are) ------------------------------------------------------
BELIEF_TOP = _env("BELIEF_TOP", _EFFORT[0])           # the most likely frames are always re-checked against the live picture
BELIEF_MAX_CAND = _env("BELIEF_MAX_CAND", _EFFORT[1])      # ...never more than this many frames per picture
BELIEF_VLAD = _env("BELIEF_VLAD", _EFFORT[3])          # ...plus this many whole-map look-alike candidates (when unsure, or every few pictures)
BELIEF_RANSAC = _env("BELIEF_RANSAC", _EFFORT[2])        # of those, the best-looking get the geometric check
BELIEF_SCALE = _env("BELIEF_SCALE", 5.0)        # a frame with m matches multiplies its probability by exp(m / BELIEF_SCALE)
BELIEF_BASE = _env("BELIEF_BASE", 2.0)         # ...a frame that was not checked counts like this (about 3 matches)
BELIEF_MOVE = _env("BELIEF_MOVE", 0.25)        # chance per key press that you moved to a neighbouring recorded frame
BELIEF_OK = _env("BELIEF_OK", 0.55)          # share of the probability within +-4 frames of the best one needed to say "tracking"
BELIEF_LOST = _env("BELIEF_LOST", 0.30)        # below this: "lost"
BELIEF_MIN_INL = _env("BELIEF_MIN_INL", 8)        # ...and the best frame needs at least this many matches
BELIEF_SWITCH = _env("BELIEF_SWITCH", 1.6)       # a frame in another place must be this many times as likely as the current one to take over
BELIEF_FAR_PRIOR = _env("BELIEF_FAR_PRIOR", 1e-3)   # a frame with less probability than this counts as 'not expected here'...
BELIEF_FAR_CAP = _env("BELIEF_FAR_CAP", 18.0)     # ...and one picture can only count it as if it had this many matches (several pictures in a row are needed)
BELIEF_WEAK_MAX = _env("BELIEF_WEAK_MAX", 12)      # pictures in a row that may be 'weak' before 'lost'

# --- GOAL  (finding the goal spot and the final approach) --------------------------------------------------
GOAL_CANDIDATES = _env("GOAL_CANDIDATES", 8)       # ranked places kept; the N key moves to the next one
GOAL_VOTE_MIN = _env("GOAL_VOTE_MIN", 30)        # a frame only votes for the goal if it has at least this many geometrically consistent matches with a goal photo
GOAL_RANSAC_TOP = _env("GOAL_RANSAC_TOP", 40)      # goal search: per goal view, this many best-looking frames get the geometric + layout check
GOAL_REFINE_COST = _env("GOAL_REFINE_COST", 12.0)   # after the vote, frames within this route cost of the chosen place are compared with the goal photos again...
GOAL_REFINE_MAX = _env("GOAL_REFINE_MAX", 80)      # ...(at most this many)
GOAL_REFINE_INL = _env("GOAL_REFINE_INL", 30)      # ...a frame must share this many matches with a goal photo, with the view lined up (|shift| <= GOAL_REFINE_DX px)
GOAL_REFINE_DX = _env("GOAL_REFINE_DX", 50)
GOAL_FINAL_MIN = _env("GOAL_FINAL_MIN", 18)       # final approach: the live view must share this many matches with a goal photo
GOAL_FINAL_DX = _env("GOAL_FINAL_DX", 45)        # ...and be lined up with it within this many px before the distance advice is given
GOAL_FINAL_SURE = _env("GOAL_FINAL_SURE", 30)      # ...and this many before it says 'this is the spot'
GOAL_FINAL_FRAMES = _env("GOAL_FINAL_FRAMES", 5)     # ...averaged over this many frames
GOAL_FINAL_OK = _env("GOAL_FINAL_OK", 0.06)      # within this many metres by the size cue = "this is the spot"
GOAL_SEEN_MIN = _env("GOAL_SEEN_MIN", 20)        # live view must match a goal photo with at least this many (layout-checked) matches = "at the goal"
GOAL_CHECK_STEPS = _env("GOAL_CHECK_STEPS", 8)      # ...only checked when the route has at most this many real steps left
WRONG_KEY = _env("WRONG_KEY", "n")           # press N when you are at the spot and it is NOT the goal

# ===============================================================================================================

_POOL = None


def _pool():
    global _POOL
    if _POOL is None:
        from concurrent.futures import ThreadPoolExecutor
        _POOL = ThreadPoolExecutor(max_workers=max(2, MATCH_THREADS))
    return _POOL


# apply the global matching settings to the shared matching code
T.RATIO = MATCH_RATIO
T.ACCEPT_TRACK = ACCEPT_TRACK
if abs(SIFT_CONTRAST - 0.04) > 1e-9:
    T._SIFT = cv2.SIFT_create(contrastThreshold=SIFT_CONTRAST)
    T.CACHE_TAG = f"c{SIFT_CONTRAST:g}"
CACHE_TAG = T.CACHE_TAG


# ----------------------------------------------------------------------------- belief tracker (position as a spread of
# probability over the recorded frames, updated by every picture and by your key presses)

# ----------------------------------------------------------------------------- tunable values
# One dial for how many shortcuts between recordings are accepted (more shortcuts = shorter routes, a little more
# risk of a wrong one). Change it with  $env:LINK_LOOSENESS=3  in PowerShell before the run, or edit the default here.
#   1 = strict (default, the version that worked for you)   2 = more links   3 = most links
_LEVELS = {            # candidates/frame, first-pair matches, neighbour-pair matches, supporting pairs, panel strips
    1: (12, 25, 15, 4, 5),
    2: (20, 22, 12, 3, 5),
    3: (30, 20, 10, 3, 4),
}
CAND_PER_NODE, SEED_MIN_INLIERS, RUN_PAIR_MIN_INLIERS, RUN_MIN_SUPPORT, _STRIPS = _LEVELS.get(LINK_LOOSENESS, _LEVELS[2])
CAND_MIN_GAP = 30         # ...ignoring frames this close in the recording (they are trivially similar)
CAND_MIN_SIM = 0.0        # ...and look-alikes with a VLAD similarity below this
RUN_HALF = 6              # the frames within +-this many steps of both ends are checked as well
ROUTE_LINK_RETRIES = 3    # a link you keep failing to cross is dropped after this many arrivals (the live check below usually acts first)
GOAL_CLUSTER = 3          # a real place makes the frames within +-this many steps match as well
GOAL_CAP = 60             # one frame counts at most this many matches towards a cluster
GOAL_SPAN = 12            # frames of the same drive within this distance count as the same place for the four goal photos
GOAL_VIEW_CAP = 80        # one goal photo contributes at most this much
GOAL_VIEW_MIN = 15        # a goal photo 'agrees' with a place if it contributes at least this much there
GOAL_VIEW_BONUS = 25      # extra score per additional goal photo that agrees
GOAL_REJECT_COST = 25.0   # places this close (route cost) to a rejected goal are the same place and are skipped
GOAL_VERSION = 5          # bump to forget cached goal votes
GOAL_SCALE_PER_STEP = 0.35  # picture-size change (log2) per 0.15 m step: how the size of the matches tells how far from the goal spot a frame is
GOAL_MIN_CLUSTER = 40     # a cluster weaker than this is not believed over the VLAD guess
LAST_JUMP_WINDOW = 25     # if you get lost within this many frames of crossing a shortcut, that shortcut is banned
LINKS_VERSION = 3         # bump to force the cache to be rebuilt
# -----------------------------------------------------------------------------------------------


def build_verified_links(n, database, feats, traj, log=print):
    """Return {(i, j): (inliers, dx)} (i < j) of links that are part of a real overlap.

    n: number of frames; database: (n, d) unit VLAD vectors; feats(i) -> (pts, desc); traj[i]: drive of frame i.
    """
    t0 = time.time()
    memo: dict[tuple[int, int], tuple[int, float]] = {}

    def m(i: int, j: int, width: float) -> tuple[int, float]:
        key = (i, j) if i < j else (j, i)
        if key not in memo:
            r = match_wide(feats(key[0]), feats(key[1]), width)
            memo[key] = r
        inl, dx = memo[key]
        return (inl, dx) if i < j else (inl, -dx)

    sim = database @ database.T
    np.fill_diagonal(sim, -2)
    for i in range(n):
        sim[i, max(0, i - CAND_MIN_GAP) : i + CAND_MIN_GAP + 1] = -2
    seeds = set()
    for i in range(n):
        for j in np.argpartition(-sim[i], CAND_PER_NODE)[:CAND_PER_NODE]:
            if sim[i, j] > CAND_MIN_SIM:
                seeds.add((min(i, int(j)), max(i, int(j))))
    log(f"route links: {len(seeds)} candidate pairs ({time.time() - t0:.0f}s)")

    width = 320.0
    links: dict[tuple[int, int], tuple[int, float]] = {}
    ordered = sorted(seeds)
    covered: set[tuple[int, int]] = set()
    for k, (i, j) in enumerate(ordered):
        if k and k % 3000 == 0:
            log(f"  checked {k}/{len(ordered)} pairs, {len(links)} links so far ({time.time() - t0:.0f}s)")
        if (i, j) in covered:
            continue
        inl, dx = m(i, j, width)
        if inl < SEED_MIN_INLIERS:
            continue
        best: list[tuple[int, int, int, float]] = []
        for direction in (1, -1):               # same direction of travel, or the other drive going the opposite way
            ok: list[tuple[int, int, int, float]] = []
            for d in range(-RUN_HALF, RUN_HALF + 1):
                a, b = i + d, j + direction * d
                if not (0 <= a < n and 0 <= b < n) or a == b or traj[a] != traj[i] or traj[b] != traj[j]:
                    continue
                if d == 0:
                    ok.append((a, b, inl, dx))
                    continue
                inl2, dx2 = m(a, b, width)
                if inl2 >= RUN_PAIR_MIN_INLIERS:
                    ok.append((a, b, inl2, dx2))
            if len(ok) > len(best):
                best = ok
        if len(best) >= RUN_MIN_SUPPORT:
            for a, b, inl2, dx2 in best:
                key = (a, b) if a < b else (b, a)
                links[key] = (inl2, dx2 if a < b else -dx2)
                covered.add(key)
    log(f"route links: {len(links)} verified pairs kept ({time.time() - t0:.0f}s)")
    return links


class RouteAgent(TrackingAgent):
    def _build_graph(self, bounds, top_k: int) -> nx.DiGraph:
        self._starts = [int(s0) for s0, _ in bounds]
        n = len(self.database)
        graph = nx.DiGraph()
        graph.add_nodes_from(range(n))

        # 1. recorded steps (walking a FORWARD step backwards is blind, so it is expensive)
        for start, end in bounds:
            for i in range(start, end - 1):
                act = self.frames[i].action
                fw, bw = T.TEMPORAL_WEIGHT, T.TEMPORAL_WEIGHT
                if act == "FORWARD":
                    bw = ROUTE_BACKWARD_COST
                elif act == "BACKWARD":
                    fw = ROUTE_BACKWARD_COST
                graph.add_edge(i, i + 1, weight=fw)
                graph.add_edge(i + 1, i, weight=bw)

        probe = cv2.imread(str(self.frames[0].path))
        self._width = float(probe.shape[1]) if probe is not None else 640.0

        # 2. "same pose again" links inside one drive (the explorer wiggled and came back to the same view)
        rot_p = np.zeros(n + 1, int)
        fwd_p = np.zeros(n + 1, int)
        for k, f in enumerate(self.frames):
            rot_p[k + 1] = rot_p[k] + (f.action == "RIGHT") - (f.action == "LEFT")
            fwd_p[k + 1] = fwd_p[k] + (f.action == "FORWARD") - (f.action == "BACKWARD")
        same = 0
        for start, end in bounds:
            for i in range(start, end):
                for j in range(i + 2, min(end, i + T.SAME_POSE_SPAN + 1)):
                    if rot_p[j] != rot_p[i] or fwd_p[j] != fwd_p[i]:
                        continue
                    inl, dx = T.match(self._node_feats(i), self._node_feats(j))
                    if inl >= T.SAME_POSE_MIN_INLIERS and abs(dx) <= T.SAME_POSE_MAX_SHIFT:
                        graph.add_edge(i, j, weight=T.SAME_POSE_WEIGHT, visual=True, same=True, dx=dx)
                        graph.add_edge(j, i, weight=T.SAME_POSE_WEIGHT, visual=True, same=True, dx=-dx)
                        same += 1

        # 3. verified overlaps between drives / different parts of a drive (cached)
        cache = self._cache_dir / (
            f"route_links_v{LINKS_VERSION}{CACHE_TAG}_{n}_{CAND_PER_NODE}_{SEED_MIN_INLIERS}_{RUN_HALF}_{RUN_PAIR_MIN_INLIERS}_{RUN_MIN_SUPPORT}_{_STRIPS}.json"
        )
        links = None
        if cache.exists():
            try:
                links = {(a, b): (inl, dx) for a, b, inl, dx in json.loads(cache.read_text())}
                print(f"route links: loaded {len(links)} verified pairs from {cache.name}")
            except Exception:
                links = None
        if links is None:
            traj = [f.trajectory for f in self.frames]
            links = build_verified_links(n, self.database, self._node_feats, traj)
            self._save_store()
            try:
                self._cache_dir.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps([[int(a), int(b), int(i), float(d)] for (a, b), (i, d) in links.items()]))
            except Exception as exc:
                print("could not cache links:", exc)
        too_far = 0
        for (a, b), (inl, dx) in links.items():
            try:
                _, _, ls = match_scale(self._node_feats(a), self._node_feats(b))
            except Exception:
                ls = 0.0
            if abs(ls) > LINK_MAX_DEPTH:                 # same view but a different distance from the scene: a different spot
                too_far += 1
                continue
            w = LINK_WEIGHT + 0.5 * _distance(float(self.database[a] @ self.database[b])) + LINK_DEPTH_COST * abs(ls)
            graph.add_edge(a, b, weight=w, visual=True, dx=dx)
            graph.add_edge(b, a, weight=w, visual=True, dx=-dx)
        if too_far:
            print(f"route links: dropped {too_far} of {len(links)} (the two frames are at clearly different distances from the scene)")
        links = {k: v for k, v in links.items() if graph.has_edge(k[0], k[1])}
        ext = 0
        if ROUTE_EXTEND > 0:
            # after crossing a verified link both drives made the SAME moves for a while: the frames that follow are the same
            # places too (even when the pictures there are too plain to match). Without this, one step past the link end the
            # route told you to walk back to the link.
            tr = [f.trajectory for f in self.frames]
            act = [f.action for f in self.frames]
            for (a, b) in list(links):
                w = graph[a][b]["weight"]
                for sgn in (1, -1):
                    for k in range(1, ROUTE_EXTEND + 1):
                        a2, b2 = a + sgn * k, b + sgn * k
                        if not (0 <= a2 < n and 0 <= b2 < n) or tr[a2] != tr[a] or tr[b2] != tr[b]:
                            break
                        ia, ib = (a2 - 1, b2 - 1) if sgn == 1 else (a2, b2)    # the action taken between frames k-1 and k
                        if act[ia] != act[ib] or act[ia] not in ("FORWARD", "BACKWARD", "RIGHT", "LEFT"):
                            break
                        if not graph.has_edge(a2, b2):
                            graph.add_edge(a2, b2, weight=w + 0.3 * k, visual=True, dx=0.0, ext=True)
                            graph.add_edge(b2, a2, weight=w + 0.3 * k, visual=True, dx=0.0, ext=True)
                            ext += 1
            print(f"route links: {ext} extra links where both drives made the same moves after a verified link")
        print(f"graph: {n} nodes, {graph.number_of_edges()} directed edges ({same} same-pose links, "
              f"{len(links)} verified overlap pairs)")
        if NO_SHORTCUTS:
            drop = [(u, v) for u, v, d in graph.edges(data=True) if d.get("visual") and not d.get("same")]
            graph.remove_edges_from(drop)
            for a in self._starts:                      # every drive began at the spawn: those first frames are the same place
                for b in self._starts:
                    if a != b:
                        graph.add_edge(a, b, weight=0.3, visual=True, same=True, dx=0.0)
            print(f"NO_SHORTCUTS=1: removed {len(drop)} shortcut edges, the route follows the recordings only")
        return graph


    # ------------------------------------------------------------------ route with a gap between shortcuts
    # State = (node, real steps walked since the last shortcut, capped at JUMP_GAP). A shortcut may only be taken in the
    # capped state, so the route can never chain shortcut after shortcut (look-alike places link to each other, and
    # similarity is not transitive). The cost-to-goal of every state is computed ONCE before the sim (and again only
    # if a shortcut gets banned); during the run the next move is just read from that table.
    _dist = None
    _rs_node = None
    _rs_g = 0
    _rs_path: list = []
    _route: list = []
    _route_goal = -1
    _route_pos: dict = {}
    _tick = 0
    _jump_tick = -10**9
    _last_jump = None
    _fail_key = None
    _fails = 0
    _goal_seen = False
    _goal_feats: list = []

    def _build_table(self) -> None:
        t0 = time.time()
        G, K, n = self.graph, JUMP_GAP + 1, len(self.database)
        dist = np.full(n * K, np.inf)
        heap = []
        for g in range(K):
            dist[self.goal * K + g] = 0.0
            heap.append((0.0, self.goal * K + g))
        heapq.heapify(heap)
        while heap:
            d, s = heapq.heappop(heap)
            if d > dist[s]:
                continue
            v, gp = divmod(s, K)
            for u, _, data in G.in_edges(v, data=True):
                if data.get("same"):
                    gs = (gp,)
                elif data.get("visual"):
                    if gp != 0:
                        continue
                    gs = (JUMP_GAP,)
                else:
                    dl = self._edge_delta(u, v)
                    gs = [g for g in range(K) if min(max(g + dl, 0), JUMP_GAP) == gp]
                nd = d + data["weight"]
                for g in gs:
                    t = u * K + g
                    if nd < dist[t]:
                        dist[t] = nd
                        heapq.heappush(heap, (nd, t))
        self._dist = dist
        self._rs_node, self._rs_path = None, []
        self._route, self._route_pos = [], {}
        print(f"route table: {n * K} states in {time.time() - t0:.1f}s (a shortcut needs {JUMP_GAP} net forward steps since the last one; walking back and forth does not count)")

    _deltas: dict = {}

    def _edge_delta(self, u: int, v: int) -> int:
        """Progress made by a recorded step: +1 for a step FORWARD, -1 for walking one back, 0 for turning on the spot.
        (Counting plain steps let the route shuffle back and forth to 'use up' the gap before a shortcut.)"""
        key = (u, v)
        d = self._deltas.get(key)
        if d is None:
            act = self._edge_action(u, v)
            d = 1 if act == "FORWARD" else (-1 if act == "BACKWARD" else 0)
            self._deltas[key] = d
        return d

    def _next_g(self, g: int, data: dict, u: int, v: int) -> int | None:
        if data.get("same"):
            return g
        if data.get("visual"):
            return 0 if g >= JUMP_GAP else None
        return min(max(g + self._edge_delta(u, v), 0), JUMP_GAP)

    def _route_from(self, node: int) -> list[int]:
        if self._dist is None:
            return super()._route_from(node)
        K = JUMP_GAP + 1
        if node != self._rs_node:
            g = JUMP_GAP
            p = self._rs_path
            if self._rs_node is not None:
                if len(p) >= 2 and p[0] == self._rs_node and p[1] == node:
                    e = self.graph.get_edge_data(p[0], p[1]) or {}
                    g = self._next_g(self._rs_g, e, p[0], p[1])
                    g = JUMP_GAP if g is None else g
                    if e.get("visual") and not e.get("same"):
                        self._jump_tick, self._last_jump = self._tick, (p[0], p[1])
                elif abs(node - self._rs_node) <= 3 and self.frames[node].trajectory == self.frames[self._rs_node].trajectory:
                    g = self._rs_g
            self._rs_node, self._rs_g = node, g
        # keep following the route that was already planned while you are on it (no flip-flopping between two plans)
        if self._route and self._route_goal == self.goal:
            k = self._route_pos.get(node)
            if k is not None:
                suffix = self._route[k:]
                self._rs_path = suffix
                return suffix
        G = self.graph
        cur, g, path = node, self._rs_g, [node]
        if not np.isfinite(self._dist[cur * K + g]):
            self._rs_path = [node]
            return super()._route_from(node)
        for _ in range(6000):
            if cur == self.goal:
                break
            best = None
            for v, data in G[cur].items():
                ng = self._next_g(g, data, cur, v)
                if ng is None:
                    continue
                c = data["weight"] + self._dist[v * K + ng]
                if best is None or c < best[0]:
                    best = (c, v, ng)
            if best is None or not np.isfinite(best[0]):
                break
            _, cur, g = best
            path.append(cur)
        if cur != self.goal:
            self._rs_path = [node]
            return super()._route_from(node)
        self._rs_path = path
        self._route, self._route_goal = path, self.goal
        self._route_pos = {}
        for i_, n_ in enumerate(path):
            self._route_pos.setdefault(n_, i_)
        return path

    def _graph_changed(self) -> None:
        if self._dist is not None:
            self._build_table()

    def _ban_link(self, a: int, b: int, why: str) -> None:
        G, gone = self.graph, 0
        for x0, y0 in ((a, b), (b, a)):
            for x in range(x0 - BAN_SPAN, x0 + BAN_SPAN + 1):
                if x not in G:
                    continue
                for y in [y for y, d in G[x].items() if d.get("visual") and not d.get("same") and abs(y - y0) <= BAN_SPAN]:
                    G.remove_edge(x, y)
                    gone += 1
        print(f"shortcut {a} <-> {b} banned ({why}); {gone} edges removed, re-planning")
        self._fail_key, self._fails, self._last_jump = None, 0, None
        self._build_table()
        self.path = self._route_from(self.current)

    def _pre_hint(self, qf) -> None:
        self._tick += 1
        # 2. the shortcut about to be taken: does the live view match the frame on its far side?
        if LIVE_CHECK and self.current is not None and not self.lost and len(self.path) >= 2 and self._dist is not None:
            a, b = self.path[0], self.path[1]
            e = self.graph.get_edge_data(a, b) or {}
            if e.get("visual") and not e.get("same") and self.match_inliers >= T.ACCEPT_TRACK:
                if self._fail_key != (a, b):
                    self._fail_key, self._fails = (a, b), 0
                # only a fair test counts: the live view must pass the same strict test against the near side (a)
                # that it is then asked to pass against the far side (b); otherwise the test says nothing
                inl_a, _ = match_wide(qf, self._node_feats(a), self._live_width)
                if inl_a > 0:
                    inl_b, _ = match_wide(qf, self._node_feats(b), self._live_width)
                    self._fails = 0 if inl_b > 0 else self._fails + 1
                if self._fails >= LINK_CHECK_FAILS:
                    self._ban_link(a, b, "the live view does not match the far side")
                    return
        # 3. lost right after crossing a shortcut: it was a false one
        if BAN_AFTER_LOST and self.lost and self._last_jump is not None and self._tick - self._jump_tick <= LAST_JUMP_WINDOW:
            a, b = self._last_jump
            self._ban_link(a, b, "got lost right after crossing it")

    # ------------------------------------------------------------------ belief tracker
    def _match_baseline(self) -> np.ndarray:
        """For every recorded frame: how many matches it typically shares with its recorded neighbours (+-2, +-4 steps).
        Textured corridors give 40+, big open areas (far-away walls) give 10-25. Used to judge a LIVE match count relative to
        what this place can give. Measured once and cached next to the other caches."""
        n = len(self.database)
        path = self._cache_dir / f"match_base_v1{CACHE_TAG}_{n}.npy"
        if path.exists():
            try:
                b = np.load(path)
                if len(b) == n:
                    return b
            except Exception:
                pass
        t0 = time.time()
        traj = [f.trajectory for f in self.frames]
        raw = np.zeros(n)
        for i in range(n):
            vals = []
            for d in (-4, -2, 2, 4):
                j = i + d
                if 0 <= j < n and traj[j] == traj[i]:
                    a_, b_ = _ratio_pairs(self._node_feats(i), self._node_feats(j))
                    vals.append(_scale_stats(*_ransac(a_, b_), None)[0] if len(a_) >= 12 else 0)
            raw[i] = float(np.median(vals)) if vals else OPEN_REF
        sm = np.array([np.median(raw[max(0, i - 6): i + 7]) for i in range(n)])
        sm = np.clip(sm, 8.0, 80.0)
        try:
            np.save(path, sm)
        except Exception:
            pass
        print(f"match baseline: measured {n} frames in {time.time() - t0:.0f}s (median {np.median(sm):.0f} matches between neighbours)")
        return sm

    def _gain(self, j: int) -> float:
        g = getattr(self, "_open_gain", None)
        return 1.0 if g is None else float(g[j])

    def _belief_setup(self) -> None:
        import scipy.sparse as sp
        n = len(self.database)
        traj = [f.trajectory for f in self.frames]
        rows, cols, vals = [], [], []
        for i in range(n):
            for d, w in ((1, 1.0), (2, 0.3)):
                for j in (i - d, i + d):
                    if 0 <= j < n and traj[j] == traj[i]:
                        rows.append(i); cols.append(j); vals.append(w)
        for u, v, d in self.graph.edges(data=True):
            if d.get("visual"):
                rows.append(u); cols.append(v); vals.append(0.5 if d.get("same") else 0.25)
        K = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
        norm = np.asarray(K.sum(1)).ravel()
        norm[norm == 0] = 1.0
        self._bel_K = (sp.diags(1.0 / norm) @ K).tocsr()
        self._bel_K_T = self._bel_K.T.tocsr()
        # direction-aware motion: dir[i] = +1 if a FORWARD key press moves from frame i to frame i+1 (it was recorded driving
        # forward), -1 if the recording there was driven backwards, 0 if unknown (turning on the spot)
        acts = [f.action for f in self.frames]
        dirs = np.zeros(n, int)
        for i in range(n):
            for k in range(0, 7):
                j = i + k
                if j < n and traj[j] == traj[i] and acts[j] in ("FORWARD", "BACKWARD"):
                    dirs[i] = 1 if acts[j] == "FORWARD" else -1
                    break
            else:
                for k in range(1, 7):
                    j = i - k
                    if j >= 0 and traj[j] == traj[i] and acts[j] in ("FORWARD", "BACKWARD"):
                        dirs[i] = 1 if acts[j] == "FORWARD" else -1
                        break
        self._bel_KT_dir = {}
        for name, sgn in (("FORWARD", 1), ("BACKWARD", -1)):
            rr, cc, vv = [], [], []
            for i in range(n):
                s = dirs[i] * sgn
                if s == 0:
                    for j in (i - 1, i + 1):
                        if 0 <= j < n and traj[j] == traj[i]:
                            rr.append(i); cc.append(j); vv.append(1.0)
                    continue
                for d, w in ((s, 1.0), (2 * s, 0.3), (-s, 0.12)):
                    j = i + d
                    if 0 <= j < n and traj[j] == traj[i]:
                        rr.append(i); cc.append(j); vv.append(w)
            for u, v, d_ in self.graph.edges(data=True):
                if d_.get("visual"):
                    rr.append(u); cc.append(v); vv.append(0.5 if d_.get("same") else 0.25)
            Kd = sp.csr_matrix((vv, (rr, cc)), shape=(n, n))
            nd = np.asarray(Kd.sum(1)).ravel()
            nd[nd == 0] = 1.0
            self._bel_KT_dir[name] = (sp.diags(1.0 / nd) @ Kd).T.tocsr()
        b = np.zeros(n)
        for s0 in getattr(self, "_starts", [0]):
            b[s0 : s0 + T.START_NODES] = 1.0
        self._bel = b / b.sum()
        self._bel_n = 0
        self._open_gain = None
        if AUTO_OPEN:
            base = self._match_baseline()
            self._open_gain = np.clip(OPEN_REF / base, 1.0, OPEN_GAIN)

    def _belief_predict(self, name: str, ticks: int) -> None:
        m = BELIEF_MOVE if name in ("FORWARD", "BACKWARD", "LEFT", "RIGHT") else 0.02
        b = self._bel
        KT = self._bel_KT_dir.get(name) if DIRECTIONAL_MOTION else None
        if KT is None:
            KT = self._bel_K_T
        for _ in range(max(1, int(ticks))):
            b = (1.0 - m) * b + m * (KT @ b)
        self._bel = b / b.sum()

    def _localise(self, image: np.ndarray) -> None:
        if TRACKER != "belief":
            return super()._localise(image)
        if T.LIVE_IMAGE_IS_RGB:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        self._live_width = float(image.shape[1])
        qf = rootsift(image)
        if getattr(self, "_bel", None) is None:
            self._belief_setup()
        n = len(self.database)
        self._bel_n += 1
        self._lost_ticks = self._lost_ticks + 1 if (self.lost or self.weak > 0) else 0
        self._belief_predict(self._last_name, getattr(self, "_obs_ticks", 1))
        b = self._bel
        prev = self.current
        deep = self._force_deep
        self._force_deep = False
        order = np.argsort(-b)
        conf_before = float(b[order[0]])
        # --- which frames to compare with the live picture
        cand = [int(j) for j in order[:BELIEF_TOP]]
        if prev is not None and not self.lost:
            cand += [int(j) for j in self.path[1 : 1 + T.FAST_AHEAD + 1]]      # the next route frames (cheap, usually right)
        self._qv = None
        if self.lost or self.weak > 0 or deep or conf_before < 0.5 or self._bel_n % 4 == 0 or prev is None:
            vl = getattr(self.extractor, "_vlad", None)
            qv = vl(qf[1] if len(qf[1]) else None) if vl is not None else self.extractor.extract(image)
            self._qv = qv
            k = T.DEEP_TOPK if deep else BELIEF_VLAD
            cand += [int(j) for j in np.argsort(-(self.database @ qv))[:k]]
            if prev is None:
                cand += [s0 + k2 for s0 in getattr(self, "_starts", []) for k2 in range(T.START_NODES)]
        if self.lost or self.weak > 0:
            for m_ in [int(order[0])] + ([int(prev)] if prev is not None else []):
                cand += [int(j) for j in self._window_nodes(m_)]
        cand = list(dict.fromkeys(cand))
        if len(cand) > BELIEF_MAX_CAND and not deep:
            cand = sorted(cand, key=lambda j: -b[j])[:BELIEF_MAX_CAND]
        # --- compare
        feats_c = [self._node_feats(j) for j in cand]            # (loaded here, on one thread: the cache is not thread safe)
        if MATCH_THREADS > 1 and len(cand) > 4:
            outs = list(_pool().map(lambda f: _ratio_pairs(qf, f), feats_c))
        else:
            outs = [_ratio_pairs(qf, f) for f in feats_c]
        pre = [(len(o[0]), j, o[0], o[1]) for j, o in zip(cand, outs)]
        keep = {t[1] for t in sorted(pre, key=lambda t: -t[0])[: (T.DEEP_TOPK if deep else BELIEF_RANSAC)]}
        keep.add(int(order[0]))
        if prev is not None:
            keep.add(int(prev))
        lik = np.full(n, BELIEF_BASE)
        res: dict[int, tuple[int, float, float]] = {}
        todo = [t for t in pre if t[1] in keep and t[0] >= 12]
        if MATCH_THREADS > 1 and len(todo) > 3:
            ran = dict(zip((t[1] for t in todo), _pool().map(lambda t: _scale_stats(*_ransac(t[2], t[3]), None), todo)))
        else:
            ran = {t[1]: _scale_stats(*_ransac(t[2], t[3]), None) for t in todo}
        for cnt, j, a_, b_ in pre:
            if j not in keep:
                continue
            if cnt >= 12:
                inl, dx, ls = ran[j]
                res[j] = (inl, dx, ls)
                fit = inl * float(np.exp(-0.5 * (ls / T.SCALE_SIGMA) ** 2)) if inl >= T.ACCEPT_TRACK else inl
                cap = BELIEF_FAR_CAP if b[j] < BELIEF_FAR_PRIOR else 50.0     # a place we had no reason to expect must prove itself over several pictures
                lik[j] = max(0.7, float(np.exp(min(fit * (self._gain(j) if OPEN_IN_BELIEF else 1.0), cap) / BELIEF_SCALE)))
            else:
                res[j] = (0, 0.0, 0.0)
                lik[j] = 0.7
        b = b * lik
        b = np.maximum(b, 1e-7)
        b = b / b.sum()
        self._bel = b
        # --- decide
        top = int(np.argmax(b))
        if prev is not None and not self.lost and abs(top - prev) > 2 and b[top] < BELIEF_SWITCH * b[prev]:
            top = int(prev)                           # hysteresis: stay unless the new place is clearly more likely
        lo, hi = max(0, top - 4), min(n, top + 5)
        conf = float(b[lo:hi].sum())
        inl, dx, ls = res.get(top, (0, 0.0, 0.0))
        if top not in res:
            a_, b_ = _ratio_pairs(qf, self._node_feats(top))
            if len(a_) >= 12:
                inl, dx, ls = _scale_stats(*_ransac(a_, b_), None)
        mode = "track"
        reach = self._window_nodes(prev) if prev is not None else {}
        inl_eff = inl * self._gain(top)
        if conf >= BELIEF_OK and inl_eff >= BELIEF_MIN_INL:
            if self.lost:
                mode = "recover"
            elif prev is not None and top not in reach:
                mode = "global"
            if mode == "global" and JUMP_CONFIRM > 1 and self.weak < BELIEF_WEAK_MAX:
                # a far-away jump has to be seen JUMP_CONFIRM pictures in a row (at about the same place) first
                pj = getattr(self, "_pend_jump", None)
                if pj is not None and abs(pj[0] - top) <= T.JUMP_CONFIRM_RADIUS:
                    self._pend_jump = (top, pj[1] + 1)
                else:
                    self._pend_jump = (top, 1)
                if self._pend_jump[1] < JUMP_CONFIRM:
                    mode, top = "weak", int(prev)
                    self.weak += 1
                    inl, dx = 0, 0.0
                else:
                    self._pend_jump = None
            else:
                self._pend_jump = None
            self.lost = False if mode != "weak" else self.lost
            if mode != "weak":
                self.weak = 0
            best = top
        elif conf >= BELIEF_LOST and self._last_good is not None and self.weak < BELIEF_WEAK_MAX:
            self.weak += 1
            self.lost = False
            best, mode = (prev if prev is not None else top), "weak"
            dx = dx if inl else 0.0
        else:
            self.lost, mode = True, "lost"
            best = self._last_good if self._last_good is not None else top
            inl, dx = 0, 0.0
        if not self.lost:
            self._last_good = int(best)
            if inl >= T.CRUMB_CLEAR_MATCHES:
                self._crumbs.clear()
        self._calibrate(self._last_name, int(best), int(inl), float(dx), mode, reach)
        self.depth_steps = 0.0
        if not self.lost and inl >= T.ACCEPT_TRACK:
            _, _, ls2 = match_scale(qf, self._node_feats(int(best)))
            self.depth_steps = float(np.clip(ls2 / T.SCALE_PER_STEP, -T.DEPTH_CLIP, T.DEPTH_CLIP))
        self.current = int(best)
        self.match_inliers = int(inl)
        self.align_dx = float(dx) if inl * self._gain(int(best)) >= HINT_DX_MIN_INL else 0.0
        if self._qv is not None:
            self.match_distance = _distance(float(self.database[self.current] @ self._qv))
        self._qf = qf
        self.path = self._route_from(self.current)
        self._drop_failing_link()
        self._steer = self._compute_steer(qf)
        self._pre_hint(qf)
        if self._notice_n > 0:
            self._notice_n -= 1
        self._update_hint()
        self._panel = self._render_panel()
        self._mode = mode
        self._bel_conf = conf

    def act(self, obs):
        t0 = time.time()
        out = super().act(obs)
        rest = STEP_MIN_MS / 1000.0 - (time.time() - t0)
        if STEP_MIN_MS > 0 and rest > 0:
            time.sleep(rest)
        return out

    def _compute_steer(self, qf):
        if VIEW_STEER <= 0 or (VIEW_STEER == 1 and self.weak > 0):
            return None
        return super()._compute_steer(qf)

    def _window_nodes(self, centre: int) -> dict[int, int]:
        if not NARROW_WINDOW:
            return super()._window_nodes(centre)
        """Where could you be now? Only along the recordings themselves (a few frames either side), plus the far side of the
        shortcut the route is about to take. Look-alike places on the other side of OTHER shortcuts are not candidates:
        that is what made the position (and so the hints) flip between places that merely look alike."""
        extra = int(min(T.LOST_WIDEN_MAX, T.LOST_WIDEN * self._lost_ticks))
        cutoff = self._window + extra
        G = self.graph
        plain = nx.subgraph_view(G, filter_edge=lambda u, v: (not G[u][v].get("visual")) or bool(G[u][v].get("same")))
        found = dict(nx.single_source_shortest_path_length(plain, centre, cutoff=cutoff))
        path = self.path if (self.path and self.path[0] == centre) else []
        for k, (a, b) in enumerate(zip(path[: self._window], path[1 : self._window + 1])):
            e = G.get_edge_data(a, b) or {}
            if e.get("visual") and not e.get("same"):
                for nd, d in nx.single_source_shortest_path_length(plain, b, cutoff=4).items():
                    found.setdefault(nd, k + 1 + d)
        if len(found) > T.LOST_MAX_NODES:
            found = dict(sorted(found.items(), key=lambda kv: kv[1])[: T.LOST_MAX_NODES])
        return found

    def _goal_text(self) -> str:
        return f"route finished -- if this is not the goal press {WRONG_KEY.upper()} for the next place"

    def _prepare_route(self, info) -> None:
        self._rs_node, self._rs_path, self._tick, self._last_jump = None, [], 0, None
        self._fail_key, self._fails = None, 0
        self._build_table()

    # ------------------------------------------------------------------ goal by voting
    def _goal_by_voting(self, targets) -> tuple[int, list]:
        """The VLAD guess for the goal view is nearly random (similarity ~0.1). Instead every frame is SIFT-matched
        against all four goal views (with the panel-layout check), and the goal is where a whole run of neighbouring
        frames matches: a real place gives a cluster, a look-alike poster gives one lonely frame."""
        n = len(self.frames)
        drive = np.array([f.trajectory for f in self.frames])
        votes = np.zeros((len(targets), n), np.float32)
        t0 = time.time()
        for v, img in enumerate(targets):
            qf = rootsift(img)
            pre = []
            for j in range(n):
                a, b = _ratio_pairs(qf, self._node_feats(j))
                pre.append((len(a), j, a, b))
            for cnt, j, a, b in sorted(pre, key=lambda t: -t[0])[:GOAL_RANSAC_TOP]:
                if cnt >= 12:
                    inl, _, _ = _scale_stats(*_ransac(a, b), None)       # no panel-layout rule here: it threw away true goal matches
                    votes[v, j] = min(inl, GOAL_CAP) if inl >= GOAL_VOTE_MIN else 0

        def spread(arr: np.ndarray, radius: int, how: str) -> np.ndarray:
            """combine each frame's value with its same-drive neighbours within +-radius (sum or max)"""
            out = np.zeros_like(arr)
            for m in range(-radius, radius + 1):
                shifted = np.zeros_like(arr)
                same = np.zeros(n, bool)
                if m >= 0:
                    shifted[..., : n - m] = arr[..., m:]
                    same[: n - m] = drive[: n - m] == drive[m:]
                else:
                    shifted[..., -m:] = arr[..., : n + m]
                    same[-m:] = drive[-m:] == drive[: n + m]
                shifted = shifted * same
                out = out + shifted if how == "sum" else np.maximum(out, shifted)
            return out

        # one place, seen from several goal photos: a real goal is where SEVERAL of the four photos agree (front, left,
        # back, right all show the same spot), a look-alike poster usually fools only one of them
        per_view = np.minimum(spread(votes, GOAL_CLUSTER, "sum"), GOAL_VIEW_CAP)       # per photo: cluster of matching frames
        evidence = spread(per_view, GOAL_SPAN, "max")                                  # ...found anywhere near this place
        n_views = (evidence >= GOAL_VIEW_MIN).sum(0)
        cluster = evidence.sum(0) + GOAL_VIEW_BONUS * np.maximum(n_views - 1, 0)
        sim = np.zeros(n, np.float32)
        try:                                   # tie-break only: prefer the cluster whose look is also closest overall (VLAD)
            sim = np.max([self.database @ self.extractor.extract(t) for t in targets], axis=0)
            cluster = cluster + 15.0 * np.clip(sim, 0.0, 1.0)
        except Exception:
            pass
        order = np.argsort(-cluster)
        weights = np.ones((len(targets), 1), np.float32)
        weights[0] = 2.0                       # view 0 is the heading to arrive with

        def centre_of(best: int) -> int:
            lo, hi = max(0, best - GOAL_SPAN), min(n, best + GOAL_SPAN + 1)
            score = ((votes[:, lo:hi] * weights).sum(0) + 40.0 * np.clip(sim[lo:hi], 0.0, 1.0)) * (drive[lo:hi] == drive[best])
            return lo + int(np.argmax(score)) if score.max() > 0 else best

        top: list[tuple[int, float, int]] = []
        for j in order:
            if all(abs(int(j) - k) > 20 for k, _, _ in top):
                top.append((int(j), round(float(cluster[j]), 1), int(n_views[j])))
            if len(top) == GOAL_CANDIDATES:
                break
        cands = [[centre_of(j), s_] for j, s_, _ in top]
        print(f"goal vote: {time.time() - t0:.0f}s, best places (node, score, goal photos agreeing): {top[:4]}")
        self._goal_cands_new = cands
        centre = cands[0][0]
        return (centre if cluster[int(order[0])] >= GOAL_MIN_CLUSTER else -1), top

    def _refine_goal(self, node: int, targets) -> int:
        """The vote finds the right PLACE but not the exact frame: it may be a few steps before or past the goal spot, and
        the check-in needs 0.2 m. A frame at the goal spot sees the goal photo at the SAME size (depth cue ~ 0) with the
        view lined up. So: among the frames near the voted place (the route graph, shortcuts included), take the one with
        the smallest size difference to a goal photo, as long as it matches that photo well."""
        try:
            G = self.graph
            near = dict(nx.single_source_dijkstra_path_length(G, node, cutoff=GOAL_REFINE_COST, weight="weight"))
            for k, d in nx.single_source_dijkstra_path_length(G.reverse(copy=False), node, cutoff=GOAL_REFINE_COST, weight="weight").items():
                near[k] = min(near.get(k, d), d)
            nodes = sorted(near, key=near.get)[:GOAL_REFINE_MAX]
            tf = [rootsift(t) for t in list(targets)[:4]]
            best, best_score, best_info = None, 1e9, None
            for j in nodes:
                try:
                    fj = self._node_feats(int(j))
                except Exception:
                    continue
                for v, f in enumerate(tf):
                    inl, dx, ls = match_scale(fj, f)
                    if inl < GOAL_REFINE_INL or abs(dx) > GOAL_REFINE_DX:
                        continue
                    off = abs(ls) / GOAL_SCALE_PER_STEP * 0.15          # metres from the goal spot along that photo's direction
                    score = off - 0.0015 * inl
                    if score < best_score:
                        best, best_score, best_info = int(j), score, (v, inl, round(dx), round(ls, 2), round(off, 2))
            if best is not None:
                print(f"goal refine: node {node} -> {best} (photo {best_info[0]}, {best_info[1]} matches, shift {best_info[2]} px, size cue {best_info[3]} = about {best_info[4]} m off)")
                return best
        except Exception as exc:
            print("goal refine skipped:", exc)
        return node

    def _report_route(self) -> None:
        try:
            starts = getattr(self, "_starts", [0])
            full = min(nx.shortest_path_length(self.graph, s0, self.goal, weight="weight") for s0 in starts)
            plain = nx.subgraph_view(self.graph, filter_edge=lambda u, v: not self.graph[u][v].get("visual", False))
            rec = min(nx.shortest_path_length(plain, s0, self.goal, weight="weight") for s0 in starts
                      if nx.has_path(plain, s0, self.goal))
            gapped = ""
            if self._dist is not None:
                K = JUMP_GAP + 1
                gapped = f", {min(self._dist[s0 * K + JUMP_GAP] for s0 in starts):.0f} with the shortcut gap rule (this is the route that will be followed)"
            print(f"route from the spawn: about {full:.0f} steps with unlimited shortcuts (looseness {LINK_LOOSENESS}){gapped} vs {rec:.0f} along one recording")
        except Exception as exc:
            print("route report skipped:", exc)

    def setup(self, info) -> None:
        _used = {k: os.environ[k] for k in list(globals()) if k.isupper() and k in os.environ}
        print("settings set for this run (environment):", _used if _used else "none -- using the defaults in the SETTINGS block")
        super().setup(info)
        try:
            self._setup_goal(info)
            self._prepare_route(info)
        finally:
            self._report_route()

    def _setup_goal(self, info) -> None:
        guess = self.goal
        self._cands, self._cand_i, self._rejected = [guess], 0, []
        targets = list(getattr(info, "targets", []) or [])
        if not targets:
            return
        key = hashlib.md5(b"".join(cv2.imencode(".png", t)[1].tobytes() for t in targets)
                          + f"{len(self.frames)}-{LINKS_VERSION}-g{GOAL_VERSION}{CACHE_TAG}".encode()).hexdigest()[:16]
        cache = self._cache_dir / f"goal_vote_{key}.json"
        try:
            if cache.exists():
                data = json.loads(cache.read_text())
                node, cands = int(data["goal"]), [int(c) for c in data.get("cands", [])]
                print(f"goal: node {node} (from cache; VLAD alone had guessed {guess})")
            else:
                node, _ = self._goal_by_voting(targets)
                cands = [int(c) for c, _ in getattr(self, "_goal_cands_new", [])]
                t1 = time.time()
                cands = [self._refine_goal(c, targets) for c in cands]
                if node >= 0 and cands:
                    node = cands[0]
                print(f"goal refine: {time.time() - t1:.0f}s")
                self._cache_dir.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps({"goal": node, "cands": cands}))
        except Exception as exc:                                  # never let the vote stop the run
            print("goal vote failed:", exc)
            return
        try:
            self._tfeats = [rootsift(t) for t in targets[:4]]
        except Exception:
            self._tfeats = None
        self._goal_sheet(targets, cands or [node])
        if node >= 0:
            self.goal = node
            self._cands = cands or [node]
            print(f"goal: node {node} by voting (VLAD alone had guessed {guess}); {len(self._cands)} candidate places ranked, "
                  f"press {WRONG_KEY.upper()} if a spot is not the goal")
        else:
            self._cands = [guess] + [c for c in cands if abs(c - guess) > 20]
            print(f"goal vote not convincing, starting with the VLAD guess {guess}; {len(self._cands)} candidates ranked")

    def _goal_sheet(self, targets, cands) -> None:
        """Save goal_candidates.png: the four goal photos on top, then one picture per ranked candidate place."""
        try:
            tw, th = 240, 180
            def tile(img, label):
                img = cv2.resize(img, (tw, th))
                cv2.rectangle(img, (0, 0), (tw, 18), (0, 0, 0), -1)
                cv2.putText(img, label, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
                return img
            names = ["goal front", "goal left", "goal back", "goal right"]
            top = [tile(t.copy(), names[i] if i < 4 else f"goal {i}") for i, t in enumerate(targets[:4])]
            rows = [np.hstack(top + [np.zeros((th, tw, 3), np.uint8)] * (4 - len(top)))]
            tiles = []
            for k, c in enumerate(cands[:8]):
                img = cv2.imread(str(self.frames[int(c)].path))
                if img is None:
                    img = np.zeros((th, tw, 3), np.uint8)
                tiles.append(tile(img, f"#{k + 1} node {int(c)} drive {self.frames[int(c)].trajectory}"))
            while len(tiles) % 4:
                tiles.append(np.zeros((th, tw, 3), np.uint8))
            for r in range(0, len(tiles), 4):
                rows.append(np.hstack(tiles[r : r + 4]))
            out = np.vstack(rows)
            for path in (Path("goal_candidates.png"), self._cache_dir / "goal_candidates.png"):
                try:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(path), out)
                except Exception:
                    pass
            print("saved goal_candidates.png (goal photos + the ranked candidate places)")
        except Exception as exc:
            print("goal sheet skipped:", exc)

    # ------------------------------------------------------------------ "this is not the goal"
    _n_down = False
    _cands: list = []
    _cand_i = 0
    _rejected: list = []

    def _key_hook(self, keys) -> None:
        down = WRONG_KEY in keys
        if down and not self._n_down:
            self._next_goal()
        self._n_down = down

    def _next_goal(self) -> None:
        """You are at the spot and it is not the goal: forget this place (and anything that is the same place) and
        route to the next best one from where you stand."""
        bad = self.goal
        self._rejected.append(bad)
        near: set[int] = set()
        for r in self._rejected:
            near.update(nx.single_source_dijkstra_path_length(self.graph, r, cutoff=GOAL_REJECT_COST))
            near.update(range(r - GOAL_SPAN, r + GOAL_SPAN + 1))
        rest = [c for c in self._cands if c not in near]
        if not rest:
            self._notice, self._notice_n = "no more candidate goals -- starting the list again", T.NOTICE_TICKS
            self._rejected = [bad]
            rest = [c for c in self._cands if abs(c - bad) > GOAL_SPAN] or list(self._cands)
        self.goal = int(rest[0])
        self._cand_i = self._cands.index(self.goal) if self.goal in self._cands else self._cand_i + 1
        print(f"goal {bad} rejected -> trying node {self.goal} (candidate {self._cand_i + 1} of {len(self._cands)})")
        self._notice = f"not the goal: now heading for candidate {self._cand_i + 1} of {len(self._cands)} (node {self.goal})"
        self._notice_n = T.NOTICE_TICKS
        self._build_table()
        self._localised_step = None                 # re-plan right away on this tick
        if self.current is not None:
            self.path = self._route_from(self.current)
        self._shown = ""

    def _real_moves(self) -> int:
        """How many real FORWARD/BACKWARD steps are left on the route (turns and shortcuts do not count)."""
        n = 0
        for a, b in zip(self.path[:-1], self.path[1:]):
            e = self.graph[a][b]
            if not e.get("visual") and self._edge_action(a, b) in ("FORWARD", "BACKWARD"):
                n += 1
        return n

    def _final_approach(self, strict: bool = False):
        """Last metres: compare the live view with the four goal photos. The photo it matches best says which way to turn
        (shift) and, from the size of the matched details, whether you are in front of or behind the goal spot (a goal
        photo seen from the same spot has the same size). Averaged over the last few frames, so it does not jitter."""
        qf, tf = getattr(self, "_qf", None), getattr(self, "_tfeats", None)
        if qf is None or not tf:
            return None
        res = [match_scale(qf, f) for f in tf]
        v = max(range(len(res)), key=lambda k: res[k][0])
        inl, dx, ls = res[v]
        hist = self.__dict__.setdefault("_fa_hist", [])
        if inl < GOAL_FINAL_MIN:
            hist.clear()
            return None if strict else "NEAR THE GOAL -- turn slowly until the view matches one of the TARGET photos (N = wrong place)"
        name = ("front", "left", "back", "right")[v] if v < 4 else str(v)
        side = 1 if dx > 0 else -1
        if abs(dx) > GOAL_FINAL_DX:
            hist.clear()
            if strict:
                return None
            presses = max(1, round(abs(dx) / self.px_per_press))
            return f"{'RIGHT' if side > 0 else 'LEFT'} (about {presses} press{'' if presses == 1 else 'es'}) to line up with the {name} TARGET photo"
        hist.append((v, ls))
        del hist[:-GOAL_FINAL_FRAMES]
        same = [x for k, x in hist if k == v]
        if len(same) < 2:
            return f"hold still: matching the {name} TARGET photo ({inl} matches)"
        m = float(np.median(same))
        off = m / GOAL_SCALE_PER_STEP * 0.15                  # + = the goal spot is further ahead along this view
        if abs(off) <= GOAL_FINAL_OK and inl >= GOAL_FINAL_SURE:
            return f"THIS IS THE SPOT ({name} photo, {inl} matches) -- press space"
        presses = max(1, round(abs(off) / 0.03))               # one FORWARD/BACKWARD press moves 0.03 m
        return f"{'FORWARD' if off > 0 else 'BACKWARD'} about {abs(off) * 100:.0f} cm ({presses} presses) to match the {name} TARGET photo"

    def _raw_hint(self) -> str:
        # last bit of the route: only claim "near the goal" when the live view really matches a goal photo
        if not self.lost and 2 <= len(self.path) <= 8 and self._real_moves() <= 3 and self._blocked < 2:
            try:
                text = self._final_approach(strict=True)
            except Exception:
                text = None
            if text:
                return text
        return super()._raw_hint()

    def hud(self) -> list[str]:
        lines = super().hud()
        if self.path:
            lines.append(f"about {self._real_moves() * 0.15:.1f} m of walking left on the route")
        lines.append(f"goal candidate {self._cand_i + 1}/{max(1, len(self._cands))} (node {self.goal}) | press {WRONG_KEY.upper()} if this is NOT the goal")
        return lines


# the tracker reads these module-level values at run time
T.BACKWARD_COST = ROUTE_BACKWARD_COST
T.LINK_RETRIES = ROUTE_LINK_RETRIES
T.LAYOUT_MIN_BINS = _STRIPS
T.TURN_FIRST = 1.2          # a little more tolerance before telling you to turn (less left/right flip-flop)
T.TURN_KEEP = 0.7
T.STEER_ENABLED = VIEW_STEER > 0
T.STEER_MIN_INLIERS = VIEW_STEER_MIN_INL


if __name__ == "__main__":
    parser = cli.parser(__doc__)
    parser.add_argument("--data", help="exploration data directory (default: download)")
    parser.add_argument("--subsample", type=int, default=1, help="keep every Nth frame")
    parser.add_argument("--n-clusters", type=int, default=128, help="VLAD codebook size")
    parser.add_argument("--top-k", type=int, default=100, help="unused (kept for the same command line)")
    args = parser.parse_args()

    challenge = cli.challenge(args)
    agent = RouteAgent(
        cli.exploration_data(args, args.data),
        n_clusters=args.n_clusters,
        subsample=args.subsample,
        top_k_shortcuts=args.top_k,
        cache_dir=Path("cache") / challenge.replace(":", "-"),
    )
    run(agent, challenge, **cli.run_options(args))
