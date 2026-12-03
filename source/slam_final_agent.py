"""
SLAM route hints (Louie's slam_agent_v1.py, phase A) + the phase B last-metre controller (final_approach.py).

Same idea as final_route_agent.py, but on top of the SLAM agent instead of the older route agent:
you drive with the arrows following the SLAM hints. Phase B measures new frames against the goal photos and
takes over only when you are NOT touching the keys AND it has a confirmed goal match. Any key hands control
straight back to you.

Confirm mode (default): phase B aligns, then shows "READY -- press SPACE". SPACE is guarded: before READY a
single press does nothing; press it a SECOND time within 3 s to check in anyway. The route's own
"press space" hints are replaced by "let go, wait for READY".

    uv run source/slam_final_agent.py --local 22               # rehearse
    uv run source/slam_final_agent.py --local 22 --probe       # phase B measures only, never moves
    uv run source/slam_final_agent.py                          # challenge (spends an attempt)

Louie's files are imported unchanged (slam_agent_v1, route_agent_v1, tracking_agent_v1, baseline_agent_v1), so
his SETTINGS / environment variables (GUIDE, MINIMAP, ...) still work. Logs: logs/phase_b_slam.csv, logs/results.txt.

Goal picker: the goal vote can pick a look-alike (large practice maze: it chose frame 22151, the real goal was its
candidates 3-7 around frame 16000). At the start the bottom strip shows up to 5 candidate places, each beside the goal
photo it resembles, and logs/goal_candidates.png opens. Tap 1-5 (any time) to choose; arrows start driving. The choice
is remembered for the next attempt. Louie's N key ("not the goal: next candidate") still works.
    --no-pick   no picker (Louie's vote decides)       --no-open   don't open the picture

Stuck-key guard: after a step where the agent was busy more than FREEZE_S seconds, keys the viewer still thinks are
held are forgotten (Windows can drop key releases while a window is frozen). Every key down/up is logged to
logs/keys_slam.csv.
"""

from __future__ import annotations

import os
import time
import traceback
from pathlib import Path

import cli
import cv2
import goal_picker as GP
import route_agent_v1 as R
import slam_agent_v1 as S
from baseline_agent_v1 import GOAL, MATCH
from final_approach import FinalApproach, GoalMatcher, Params, intrinsics
from slam_agent_v1 import SlamAgent
from vis_nav_sdk import WAIT, Action, SessionInfo, run

LOGS = Path("logs")
SECOND_SPACE_S = 3.0  # an unguarded check-in needs a second SPACE press within this many seconds
# Stuck-key guard: while the agent is busy (e.g. a slow "global" position search), Windows can drop the
# window's key-release messages, so the viewer keeps a key "held" and the robot drives by itself (run 1 on
# the large maze: RIGHT for ~250 steps after a 130 s freeze). After a step slower than this, held keys are
# forgotten; if you really are still holding one, press it again.
FREEZE_S = 2.0
KEY_LOG = LOGS / "keys_slam.csv"  # every key down/up the viewer saw, plus freezes and cleared keys


def report(where: str) -> None:
    text = f"--- error in {where} ---\n{traceback.format_exc()}"
    print(text, flush=True)
    LOGS.mkdir(exist_ok=True)
    with (LOGS / "error.txt").open("a") as f:
        f.write(text)


def _act(a):
    """The Action inside a keyboard result (which may be a bare Action or an (Action, count) tuple)."""
    return a[0] if isinstance(a, tuple) and a else a


def _is(a, target) -> bool:
    a = _act(a)
    return a is target or a == target


class SlamFinalAgent(SlamAgent):
    # NOTE: the SLAM/route agents already use self._tick (heading tracking), so phase B counts with self._b_tick.
    def __init__(self, data_dir: Path, *, handoff_hops: int = 5, probe: bool = False, confirm: bool = True,
                 measure_every: int = 8, guard_space: bool = True, pick: bool = True,
                 open_picture: bool = True, **kwargs) -> None:
        self.pick = pick
        self.open_picture = open_picture
        self._picks: list[GP.Candidate] = []   # NOT self._cands: route_agent_v1 uses that for its N-key list
        self._pick_targets: list = []
        self._pick_cache: Path | None = None
        self._choosing = False
        self._digit_down = False
        self.handoff_hops = handoff_hops
        self.measure_every = measure_every
        self.probe = probe
        self.confirm = confirm
        self.guard_space = guard_space
        self.final: FinalApproach | None = None
        self._obs = None
        self._busy_s = 0.0   # how long the previous act() took (stuck-key guard)
        self._b_tick = 0
        self._reset_b()
        self.tag = "slam+B"
        self.log_name = "phase_b_slam.csv"
        super().__init__(data_dir, **kwargs)  # builds the route graph + SLAM map (cached after the first run)

    def _reset_b(self) -> None:
        self._measured_step = -1
        self._b_move = None
        self._engaged = False
        self._gave_up = False
        self._ready: str | None = None
        self._best = 0
        self._space_down = False
        self._space_armed = 0.0
        self._notice_b = ""

    # -- setup: SLAM agent (graph, SLAM map, goal vote) first, then phase B
    def setup(self, info: SessionInfo) -> None:
        super().setup(info)
        self.final = None
        self._reset_b()
        try:
            K = intrinsics(info.camera, info.targets[0].shape)
            self.final = FinalApproach(K, info.targets)
            LOGS.mkdir(exist_ok=True)
            for k, view in enumerate(info.targets):
                cv2.imwrite(str(LOGS / f"goal_view_{k}.png"), view)
            print("phase B ready" + (" (probe: passive)" if self.probe else ""), flush=True)
        except Exception:
            report("setup (phase B disabled, SLAM hints still work)")
        self._picks, self._choosing = [], False
        if self.pick:
            try:
                self._setup_picker(info)
            except Exception:
                report("goal picker (disabled; the vote's goal is kept)")
                self._picks, self._choosing = [], False

    # -- goal picker: Louie's ranked candidates (route_agent_v1 self._cands), refined and shown beside the goal photos
    def _setup_picker(self, info) -> None:
        targets = list(getattr(info, "targets", []) or [])
        if not targets or any(GP.is_noise(t) for t in targets):
            return                         # the SDK's pre-flight check sends random static as goal photos
        ranked: list[int] = []
        for c in [int(c) for c in (getattr(self, "_cands", None) or [self.goal]) if c is not None and c >= 0]:
            if not any(abs(c - r) <= GP.SAME_PLACE and self.frames[c].trajectory == self.frames[r].trajectory
                       for r in ranked):
                ranked.append(c)           # the vote's list repeats places (16046 x4): one entry per place
        if not ranked:
            return
        self._pick_targets = targets
        K = intrinsics(info.camera, targets[0].shape)
        matcher = GoalMatcher(K, targets, Params())
        picks = []
        for rank, node in enumerate(ranked[: GP.MAX_CANDIDATES]):
            best = GP.Candidate(node, f"vote rank {rank + 1}", None, 0, 0.0)
            drive = self.frames[node].trajectory
            for j in range(max(0, node - GP.REFINE), min(len(self.frames), node + GP.REFINE + 1)):
                if self.frames[j].trajectory != drive:
                    continue
                est = matcher.estimate(self._image(j))
                if est is not None and est.inliers > best.inliers:
                    best = GP.Candidate(j, best.source, int(est.view), int(est.inliers), float(est.parallax))
            picks.append(best)
        self._picks = picks
        key = GP.cache_key(targets, len(self.frames), R.LINKS_VERSION)
        self._pick_cache = self._cache_dir / f"goal_pick_{key}.json"
        prev = GP.load_cache(self._pick_cache).get("choice")
        i = next((k for k, c in enumerate(picks) if prev is not None and abs(c.node - prev) <= GP.REFINE), None)
        if i is not None:
            print(f"goal picker: using your choice from last time, candidate {i + 1} (node {picks[i].node})")
            self._choose(i, save=False)
        print("goal candidates (tap 1-%d to choose, any time):" % len(picks))
        for k, c in enumerate(picks):
            print("   " + c.label(k) + ("   <- current" if k == self._chosen_index() else ""))
        self._choosing = True
        self._write_montage(open_it=self.open_picture)

    def _chosen_index(self) -> int:
        return next((k for k, c in enumerate(self._picks) if self.goal is not None and abs(c.node - self.goal) <= GP.REFINE), -1)

    def _choose(self, i: int, save: bool = True) -> None:
        """Route to candidate i, the same way route_agent_v1's N key switches goals."""
        node = int(self._picks[i].node)
        self.goal = node
        if node in self._cands:
            self._cand_i = self._cands.index(node)
        self._build_table()
        self._localised_step = None        # re-plan on this tick
        if self.current is not None:
            self.path = self._route_from(self.current)
        self._shown = ""
        if save and self._pick_cache is not None:
            GP.save_cache(self._pick_cache, [], node)
            print(f"goal: candidate {i + 1}, node {node} (remembered for the next attempt)", flush=True)

    def _write_montage(self, open_it: bool = False) -> None:
        try:
            LOGS.mkdir(exist_ok=True)
            path = LOGS / "goal_candidates.png"
            cv2.imwrite(str(path), GP.montage(self._picks, self._pick_targets, self._image, self._chosen_index()))
            if open_it and hasattr(os, "startfile"):
                os.startfile(str(path.resolve()))   # Windows: opens in the default image viewer
        except Exception:
            report("goal candidates picture")

    def _key_hook(self, keys) -> None:
        super()._key_hook(keys)            # Louie's N key
        if not self._picks:
            return
        d = GP.digit_of_any(keys)
        if d is not None and not self._digit_down:
            if d > len(self._picks):
                print(f"no candidate {d} (there are {len(self._picks)})", flush=True)
            elif d - 1 != self._chosen_index():
                self._choose(d - 1)
                self._write_montage()
            else:
                print(f"(candidate {d} is already the goal)", flush=True)
        self._digit_down = d is not None
        if self._choosing and any(k in keys for k in ("up", "down", "left", "right")):
            self._choosing = False         # driving started: back to the normal panel

    def panel(self):
        if not (self._choosing and self._picks):
            return super().panel()
        chosen, tiles = self._chosen_index(), []
        for i, c in enumerate(self._picks):
            tiles.append((self._image(c.node), f"candidate {i + 1}{' (chosen)' if i == chosen else ''}: node {c.node}",
                          GOAL if i == chosen else MATCH))
            if c.view is not None and c.view < len(self._pick_targets):
                tiles.append((self._pick_targets[c.view], f"goal {GP.VIEW_NAMES[c.view]} view", GOAL))
        return tiles

    # -- key log + stuck-key guard
    def _key_log(self, event: str, detail: str = "") -> None:
        try:
            new = not KEY_LOG.exists()
            LOGS.mkdir(exist_ok=True)
            with KEY_LOG.open("a") as f:
                if new:
                    f.write("time,last_step,event,detail\n")
                step = getattr(self._obs, "step", "")
                f.write(f"{time.strftime('%H:%M:%S')}.{int(time.time() * 1000) % 1000:03d},{step},{event},{detail}\n")
        except Exception:
            pass

    def _watch_keys(self) -> None:
        """Wrap the viewer's event pump once, so every change in the held keys is logged."""
        viewer = getattr(self, "viewer", None)
        if viewer is None or getattr(viewer, "_slam_key_watch", False) or not hasattr(viewer, "_held"):
            return
        real_pump = viewer.pump

        def pump(*a, **k):
            before = set(viewer._held)
            out = real_pump(*a, **k)
            after = set(viewer._held)
            for name in sorted(after - before):
                self._key_log("down", name)
            for name in sorted(before - after):
                self._key_log("up", name)
            return out

        viewer.pump = pump
        viewer._slam_key_watch = True
        self._key_log("start", "run started")

    def _unstick_keys(self, busy_s: float) -> None:
        viewer = getattr(self, "viewer", None)
        held = getattr(viewer, "_held", None)
        if held is None:
            return
        try:
            viewer.pump()          # first take any key events that did arrive during the freeze
        except Exception:
            pass
        self._key_log("freeze", f"{busy_s:.1f}s")
        if held:
            names = " ".join(sorted(held))
            held.clear()
            self._key_log("cleared", names)
            print(f"stuck-key guard: the agent was busy {busy_s:.0f}s; forgot held key(s) {names} "
                  "(press again if you are still holding it)", flush=True)

    # -- the tracker calls _decide(keyboard action) and sends whatever we return
    def act(self, obs):
        self._obs = obs
        try:
            self._watch_keys()
            if self._busy_s > FREEZE_S:
                self._unstick_keys(self._busy_s)
        except Exception:
            report("stuck-key guard (switched off for this step)")
        t0 = time.monotonic()
        try:
            return super().act(obs)
        finally:
            self._busy_s = time.monotonic() - t0

    def _decide(self, action):
        action = super()._decide(action)
        was_ready = self._ready is not None  # pressing SPACE clears _ready inside _phase_b
        try:
            out = self._phase_b(action)
        except Exception:
            report("_decide: phase B (disabled for the rest of the run)")
            self.final = None
            out = action
        return self._space_guard(action, out, was_ready)

    def _phase_b(self, action):
        obs = self._obs
        if self.final is None or obs is None:
            return action
        keys_held = not (action is WAIT or action == WAIT)
        if obs.step != self._measured_step:  # a new frame: measure it once
            self._measured_step = obs.step
            self._b_tick += 1
            hops = len(self.path) - 1 if self.path else 10**9
            near = hops <= self.handoff_hops
            locked = self._engaged or (self.final.last is not None
                                       and self.final.last.inliers >= self.final.p.min_inliers)
            self._b_move = None
            self._gave_up = False
            if near or locked or self._b_tick % self.measure_every == 0:
                self._b_move = self.final.step(obs.image, obs.steps_left)
                self._gave_up = self._b_move is None
                est = self.final.last
                if est is not None and est.inliers > self._best:
                    self._best = est.inliers
                    cv2.imwrite(str(LOGS / "best_live.png"), obs.image)
                if self.final.rows:
                    self.final.rows[-1].update(hops=hops, keys=int(keys_held))
            else:
                self.final.last = None
        if self.final.sees_goal(self.final.last):
            self._engaged = True
        if keys_held:
            self.final.reset_budget()
            self._ready = None
        if keys_held or self._gave_up:
            self._engaged = False
        execute = self._b_move is not None and not keys_held and not self.probe and self._engaged
        if not execute:
            self.final._expect = None
        if execute and self.final.rows:
            self.final.rows[-1]["executed"] = 1
        if execute and self.confirm and _is(self._b_move, Action.CHECKIN):
            est = self.final.last
            if self._ready is None:
                self._ready = (f"READY -- press SPACE to check in "
                               f"(heading {est.yaw_front:+.1f} deg, front view {est.inliers} inliers). "
                               f"Not close enough? nudge with the arrows, then let go again")
                print("phase B:", self._ready, flush=True)
            if self.final.rows:
                self.final.rows[-1]["executed"] = 0
                self.final.rows[-1]["note"] = "READY (waiting for space)"
            self._b_move = None
            return action
        if execute:
            move, self._b_move = self._b_move, None  # one move per frame
            self.final.charge(move)
            return move  # phase B returns (Action, n) tuples, or a bare CHECKIN
        return action

    def _space_guard(self, keyboard, out, was_ready: bool):
        """Block a stray SPACE before READY: the first press only arms, a second fresh press within
        SECOND_SPACE_S seconds checks in. Phase B's own check-in (--auto-checkin) is not affected."""
        pressed = _is(keyboard, Action.CHECKIN)
        fresh = pressed and not self._space_down
        self._space_down = pressed
        if not (pressed and self.guard_space and self.confirm and self.final is not None):
            return out
        if was_ready:
            return out
        if fresh and time.monotonic() - self._space_armed <= SECOND_SPACE_S:
            print("check-in WITHOUT phase B READY (second SPACE)", flush=True)
            return out
        if fresh:
            self._space_armed = time.monotonic()
            self._notice_b = "SPACE blocked: phase B is not READY. Press SPACE again within 3 s to check in anyway."
            print(self._notice_b, flush=True)
        return WAIT

    # -- HUD: phase B owns the "press space" decision
    def hud(self) -> list[str]:
        lines = []
        if self._picks:
            n, k = len(self._picks), self._chosen_index()
            now = f"candidate {k + 1}" if k >= 0 else f"node {self.goal} (from the N key)"
            if self._choosing:
                lines.append(f">>> GOAL CANDIDATES in the bottom strip: tap 1-{n} to choose (now {now}), arrows to "
                             "start. Real place = same panels in the same order, not just one poster. "
                             "Picture: logs/goal_candidates.png")
            else:
                lines.append(f"goal: {now} of {n} -- tap 1-{n} to switch")
        for line in super().hud():
            if self.final is not None and "press space" in line:  # route hints (lowercase); phase B's says "SPACE"
                line = line.split("press space")[0] + "LET GO of the keys and wait for READY"
            lines.append(line)
        if self.final is not None:
            if self._ready:
                lines.insert(0, f">>> {self._ready}")
            elif self._space_armed and time.monotonic() - self._space_armed <= SECOND_SPACE_S:
                lines.insert(0, f">>> {self._notice_b}")
            lines.append(f"phase B{' (probe)' if self.probe else ''}: {self.final.status}")
        return lines

    def finish(self, result) -> None:
        print("result:", result)
        LOGS.mkdir(exist_ok=True)
        with (LOGS / "results.txt").open("a") as f:
            f.write(f"{self.tag}\t{result}\n")
        if self.final is not None:
            self.final.dump_csv(LOGS / self.log_name)
            print(f"wrote logs/{self.log_name}")
        try:
            self._save_store()  # keep the tracker's SIFT cache for the next attempt
        except Exception:
            pass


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
    parser.add_argument("--no-open", action="store_true", help="don't open logs/goal_candidates.png automatically")
    args = parser.parse_args()

    challenge = cli.challenge(args)
    agent = SlamFinalAgent(
        cli.exploration_data(args, args.data),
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
