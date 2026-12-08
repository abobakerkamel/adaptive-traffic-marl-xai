"""TrafficCore: one source of truth for timing, observations, rewards, logging. PettingZoo wrapper below."""
import numpy as np
from . import JUNCTIONS
from .observation import SIDES, aggregate, make_raw, vector
from .signals import JunctionSignal, SignalError, fixed_target, link_axes_from_lanes
from .metrics import CohortTracker

class TrafficCore:
    def __init__(self, cfg, meta, vehicles, engine_factory, run_id="run", recorder=None):
        self.cfg, self.meta, self.vehicles = cfg, meta, vehicles
        self.engine_factory, self.run_id, self.recorder = engine_factory, run_id, recorder
        self.sim = cfg["sim"]
        self.engine = None

    # ------------------------------------------------------------------ setup
    def reset(self):
        s = self.sim
        self.close()
        self.engine = self.engine_factory()
        self.engine.start()
        self.t = 0
        heading = {eid: e["heading"] for eid, e in self.meta["edges"].items()}
        self.sigs, self.lanes = {}, {}
        for j in JUNCTIONS:
            axes = link_axes_from_lanes(self.engine.controlled_links(j), heading)
            self.sigs[j] = JunctionSignal(j, axes, s["yellow"], s["all_red"], s["min_green"])
            self.lanes[j] = {side: [f"{self.meta['approaches'][j][side]}_{k}" for k in range(self.meta["edges"][self.meta["approaches"][j][side]]["lanes"])]
                             for side in SIDES}
        self.tracker = CohortTracker(self.vehicles, s["warmup"], s["depart_end"], s["horizon"])
        self.decisions, self.schedule_log, self.decision_counter, self.last_decision_id = [], [], 0, {j: None for j in JUNCTIONS}
        for sg in self.sigs.values():
            sg.update(0)
        for t in range(s["warmup"]):          # identical fixed-time warm-up for all controllers
            if t % s["decision_interval"] == 0:
                self._apply_fixed(t)
            self._advance_one()
        self.changes0 = sum(sg.changes for sg in self.sigs.values())
        self.obs = self._observe()
        self.W = self._waiting()
        return self.obs

    def close(self):
        if self.engine is not None:
            self.engine.close(); self.engine = None

    # ------------------------------------------------------------------ helpers
    def _apply_fixed(self, t):
        for i, j in enumerate(JUNCTIONS):
            want = fixed_target(t, i, self.cfg)
            sg = self.sigs[j]
            m = sg.mask(t)
            applied = sg.request(want if m[want] else sg.applied_target(), t)
            if applied != want:
                self.schedule_log.append({"t": t, "junctionId": j, "scheduledTarget": want, "appliedTarget": applied})

    def _advance_one(self):
        for j, sg in self.sigs.items():
            self.engine.set_state(j, sg.state_string())
        info = self.engine.step()
        self.tracker.tick(self.t, info["departed"], info["arrived"], info["speeds"])
        if self.recorder is not None:
            self.recorder(self._frame(self.t + 1, info))
        self.t += 1
        for j, sg in self.sigs.items():
            sg.update(self.t)

    def _observe(self):
        out = {}
        for j, sg in self.sigs.items():
            appr = {}
            for side in SIDES:
                lanes = self.lanes[j][side]
                a = aggregate([self.engine.lane_stats(l) for l in lanes], [self.engine.lane_length(l) for l in lanes])
                a["laneIds"] = lanes
                appr[side] = a
            raw = make_raw(appr, sg, self.t)
            out[j] = {"raw": raw, "vector": vector(raw), "mask": sg.mask(self.t)}
        return out

    def _waiting(self):
        return {j: float(sum(self.engine.lane_waiting(l) for side in SIDES for l in self.lanes[j][side])) for j in self.sigs}

    def _frame(self, t, info):
        sigs = []
        for j, sg in self.sigs.items():
            sigs.append({"junctionId": j, "lamps": sg.lamps(), "phase": sg.phase, "target": sg.applied_target(),
                         "phaseElapsed": t - sg.phase_t0, "mask": sg.mask(t), "decisionId": self.last_decision_id[j]})
        sp = list(info["speeds"].values())
        return {"t": t, "vehicles": self.engine.frame_vehicles(), "signals": sigs,
                "junctionMetrics": [{"junctionId": j, "halting": sum(self.engine_stats(j, "halting"))} for j in self.sigs],
                "networkMetrics": {"vehicles": len(sp), "halted": sum(1 for v in sp if v < 0.1)}}

    def engine_stats(self, j, key):
        idx = 1 if key == "halting" else 0
        return [self.engine.lane_stats(l)[idx] for side in SIDES for l in self.lanes[j][side]]

    # ------------------------------------------------------------------ stepping
    def step(self, actions, policy_info=None):
        """actions: {jid: 0|1}. policy_info: {jid: {controller, checkpointId, scores, scoreType, decisionMode, scheduledTarget?}}"""
        policy_info = policy_info or {}
        s, t0 = self.sim, self.t
        if set(actions) != set(JUNCTIONS):
            raise SignalError(f"actions must cover all junctions, got {sorted(actions)}")
        W0, recs, switched = self.W, {}, {}
        for j in JUNCTIONS:                                  # all decisions from the same snapshot
            o, sg = self.obs[j], self.sigs[j]
            ch0 = sg.changes
            applied = sg.request(int(actions[j]), t0)        # raises SignalError on illegal action
            switched[j] = sg.changes > ch0
            self.decision_counter += 1
            did = f"{self.run_id}:{self.decision_counter:06d}"
            self.last_decision_id[j] = did
            pi = policy_info.get(j, {})
            recs[j] = {"decisionId": did, "runId": self.run_id, "t": t0, "junctionId": j,
                       "controller": pi.get("controller"), "checkpointId": pi.get("checkpointId"),
                       "obsRaw": o["raw"], "obsVector": [float(x) for x in o["vector"]], "mask": o["mask"],
                       "actualPhase": o["raw"]["phase"], "selectedTarget": int(actions[j]), "appliedTarget": applied,
                       "scores": pi.get("scores"), "scoreType": pi.get("scoreType"), "decisionMode": pi.get("decisionMode"),
                       "scheduledTarget": pi.get("scheduledTarget"), "reward": None, "nextCheckTime": t0 + s["decision_interval"], "realizedGreenTime": None}
        for _ in range(s["decision_interval"]):
            self._advance_one()
        W1 = self._waiting()
        rewards = {}
        for j in JUNCTIONS:
            rewards[j] = float(np.clip((W0[j] - W1[j]) / 20.0, -5.0, 5.0))
            recs[j]["reward"] = rewards[j]
            self.decisions.append(recs[j])
        self.W = W1
        self.obs = self._observe()
        trunc = self.t >= s["horizon"]
        if trunc:
            self.engine_flags()
        info = {j: {"raw": self.obs[j]["raw"], "mask": self.obs[j]["mask"], "waiting": W1[j], "switched": switched[j]} for j in JUNCTIONS}
        return self.obs, rewards, {j: False for j in JUNCTIONS}, {j: trunc for j in JUNCTIONS}, info

    def engine_flags(self):
        e = self.engine
        self.invalid_reasons = []
        if getattr(e, "collisions", 0):
            self.invalid_reasons.append(f"collisions={e.collisions}")
        if getattr(e, "teleports", 0):
            self.invalid_reasons.append(f"teleports={e.teleports}")

    def summary(self):
        self.tracker.phase_changes = sum(sg.changes for sg in self.sigs.values()) - self.changes0
        s = self.tracker.summary()
        s["invalid_reasons"] = getattr(self, "invalid_reasons", [])
        s["safety_delays"] = len(self.schedule_log)
        return s

    @property
    def done(self):
        return self.t >= self.sim["horizon"]

# ---------------------------------------------------------------------- PettingZoo wrapper
try:
    from pettingzoo import ParallelEnv
    from gymnasium import spaces
except Exception:  # pettingzoo / gymnasium optional for unit tests
    ParallelEnv = object
    spaces = None

class TrafficParallelEnv(ParallelEnv):
    metadata = {"name": "adaptive_traffic_v1"}

    def __init__(self, core_factory):
        self.core_factory, self.core = core_factory, None
        self.possible_agents = list(JUNCTIONS)
        self.agents = []

    def observation_space(self, agent):
        return spaces.Box(0.0, 1.0, (16,), np.float32)

    def action_space(self, agent):
        return spaces.Discrete(2)

    def reset(self, seed=None, options=None):
        self.core = self.core_factory(seed)
        obs = self.core.reset()
        self.agents = list(self.possible_agents)
        return ({j: o["vector"] for j, o in obs.items()}, {j: {"action_mask": np.array(o["mask"], bool), "raw": o["raw"]} for j, o in obs.items()})

    def step(self, actions):
        obs, rew, term, trunc, info = self.core.step(actions)
        if all(trunc.values()):
            self.agents = []
        return ({j: o["vector"] for j, o in obs.items()}, rew, term, trunc,
                {j: {"action_mask": np.array(obs[j]["mask"], bool), **info[j]} for j in obs})

    def close(self):
        if self.core:
            self.core.close()
