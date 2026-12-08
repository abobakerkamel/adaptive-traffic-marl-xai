"""Simulation engines. TraciEngine drives genuine SUMO. FakeEngine is for isolated unit tests ONLY."""
import random
from .network import find_sumo_tool

class TraciEngine:
    def __init__(self, net, rou, label="traffic", end=None, seed=1):
        self.net, self.rou, self.label, self.seed = net, rou, label, seed
        self.conn = None; self.t = 0
        self.collisions = 0; self.teleports = 0
        self._len = {}

    def start(self):
        import time, traci
        sumo = find_sumo_tool("sumo")
        if not sumo:
            raise RuntimeError("sumo binary not found (set SUMO_HOME or use runtime/sumo)")
        cmd = [sumo, "-n", self.net, "-r", self.rou, "--step-length", "1", "--no-warnings", "true",
               "--no-step-log", "true", "--time-to-teleport", "-1", "--collision.action", "warn",
               "--waiting-time-memory", "1000", "--seed", str(self.seed)]
        last = None
        for attempt in range(6):   # startup can fail when many workers start at once (port race): retry
            label = f"{self.label}_a{attempt}"
            try:
                traci.start(cmd, label=label)
                self.conn = traci.getConnection(label)
                return
            except Exception as e:
                last = e
                try:
                    traci.getConnection(label).close()
                except Exception:
                    pass
                time.sleep(0.5 + 0.7 * attempt + (hash(label) % 100) / 100.0)
        raise RuntimeError(f"could not start SUMO after 6 attempts: {last}")

    def close(self):
        if self.conn is not None:
            try:
                self.conn.close()
            finally:
                self.conn = None

    def step(self):
        c = self.conn
        c.simulationStep()
        self.t += 1
        self.collisions += c.simulation.getCollidingVehiclesNumber()
        self.teleports += c.simulation.getStartingTeleportNumber()
        ids = c.vehicle.getIDList()
        return {"departed": list(c.simulation.getDepartedIDList()), "arrived": list(c.simulation.getArrivedIDList()),
                "speeds": {v: c.vehicle.getSpeed(v) for v in ids}}

    def set_state(self, jid, s):
        self.conn.trafficlight.setRedYellowGreenState(jid, s)

    def controlled_links(self, jid):
        return self.conn.trafficlight.getControlledLinks(jid)

    def lane_length(self, lane):
        if lane not in self._len:
            self._len[lane] = self.conn.lane.getLength(lane)
        return self._len[lane]

    def lane_stats(self, lane):
        c = self.conn.lane
        n = c.getLastStepVehicleNumber(lane)
        return (n, c.getLastStepHaltingNumber(lane), c.getLastStepMeanSpeed(lane) if n else 0.0)

    def lane_waiting(self, lane):
        return self.conn.lane.getWaitingTime(lane)

    def frame_vehicles(self):
        v, out = self.conn.vehicle, []
        for vid in v.getIDList():
            x, y = v.getPosition(vid)
            sp = v.getSpeed(vid)
            out.append({"id": vid, "x_m": round(x, 2), "y_m": round(y, 2), "heading_deg": round(v.getAngle(vid), 1),
                        "speed_mps": round(sp, 2), "type": v.getTypeID(vid), "braking": bool(v.getAcceleration(vid) < -0.5),
                        "laneId": v.getLaneID(vid), "routeId": v.getRouteID(vid)})
        return out

class FakeEngine:
    """Tiny queue model with the same interface. Unit tests only; never used for evidence."""
    def __init__(self, meta, seed=0):
        self.meta, self.rng, self.t = meta, random.Random(seed), 0
        self.states, self.count, self.wait = {}, {}, {}
        self.collisions = self.teleports = 0
        self.links = {}
        for j, appr in meta["approaches"].items():
            lst = []
            for side in ("N", "E", "S", "W"):
                for k in range(2):
                    lst.append([(f"{appr[side]}_{k}", "out_0", "via")])
            self.links[j] = lst
            self.states[j] = "r" * len(lst)
            for g in lst:
                self.count[g[0][0]] = 0; self.wait[g[0][0]] = 0.0

    def start(self): pass
    def close(self): pass
    def set_state(self, jid, s): self.states[jid] = s
    def controlled_links(self, jid): return self.links[jid]
    def lane_length(self, lane): return 100.0

    def step(self):
        for j, lst in self.links.items():
            for i, g in enumerate(lst):
                lane = g[0][0]
                if self.rng.random() < 0.12:
                    self.count[lane] += 1
                green = self.states[j][i] == "G"
                if green and self.count[lane] > 0 and self.rng.random() < 0.6:
                    n = self.count[lane]
                    self.wait[lane] *= (n - 1) / n
                    self.count[lane] -= 1
                else:
                    self.wait[lane] += self.count[lane]
        self.t += 1
        return {"departed": [], "arrived": [], "speeds": {}}

    def lane_stats(self, lane):
        n = self.count[lane]
        return (n, n, 0.0)

    def lane_waiting(self, lane): return self.wait[lane]
    def frame_vehicles(self): return []
