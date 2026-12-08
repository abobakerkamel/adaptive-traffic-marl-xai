"""Cohort metrics. Cohort = vehicles with planned departure t in [warmup, depart_end). Evaluation ticks t in [warmup, horizon)."""
import numpy as np

def _mean(xs):
    return float(np.mean(xs)) if len(xs) else None

class CohortTracker:
    def __init__(self, vehicles, warmup, depart_end, horizon):
        self.warmup, self.horizon = warmup, horizon
        self.planned = {v["id"]: v["depart"] for v in vehicles}
        self.cohort = {v["id"] for v in vehicles if warmup <= v["depart"] < depart_end}
        self.inserted, self.arrived = {}, {}
        self.stationary = {vid: 0 for vid in self.cohort}
        self.queue_ticks = []          # halted vehicles in network per tick (each counted once)
        self.phase_changes = 0

    def tick(self, t, departed_ids, arrived_ids, vehicle_speeds):
        """Call after the engine advanced one step; t is the time at the START of that step."""
        for vid in departed_ids:
            self.inserted.setdefault(vid, t)
        for vid in arrived_ids:
            self.arrived.setdefault(vid, t + 1)
        if t < self.warmup or t >= self.horizon:
            return
        halted = 0
        for vid, sp in vehicle_speeds.items():
            if sp < 0.1:
                halted += 1
                if vid in self.stationary:
                    self.stationary[vid] += 1
        self.queue_ticks.append(halted)

    def summary(self):
        coh = self.cohort
        arrived = [v for v in coh if v in self.arrived]
        running = [v for v in coh if v in self.inserted and v not in self.arrived]
        never = [v for v in coh if v not in self.inserted]
        entered = arrived + running
        sched = len(coh)
        assert sched == len(arrived) + len(running) + len(never)
        dur = [self.arrived[v] - self.inserted[v] for v in arrived]
        span = max(1, self.horizon - self.warmup)
        return {
            "scheduled": sched, "arrived": len(arrived), "running_at_horizon": len(running), "never_inserted": len(never),
            "mean_stationary_wait_entered_s": _mean([self.stationary[v] for v in entered]),
            "mean_stationary_wait_arrived_s": _mean([self.stationary[v] for v in arrived]),
            "pending_insertion_count": len(never),
            "pending_insertion_time_s": float(sum(self.horizon - self.planned[v] for v in never)),
            "mean_trip_duration_arrived_s": _mean(dur), "trip_duration_censored_count": len(running),
            "queue_mean": _mean(self.queue_ticks),
            "queue_p95": float(np.percentile(self.queue_ticks, 95)) if self.queue_ticks else None,
            "throughput_veh_per_h": (len(arrived) / span * 3600.0),
            "completion_fraction": (len(arrived) / sched) if sched else None,
            "phase_changes": self.phase_changes,
        }
