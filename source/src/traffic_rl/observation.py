"""Observation building. obsRaw is self-contained so a prediction (and a counterfactual) can be reproduced from the log."""
import math
import numpy as np

SIDES = ["N", "E", "S", "W"]
PHASES = ["NS", "EW", "YELLOW", "ALL_RED"]
VECTOR_LEN = 16
BINS = (0.15, 0.45)

def capacity(total_lane_length_m):
    return max(1, math.floor(total_lane_length_m / 7.5))

def aggregate(lane_stats, lane_lengths):
    """lane_stats: list of (count, halting, mean_speed) per lane of one approach."""
    count = sum(s[0] for s in lane_stats)
    halting = sum(s[1] for s in lane_stats)
    speed = sum(s[0] * s[2] for s in lane_stats) / count if count else 0.0
    return {"count": int(count), "halting": int(halting), "meanSpeed": float(speed),
            "capacity": capacity(sum(lane_lengths))}

def make_raw(approaches, sig, t):
    """approaches: {side: aggregate dict + laneIds}; sig: JunctionSignal."""
    tgt = sig.applied_target()
    return {"approaches": approaches, "phase": sig.phase, "target": tgt,
            "greenElapsed": float(sig.green_elapsed(t)), "minGreenServed": bool(sig.min_green_served(t))}

def queues_density(raw):
    q = [min(1.0, raw["approaches"][s]["halting"] / raw["approaches"][s]["capacity"]) for s in SIDES]
    d = [min(1.0, raw["approaches"][s]["count"] / raw["approaches"][s]["capacity"]) for s in SIDES]
    return q, d

def vector(raw):
    q, d = queues_density(raw)
    ph = [1.0 if raw["phase"] == p else 0.0 for p in PHASES]
    tg = [1.0 if raw["target"] == i else 0.0 for i in (0, 1)]
    v = q + d + ph + tg + [min(1.0, raw["greenElapsed"] / 30.0), 1.0 if raw["minGreenServed"] else 0.0]
    assert len(v) == VECTOR_LEN
    return np.asarray(v, dtype=np.float32)

def _bin(x, bins=BINS):
    return int(x >= bins[0]) + int(x >= bins[1])

def tab_key(raw, bins=BINS):
    """(qNS, qEW, dNS, dEW, phase bucket, minGreen) — per-axis means, bins at .15/.45."""
    q, d = queues_density(raw)
    qns, qew = (q[0] + q[2]) / 2, (q[1] + q[3]) / 2
    dns, dew = (d[0] + d[2]) / 2, (d[1] + d[3]) / 2
    transition = raw["phase"] in ("YELLOW", "ALL_RED")
    pb = raw["target"] + (2 if transition else 0)  # 0 NS stable,1 EW stable,2 ->NS,3 ->EW
    return (_bin(qns, bins), _bin(qew, bins), _bin(dns, bins), _bin(dew, bins), pb, int(raw["minGreenServed"]))

def joint_vector(vectors_by_junction, order):
    return np.concatenate([vectors_by_junction[j] for j in order]).astype(np.float32)
