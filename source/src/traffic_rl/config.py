import copy, hashlib, json, tomllib
from pathlib import Path

DEFAULTS = {
    "profile": "default",
    "sim": {"step": 1, "horizon": 900, "warmup": 60, "depart_end": 840, "decision_interval": 5,
            "yellow": 3, "all_red": 1, "min_green": 10, "speed_limit": 13.89, "lane_width": 3.2, "lanes": 2},
    "traffic": {"car_frac": 0.94, "bus_frac": 0.06, "vph": {"light": 180, "balanced": 420, "rush_minor": 220, "rush_major": 780, "surge_major": 1700, "surge_minor": 100, "mixed": 520},
                "vtypes": {"car": {"length": 4.5, "accel": 2.6, "decel": 4.5, "maxSpeed": 13.89},
                           "bus": {"length": 12.0, "accel": 1.2, "decel": 4.0, "maxSpeed": 11.0},
                           "pickup": {"length": 5.5, "accel": 2.2, "decel": 4.5, "maxSpeed": 13.89, "width": 2.0},
                           "microbus": {"length": 5.5, "accel": 1.8, "decel": 4.2, "maxSpeed": 13.0, "width": 2.0},
                           "boxtruck": {"length": 8.0, "accel": 1.5, "decel": 4.0, "maxSpeed": 12.0, "width": 2.4, "vClass": "truck"},
                           "semi": {"length": 16.0, "accel": 0.9, "decel": 3.5, "maxSpeed": 11.0, "width": 2.5, "vClass": "truck"}},
                # vehicle mix used ONLY by the "mixed" scenario; other scenarios keep car_frac/bus_frac unchanged
                "mix": {"car": 0.62, "bus": 0.05, "pickup": 0.10, "microbus": 0.10, "boxtruck": 0.08, "semi": 0.05}},
    "reward": {"switch_penalty": 0.0},
    "fixed": {"period": 30, "offsets": [0, 15, 15, 0]},
    "train": {"decisions": 30000, "policy_seeds": [101, 102, 103], "train_demand_seeds": list(range(1001, 1100)),
              "scenarios": ["light", "balanced", "rush"], "algorithms": ["q_learning", "sarsa", "a2c", "ppo", "mappo"], "rollout": 128, "workers": 1, "device": "cpu"},
    "eval": {"scenarios": ["light", "balanced", "rush"], "heldout_seeds": [2001, 2002, 2003, 2004, 2005], "extra_baselines": [], "export_scenarios": []},
    "tabular": {"alpha": 0.15, "gamma": 0.99, "eps_start": 0.90, "eps_end": 0.05, "eps_frac": 0.70, "bins": [0.15, 0.45]},
    "neural": {"lr": 3e-4, "gamma": 0.99, "lam": 0.95, "ent": 0.01, "vf": 0.5, "clip_grad": 0.5, "eps_clip": 0.2, "ppo_epochs": 4, "minibatch": 64, "hidden": 64},
}

def _merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            _merge(a[k], v)
        else:
            a[k] = v
    return a

def load(path=None):
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with open(path, "rb") as f:
            _merge(cfg, tomllib.load(f))
    return cfg

def config_hash(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]

def root_dir():
    return Path(__file__).resolve().parents[2]
