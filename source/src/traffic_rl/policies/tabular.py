"""Independent sparse Q-tables (one per junction). q_learning = off-policy max; sarsa = on-policy sampled next action."""
import json, random
import numpy as np
from .base import Policy, atomic_write_json, choose_greedy
from .. import JUNCTIONS, SCHEMA_VERSION
from ..observation import tab_key

class Tabular(Policy):
    trainable = True; score_type = "q_value"
    def __init__(self, algorithm, cfg, seed=0):
        self.id, self.cfg, self.seed = algorithm, cfg, seed
        t = cfg["tabular"]; self.alpha, self.gamma = t["alpha"], t["gamma"]
        self.eps_start, self.eps_end, self.eps_frac = t["eps_start"], t["eps_end"], t["eps_frac"]
        self.bins = tuple(t["bins"])
        self.Q = {j: {} for j in JUNCTIONS}
        self.rng = random.Random(seed)
        self.steps, self.budget = 0, cfg["train"]["decisions"]

    def eps(self):
        horizon = max(1, int(self.eps_frac * self.budget))
        return max(self.eps_end, self.eps_start + (self.eps_end - self.eps_start) * min(1.0, self.steps / horizon))

    def q(self, jid, key, create=False):
        # reading never creates entries: Q keys == states actually updated during training (used as training support)
        if create:
            return self.Q[jid].setdefault(key, [0.0, 0.0])
        return self.Q[jid].get(key, (0.0, 0.0))

    def _scores(self, jid, raw, mask):
        q = self.q(jid, tab_key(raw, self.bins))
        return [float(q[i]) if mask[i] else None for i in (0, 1)]

    def predict(self, jid, raw, vector, mask, t=0):
        sc = self._scores(jid, raw, mask)
        full = [s if s is not None else -1e30 for s in sc]
        tgt, mode = choose_greedy(full, mask, raw["target"])
        return {"target": tgt, "scores": sc, "scoreType": "q_value", "mode": mode}

    def sample(self, jid, raw, vector, mask, t=0):
        p = self.predict(jid, raw, vector, mask, t)
        legal = [i for i in (0, 1) if mask[i]]
        if len(legal) > 1 and self.rng.random() < self.eps():
            p["target"], p["mode"] = self.rng.choice(legal), "exploration"
        elif len(legal) > 1:
            p["mode"] = "greedy"
        return p

    def update(self, jid, raw, action, reward, raw_next, mask_next, next_action=None, terminal=False):
        """Standard TD update. Truncation => bootstrap (terminal=False). SARSA uses next_action actually selected."""
        k, kn = tab_key(raw, self.bins), tab_key(raw_next, self.bins)
        q, qn = self.q(jid, k, create=True), self.q(jid, kn)
        if terminal:
            boot = 0.0
        elif self.id == "sarsa":
            if next_action is None or not mask_next[next_action]:
                raise ValueError("SARSA needs the sampled legal next action")
            boot = qn[next_action]
        else:
            boot = max(qn[i] for i in (0, 1) if mask_next[i])
        q[action] += self.alpha * (reward + self.gamma * boot - q[action])

    # -- checkpoints are plain JSON (never pickle)
    def save(self, path, meta=None):
        atomic_write_json(path, {"schema": SCHEMA_VERSION, "algorithm": self.id, "seed": self.seed, "steps": self.steps,
                                 "budget": self.budget, "meta": meta or {}, "bins": list(self.bins),
                                 "Q": {j: {",".join(map(str, k)): v for k, v in t.items()} for j, t in self.Q.items()}})

    def load(self, path):
        d = json.load(open(path, encoding="utf-8"))
        if d.get("schema") != SCHEMA_VERSION or d.get("algorithm") != self.id:
            raise ValueError("incompatible checkpoint")
        self.steps, self.seed, self.bins = d["steps"], d["seed"], tuple(d["bins"])
        self.Q = {j: {tuple(int(x) for x in k.split(",")): list(v) for k, v in t.items()} for j, t in d["Q"].items()}
        return d

    def supports(self, jid, raw):
        return tab_key(raw, self.bins) in self.Q[jid]
