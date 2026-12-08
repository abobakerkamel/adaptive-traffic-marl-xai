"""Shared pieces for A2C / PPO / MAPPO (PyTorch, CPU by default). NOT executable in the authoring sandbox (no torch) -> see docs."""
import os, random, tempfile
import numpy as np
import torch
import torch.nn as nn
from .base import Policy, choose_greedy
from .. import JUNCTIONS, SCHEMA_VERSION

NEG = -1e9

def mlp(i, o, h):
    return nn.Sequential(nn.Linear(i, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, o))

def masked_logits(logits, mask):
    return logits.masked_fill(~mask, NEG)

def gae(rewards, values, next_values, boundary, gamma, lam):
    """delta_t = r_t + gamma V(s'_t) - V(s_t); recursion is cut at every episode/rollout boundary (no leakage across resets)."""
    adv = np.zeros(len(rewards), dtype=np.float32); last = 0.0
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * next_values[t] - values[t]
        last = delta + gamma * lam * (0.0 if boundary[t] else last)
        adv[t] = last
    return adv

def normalize(a):
    return (a - a.mean()) / (a.std() + 1e-8)

class NeuralPolicy(Policy):
    trainable = True; score_type = "policy_probability"
    def __init__(self, cfg, seed=0):
        self.cfg, self.seed, self.n = cfg, seed, cfg["neural"]
        torch.manual_seed(seed)
        self.device = cfg["train"].get("device", "cpu")
        self.actors = {j: mlp(16, 2, self.n["hidden"]) for j in JUNCTIONS}
        self.gen = torch.Generator().manual_seed(seed)
        self.srng = random.Random(seed)
        self.steps = 0
        self.buf = []
        self.support = {j: [] for j in JUNCTIONS}; self.seen = {j: 0 for j in JUNCTIONS}
        self.rollout = cfg["train"]["rollout"]

    # ---- inference (uses ONLY the agent's own 16 features + mask)
    def probs(self, jid, vector, mask):
        with torch.no_grad():
            lg = masked_logits(self.actors[jid](torch.as_tensor(np.asarray(vector), dtype=torch.float32)),
                               torch.as_tensor(mask, dtype=torch.bool))
            return torch.softmax(lg, -1).numpy().astype(float)

    def predict(self, jid, raw, vector, mask, t=0):
        p = self.probs(jid, vector, mask)
        scores = [float(p[i]) if mask[i] else None for i in (0, 1)]
        tgt, mode = choose_greedy([float(p[0]) if mask[0] else -1.0, float(p[1]) if mask[1] else -1.0], mask, raw["target"])
        return {"target": tgt, "scores": scores, "scoreType": "policy_probability", "mode": mode}

    def sample(self, jid, raw, vector, mask, t=0):
        legal = [i for i in (0, 1) if mask[i]]
        p = self.probs(jid, vector, mask)
        if len(legal) == 1:
            tgt, mode = legal[0], "safety_mask"
        else:
            tgt, mode = int(torch.multinomial(torch.as_tensor(p, dtype=torch.float32), 1, generator=self.gen).item()), "sampled"
        self._observe_support(jid, vector, mask)
        return {"target": tgt, "scores": [float(p[i]) if mask[i] else None for i in (0, 1)],
                "scoreType": "policy_probability", "mode": mode}

    # ---- reservoir of training observations (<=2000 per junction) used for counterfactual support labels
    def _observe_support(self, jid, vector, mask):
        self.seen[jid] += 1
        item = {"v": [float(x) for x in vector], "m": [bool(x) for x in mask]}
        if len(self.support[jid]) < 2000:
            self.support[jid].append(item)
        else:
            k = self.srng.randrange(self.seen[jid])
            if k < 2000:
                self.support[jid][k] = item

    def supports(self, jid, vector, mask, thresh=0.25):
        v = np.asarray(vector)
        for s in self.support[jid]:
            if s["m"] == [bool(x) for x in mask] and np.allclose(s["v"][8:12], v[8:12]) and np.abs(np.asarray(s["v"]) - v).sum() <= thresh:
                return True
        return False

    # ---- training data
    def record(self, obs, masks, actions, rewards, next_obs, boundary):
        self.buf.append((obs, masks, actions, rewards, next_obs, bool(boundary)))
        self.steps += 1

    def ready(self):
        return len(self.buf) >= self.rollout

    def _arrays(self, j):
        obs = torch.as_tensor(np.stack([b[0][j] for b in self.buf]), dtype=torch.float32)
        nxt = torch.as_tensor(np.stack([b[4][j] for b in self.buf]), dtype=torch.float32)
        mk = torch.as_tensor([b[1][j] for b in self.buf], dtype=torch.bool)
        ac = torch.as_tensor([b[2][j] for b in self.buf], dtype=torch.long)
        rw = np.asarray([b[3][j] for b in self.buf], dtype=np.float32)
        return obs, nxt, mk, ac, rw

    def _boundary(self):
        b = [x[5] for x in self.buf]; b[-1] = True
        return b

    def _logp_ent(self, j, obs, mk, ac):
        lp_all = torch.log_softmax(masked_logits(self.actors[j](obs), mk), -1)
        lp = lp_all.gather(1, ac[:, None]).squeeze(1)
        ent = -(lp_all.exp() * lp_all).sum(-1)
        return lp, ent

    def _clip(self, params):
        nn.utils.clip_grad_norm_(params, self.n["clip_grad"])

    # ---- persistence: tensors only, loaded with weights_only=True (never untrusted pickle)
    def _state(self):
        raise NotImplementedError

    def _restore(self, d):
        raise NotImplementedError

    def save(self, path, meta=None):
        d = {"schema": SCHEMA_VERSION, "algorithm": self.id, "seed": self.seed, "steps": self.steps, "meta": meta or {},
             "support": self.support, "gen_state": self.gen.get_state(), "state": self._state()}
        dirn = os.path.dirname(os.path.abspath(path)); os.makedirs(dirn, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=dirn, suffix=".tmp"); os.close(fd)
        torch.save(d, tmp); os.replace(tmp, path)

    def load(self, path):
        d = torch.load(path, map_location="cpu", weights_only=True)
        if d.get("schema") != SCHEMA_VERSION or d.get("algorithm") != self.id:
            raise ValueError("incompatible checkpoint")
        self.steps, self.seed, self.support = d["steps"], d["seed"], d["support"]
        self.gen.set_state(d["gen_state"]); self._restore(d["state"])
        return d
