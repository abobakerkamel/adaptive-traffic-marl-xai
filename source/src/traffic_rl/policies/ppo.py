import numpy as np, torch, torch.nn as nn
from ._neural import NeuralPolicy, mlp, gae, normalize
from .. import JUNCTIONS

def ppo_policy_loss(logp, old_logp, adv, eps):
    ratio = torch.exp(logp - old_logp)
    return -torch.min(ratio * adv, torch.clamp(ratio, 1 - eps, 1 + eps) * adv).mean()

class PPO(NeuralPolicy):
    id = "ppo"
    def __init__(self, cfg, seed=0):
        super().__init__(cfg, seed)
        self.critics = {j: mlp(16, 1, self.n["hidden"]) for j in JUNCTIONS}
        self.opt = {j: torch.optim.Adam(list(self.actors[j].parameters()) + list(self.critics[j].parameters()), lr=self.n["lr"]) for j in JUNCTIONS}

    def update(self):
        n, stats, bnd = self.n, {}, self._boundary()
        for j in JUNCTIONS:
            obs, nxt, mk, ac, rw = self._arrays(j)
            with torch.no_grad():
                v = self.critics[j](obs).squeeze(-1).numpy(); nv = self.critics[j](nxt).squeeze(-1).numpy()
                old_lp, _ = self._logp_ent(j, obs, mk, ac)
            adv = gae(rw, v, nv, bnd, n["gamma"], n["lam"])
            ret = torch.as_tensor(adv + v); advn = torch.as_tensor(normalize(adv))
            T = len(rw); last = {}
            for _ in range(n["ppo_epochs"]):
                perm = torch.randperm(T, generator=self.gen)
                for s in range(0, T, n["minibatch"]):
                    idx = perm[s:s + n["minibatch"]]
                    lp, ent = self._logp_ent(j, obs[idx], mk[idx], ac[idx])
                    pg = ppo_policy_loss(lp, old_lp[idx], advn[idx], n["eps_clip"])
                    vloss = nn.functional.mse_loss(self.critics[j](obs[idx]).squeeze(-1), ret[idx])
                    loss = pg + n["vf"] * vloss - n["ent"] * ent.mean()
                    self.opt[j].zero_grad(); loss.backward()
                    self._clip(list(self.actors[j].parameters()) + list(self.critics[j].parameters())); self.opt[j].step()
                    last = {"loss": float(loss.detach()), "entropy": float(ent.mean().detach()), "value_loss": float(vloss.detach())}
            stats[j] = last
        self.buf = []
        return stats

    _state = lambda self: {"actors": {j: m.state_dict() for j, m in self.actors.items()}, "critics": {j: m.state_dict() for j, m in self.critics.items()},
                           "opt": {j: o.state_dict() for j, o in self.opt.items()}}

    def _restore(self, s):
        for j in JUNCTIONS:
            self.actors[j].load_state_dict(s["actors"][j]); self.critics[j].load_state_dict(s["critics"][j]); self.opt[j].load_state_dict(s["opt"][j])
