import numpy as np, torch, torch.nn as nn
from ._neural import NeuralPolicy, mlp, gae, normalize
from .. import JUNCTIONS

class A2C(NeuralPolicy):
    id = "a2c"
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
            adv = gae(rw, v, nv, bnd, n["gamma"], n["lam"])
            ret = torch.as_tensor(adv + v)
            advn = torch.as_tensor(normalize(adv))
            lp, ent = self._logp_ent(j, obs, mk, ac)
            pg = -(advn.detach() * lp).mean()                     # no clipped ratio
            vloss = nn.functional.mse_loss(self.critics[j](obs).squeeze(-1), ret)
            loss = pg + n["vf"] * vloss - n["ent"] * ent.mean()
            self.opt[j].zero_grad(); loss.backward()
            self._clip(list(self.actors[j].parameters()) + list(self.critics[j].parameters())); self.opt[j].step()
            stats[j] = {"loss": float(loss.detach()), "entropy": float(ent.mean().detach()), "value_loss": float(vloss.detach())}
        self.buf = []
        return stats

    def _state(self):
        return {"actors": {j: m.state_dict() for j, m in self.actors.items()}, "critics": {j: m.state_dict() for j, m in self.critics.items()},
                "opt": {j: o.state_dict() for j, o in self.opt.items()}}

    def _restore(self, s):
        for j in JUNCTIONS:
            self.actors[j].load_state_dict(s["actors"][j]); self.critics[j].load_state_dict(s["critics"][j]); self.opt[j].load_state_dict(s["opt"][j])
