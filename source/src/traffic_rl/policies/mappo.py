"""This project's MAPPO variant: 4 independent local actors, 1 centralized critic on the ordered 64-float joint observation,
team reward = mean_j r_j, PPO clipped objective per actor, joint critic target counted once per minibatch."""
import numpy as np, torch, torch.nn as nn
from ._neural import NeuralPolicy, mlp, gae, normalize
from .ppo import ppo_policy_loss
from .. import JUNCTIONS

class MAPPO(NeuralPolicy):
    id = "mappo"
    def __init__(self, cfg, seed=0):
        super().__init__(cfg, seed)
        self.critic = mlp(16 * len(JUNCTIONS), 1, self.n["hidden"])
        params = [p for a in self.actors.values() for p in a.parameters()] + list(self.critic.parameters())
        self.params = params
        self.opt = torch.optim.Adam(params, lr=self.n["lr"])

    def _joint(self, key):
        return torch.as_tensor(np.stack([np.concatenate([b[key][j] for j in JUNCTIONS]) for b in self.buf]), dtype=torch.float32)

    def update(self):
        n, bnd = self.n, self._boundary()
        jo, jn = self._joint(0), self._joint(4)
        team = np.asarray([np.mean([b[3][j] for j in JUNCTIONS]) for b in self.buf], dtype=np.float32)
        with torch.no_grad():
            v = self.critic(jo).squeeze(-1).numpy(); nv = self.critic(jn).squeeze(-1).numpy()
        adv = gae(team, v, nv, bnd, n["gamma"], n["lam"])
        ret = torch.as_tensor(adv + v); advn = torch.as_tensor(normalize(adv))
        arr = {j: self._arrays(j) for j in JUNCTIONS}
        with torch.no_grad():
            old = {j: self._logp_ent(j, arr[j][0], arr[j][2], arr[j][3])[0] for j in JUNCTIONS}
        T, last = len(team), {}
        for _ in range(n["ppo_epochs"]):
            perm = torch.randperm(T, generator=self.gen)
            for s in range(0, T, n["minibatch"]):
                idx = perm[s:s + n["minibatch"]]
                loss = n["vf"] * nn.functional.mse_loss(self.critic(jo[idx]).squeeze(-1), ret[idx])
                for j in JUNCTIONS:
                    obs, _, mk, ac, _ = arr[j]
                    lp, ent = self._logp_ent(j, obs[idx], mk[idx], ac[idx])
                    loss = loss + ppo_policy_loss(lp, old[j][idx], advn[idx], n["eps_clip"]) - n["ent"] * ent.mean()
                    last[j] = {"entropy": float(ent.mean().detach())}
                self.opt.zero_grad(); loss.backward(); self._clip(self.params); self.opt.step()
                last["loss"] = float(loss.detach())
        self.buf = []
        return last

    def value(self, joint_vec):
        with torch.no_grad():
            return float(self.critic(torch.as_tensor(joint_vec, dtype=torch.float32)))

    def _state(self):
        return {"actors": {j: m.state_dict() for j, m in self.actors.items()}, "critic": self.critic.state_dict(), "opt": self.opt.state_dict()}

    def _restore(self, s):
        for j in JUNCTIONS:
            self.actors[j].load_state_dict(s["actors"][j])
        self.critic.load_state_dict(s["critic"]); self.opt.load_state_dict(s["opt"])
