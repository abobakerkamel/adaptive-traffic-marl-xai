"""Training runner shared by all learners. Budgets count JOINT environment decisions."""
import json, time
from pathlib import Path
from . import JUNCTIONS
from .config import config_hash
from .policies import make_policy
from .simrun import ensure_network, make_core

def ckpt_path(workdir, alg, seed):
    ext = "json" if alg in ("q_learning", "sarsa") else "pt"
    return Path(workdir) / "checkpoints" / f"{alg}_s{seed}" / f"final.{ext}"

def train(cfg, alg, seed, workdir="build", log=print):
    net = ensure_network(cfg, workdir)
    tc = cfg["train"]
    policy = make_policy(alg, cfg, seed)
    budget, scen, dseeds = tc["decisions"], tc["scenarios"], tc["train_demand_seeds"]
    policy.budget = budget
    out = ckpt_path(workdir, alg, seed); out.parent.mkdir(parents=True, exist_ok=True)
    curve, ep, steps, t0 = [], 0, 0, time.time()
    while steps < budget:
        scenario, dseed = scen[ep % len(scen)], dseeds[ep % len(dseeds)]
        core, _ = make_core(cfg, net, scenario, dseed, f"train_{alg}_{seed}_{ep}", None, workdir)
        obs = core.reset()
        ep_eval, ep_own, stats = 0.0, 0.0, {}
        nxt_action = None
        try:
            while not core.done and steps < budget:
                cur, acts, info = obs, {}, {}
                for j in JUNCTIONS:
                    if alg == "sarsa" and nxt_action is not None:
                        p = nxt_action[j]
                    else:
                        p = policy.sample(j, cur[j]["raw"], cur[j]["vector"], cur[j]["mask"], core.t)
                    acts[j] = p["target"]; info[j] = {"controller": alg, "scores": p["scores"], "scoreType": p["scoreType"], "decisionMode": p["mode"]}
                obs, rew_raw, term, trunc, sinfo = core.step(acts, info)
                pen = float(cfg.get("reward", {}).get("switch_penalty", 0.0))
                rew = {j: rew_raw[j] - (pen if sinfo[j]["switched"] else 0.0) for j in JUNCTIONS}   # training signal only
                boundary = all(trunc.values())
                if alg in ("q_learning", "sarsa"):
                    nxt_action = {j: policy.sample(j, obs[j]["raw"], obs[j]["vector"], obs[j]["mask"], core.t) for j in JUNCTIONS} if alg == "sarsa" else None
                    for j in JUNCTIONS:
                        policy.update(j, cur[j]["raw"], acts[j], rew[j], obs[j]["raw"], obs[j]["mask"],
                                      nxt_action[j]["target"] if nxt_action else None, terminal=False)
                    policy.steps += 1
                    if boundary:
                        nxt_action = None   # do not carry the sampled action across the episode reset
                elif alg in ("a2c", "ppo", "mappo"):
                    policy.record({j: cur[j]["vector"] for j in JUNCTIONS}, {j: cur[j]["mask"] for j in JUNCTIONS}, acts, rew,
                                  {j: obs[j]["vector"] for j in JUNCTIONS}, boundary)
                    if policy.ready():
                        stats = policy.update()
                steps += 1
                r = sum(rew_raw.values()) / len(rew_raw)   # reported reward stays unshaped
                ep_eval += r; ep_own += r
            if alg in ("a2c", "ppo", "mappo") and policy.buf and steps >= budget:
                stats = policy.update()
        finally:
            core.close()
        curve.append({"episode": ep, "scenario": scenario, "demandSeed": dseed, "steps": steps, "eval_reward": ep_eval,
                      "own_reward": ep_own, "elapsed_s": time.time() - t0, "epsilon": getattr(policy, "eps", lambda: None)() if alg in ("q_learning", "sarsa") else None,
                      "update_stats": stats})
        log(f"[{alg} s{seed}] ep {ep} {scenario}/{dseed} steps {steps}/{budget} reward {ep_eval:.2f}")
        ep += 1
        if ep % 10 == 0:
            policy.save(str(out), {"partial": True, "configHash": config_hash(cfg)})
    policy.save(str(out), {"partial": False, "configHash": config_hash(cfg), "budget": budget, "stepsDone": steps, "episodes": ep})
    (out.parent / "curve.json").write_text(json.dumps({"algorithm": alg, "seed": seed, "budget": budget, "stepsDone": steps, "curve": curve}))
    return str(out)
