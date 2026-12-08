"""Glue: build/cached network + demand, construct a TrafficCore on genuine SUMO, run one controller episode."""
import itertools, json, os
from pathlib import Path
from . import JUNCTIONS, network, demand
from .config import config_hash
from .engine import TraciEngine
from .env import TrafficCore

_label = itertools.count()

def ensure_network(cfg, workdir):
    d = Path(workdir) / "network"
    meta, mid = network.write_sources(cfg, d)
    net = d / "net.net.xml"
    stamp = d / "net.hash"
    if not (net.exists() and stamp.exists() and stamp.read_text() == mid):
        network.build_network(cfg, d)
        stamp.write_text(mid)
    (d / "map.json").write_text(json.dumps(network.export_map(meta, mid)), encoding="utf-8")
    return {"net": str(net), "meta": meta, "mapId": mid}

def make_core(cfg, net, scenario, dseed, run_id, recorder=None, workdir="build"):
    vehicles = demand.generate(cfg, scenario, dseed, net["meta"])
    dh = demand.demand_hash(vehicles)
    rou = Path(workdir) / "demand" / f"{scenario}_{dseed}_{dh}.rou.xml"
    rou.parent.mkdir(parents=True, exist_ok=True)
    if not rou.exists():   # atomic: parallel workers may race on the same demand file
        tmp = rou.with_name(f"{rou.name}.{os.getpid()}.tmp")
        demand.write_rou(cfg, vehicles, net["meta"], tmp)
        try:
            os.replace(tmp, rou)
        except OSError:
            if os.path.exists(tmp):
                os.remove(tmp)
    label = f"t{os.getpid()}_{next(_label)}"
    core = TrafficCore(cfg, net["meta"], vehicles, lambda: TraciEngine(net["net"], str(rou), label, seed=dseed), run_id, recorder)
    return core, dh

def run_episode(core, policy, mode="predict", checkpoint_id=None, on_step=None):
    """Run one full episode with `policy`. mode: predict (deterministic) | sample. Always closes the engine."""
    try:
        obs = core.reset()
        ep_reward = 0.0
        while not core.done:
            acts, info = {}, {}
            for j in JUNCTIONS:
                fn = policy.predict if mode == "predict" else policy.sample
                p = fn(j, obs[j]["raw"], obs[j]["vector"], obs[j]["mask"], core.t)
                acts[j] = p["target"]
                info[j] = {"controller": policy.id, "checkpointId": checkpoint_id, "scores": p["scores"],
                           "scoreType": p["scoreType"], "decisionMode": p["mode"], "scheduledTarget": p.get("scheduledTarget")}
            prev = obs
            obs, rew, term, trunc, _ = core.step(acts, info)
            ep_reward += sum(rew.values()) / len(rew)
            if on_step:
                on_step(prev, acts, info, rew, obs, all(trunc.values()))
        return core.summary(), ep_reward
    finally:
        core.close()
