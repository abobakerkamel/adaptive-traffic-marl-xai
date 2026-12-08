"""Builds a SYNTHETIC replay (toy kinematics, NOT SUMO) to exercise the viewer. Output is flagged genuine=False and shows a red banner.
Never used as evidence and never shipped in the public demo."""
import json, math, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from traffic_rl import config, network, demand, observation as ob, xai, replay as rp, JUNCTIONS
from traffic_rl.signals import JunctionSignal, fixed_target
from traffic_rl.policies.tabular import Tabular
from traffic_rl.policies.fixed import FixedTime

def run_toy(cfg, meta, vehicles, controller, horizon, warm):
    routes = {r: [network.coords(n) for n in v["nodes"]] for r, v in meta["routes"].items()}
    names = {r: v["nodes"] for r, v in meta["routes"].items()}
    cum = {}
    for r, pts in routes.items():
        d = [0.0]
        for a, b in zip(pts, pts[1:]): d.append(d[-1] + math.dist(a, b))
        cum[r] = d
    axes = ["NS", "EW"] * 4  # abstract 8 links
    sigs = {j: JunctionSignal(j, axes) for j in JUNCTIONS}
    for s in sigs.values(): s.update(0)
    pol = FixedTime(cfg) if controller == "fixed_time" else Tabular("q_learning", cfg)
    act, pending = [], sorted(vehicles, key=lambda v: v["depart"])
    stationary, arrived, inserted, frames, decisions = {}, set(), {}, [], []
    counter, last_dec, qticks = 0, {j: None for j in JUNCTIONS}, []
    for t in range(horizon):
        while pending and pending[0]["depart"] <= t:
            v = pending.pop(0); v.update(s=0.0, v_=8.0, brake=False); act.append(v); inserted[v["id"]] = t
        if t % 5 == 0:   # decision boundary
            obs = {}
            for j in JUNCTIONS:
                ap = {}
                for side, eid in meta["approaches"][j].items():
                    on = [v for v in act if _edge_of(v, names, cum) == eid]
                    cap = ob.capacity(2 * meta["edges"][eid]["length"])
                    ap[side] = {"count": len(on), "halting": sum(1 for v in on if v["v_"] < .1), "meanSpeed": 0.0, "capacity": cap, "laneIds": [f"{eid}_0", f"{eid}_1"]}
                obs[j] = ob.make_raw(ap, sigs[j], t)
            for j in JUNCTIONS:
                raw, mask = obs[j], sigs[j].mask(t)
                if t < warm:
                    want = fixed_target(t, JUNCTIONS.index(j), cfg); p = {"target": want if mask[want] else sigs[j].applied_target(), "scores": [None, None], "scoreType": "schedule", "mode": "schedule"}
                elif controller == "fixed_time":
                    p = pol.predict(j, raw, None, mask, t)
                else:
                    k = ob.tab_key(raw); qn, qe, dn, de = k[0], k[1], k[2], k[3]
                    pol.q(j, k, create=True)[:] = [qn * 2 + dn + (.1 if raw["target"] == 0 else 0), qe * 2 + de + (.1 if raw["target"] == 1 else 0)]
                    p = pol.predict(j, raw, None, mask, t)
                a = sigs[j].request(p["target"], t); counter += 1; did = f"FIXTURE_{controller}:{counter:06d}"; last_dec[j] = did
                if t >= warm:
                    rec = {"decisionId": did, "runId": f"FIXTURE_{controller}", "t": t, "junctionId": j, "controller": controller, "checkpointId": "fixture",
                           "obsRaw": raw, "obsVector": [float(x) for x in ob.vector(raw)], "mask": mask, "actualPhase": raw["phase"], "selectedTarget": p["target"],
                           "scores": p["scores"], "scoreType": p["scoreType"], "decisionMode": p["mode"], "scheduledTarget": p.get("scheduledTarget"), "reward": 0.0, "nextCheckTime": t + 5}
                    rec["xai"] = {"rule": xai.rule_explanation(rec, cfg)}
                    if controller != "fixed_time": rec["xai"]["counterfactual"] = xai.counterfactual(pol, rec)
                    if controller != "fixed_time": rec["xai"]["importance"] = xai.feature_importance(pol, rec)
                    decisions.append(rec)
        for j, s in sigs.items(): pass
        _move(act, sigs, meta, names, cum, t)
        for v in list(act):
            if v["s"] >= cum[v["route"]][-1] - .5: act.remove(v); arrived.add(v["id"])
        for v in act:
            stationary[v["id"]] = stationary.get(v["id"], 0) + (1 if v["v_"] < .1 else 0)
        if t >= warm: qticks.append(sum(1 for v in act if v["v_"] < .1))
        for s in sigs.values(): s.update(t + 1)
        vs = []
        for v in act:
            x, y, hd, lane = _pos(v, routes, cum, names)
            vs.append({"id": v["id"], "x_m": round(x, 2), "y_m": round(y, 2), "heading_deg": round(hd, 1), "speed_mps": round(v["v_"], 2), "type": v["vtype"], "braking": v["brake"], "laneId": lane, "routeId": v["route"]})
        sg = [{"junctionId": j, "lamps": s.lamps(), "phase": s.phase, "target": s.applied_target(), "phaseElapsed": t + 1 - s.phase_t0, "mask": s.mask(t + 1), "decisionId": last_dec[j]} for j, s in sigs.items()]
        frames.append({"t": t + 1, "vehicles": vs, "signals": sg, "junctionMetrics": [], "networkMetrics": {"vehicles": len(vs), "halted": sum(1 for v in vs if v["speed_mps"] < .1)}})
    coh = [v for v in vehicles if warm <= v["depart"] < cfg["sim"]["depart_end"]]
    ent = [v for v in coh if v["id"] in inserted]
    metrics = {"mean_stationary_wait_entered_s": sum(stationary.get(v["id"], 0) for v in ent) / max(1, len(ent)), "queue_mean": sum(qticks) / max(1, len(qticks)),
               "throughput_veh_per_h": len([v for v in coh if v["id"] in arrived]) / (horizon - warm) * 3600, "completion_fraction": len([v for v in coh if v["id"] in arrived]) / max(1, len(coh))}
    return frames, decisions, metrics

def _seg(v, cum):
    c = cum[v["route"]]
    for i in range(len(c) - 1):
        if v["s"] < c[i + 1]: return i
    return len(c) - 2

def _edge_of(v, names, cum):
    n = names[v["route"]]; i = _seg(v, cum)
    return f"{n[i]}__{n[i + 1]}"

def _pos(v, routes, cum, names):
    pts, c = routes[v["route"]], cum[v["route"]]; i = _seg(v, cum)
    (x0, y0), (x1, y1) = pts[i], pts[i + 1]; L = math.dist((x0, y0), (x1, y1)); u = ((x1 - x0) / L, (y1 - y0) / L)
    f = v["s"] - c[i]; off = (v["lane"] + .5) * 3.2; nx, ny = u[1], -u[0]
    hd = math.degrees(math.atan2(u[0], u[1])) % 360
    return x0 + u[0] * f + nx * off, y0 + u[1] * f + ny * off, hd, f"{names[v['route']][i]}__{names[v['route']][i + 1]}_{v['lane']}"

def _move(act, sigs, meta, names, cum, t):
    groups = {}
    for v in act: groups.setdefault((v["route"], v["lane"]), []).append(v)
    for (rt, ln), vs in groups.items():
        vs.sort(key=lambda v: -v["s"]); lead = None
        for v in vs:
            vmax = 12.0 if v["vtype"] == "car" else 10.0; want = min(vmax, v["v_"] + 2.6)
            for k, nd in enumerate(names[rt]):
                if nd.startswith("J_"):
                    stop = cum[rt][k] - 9.0
                    if v["s"] <= stop + .01:
                        axis = "NS" if meta["routes"][rt]["axis"] == "NS" else "EW"
                        if sigs[nd].lamps()[axis] != "G": want = min(want, max(0.0, (stop - v["s"] - .5)))
                        break
            if lead is not None: want = min(want, max(0.0, lead["s"] - v["s"] - 8.0))
            v["brake"] = want < v["v_"] - .5; v["v_"] = want; v["s"] += want; lead = v

def build():
    cfg = config.load(ROOT / "configs" / "smoke.toml"); cfg["sim"].update(horizon=300, warmup=30, depart_end=270)
    cfg["traffic"]["vph"]["balanced"] = 300
    meta = network.build_meta(cfg); veh = demand.generate(cfg, "balanced", 2001, meta); dh = demand.demand_hash(veh)
    mp = network.export_map(meta, "FIXTURE")
    runs = []
    for ctl in ("fixed_time", "fixture_greedy"):
        import copy
        vs = copy.deepcopy(veh)
        fr, dec, met = run_toy(cfg, meta, vs, "fixed_time" if ctl == "fixed_time" else "fixture_greedy", 300, 30)
        for d in dec: d["controller"] = ctl
        info = {"runId": f"FIXTURE_{ctl}", "algorithm": ctl, "scenario": "balanced", "seed": 2001, "demandHash": dh, "checkpoint": "fixture", "mapId": "FIXTURE", "warmup": 30, "horizon": 300, "source": "FIXTURE"}
        c = rp.compact_run(fr, dec, info, 30); c["metrics"] = met; runs.append(c)
    return {"map": mp, "runs": runs, "genuine": False}

if __name__ == "__main__":
    b = build(); out = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "build" / "fixture_viewer.html"); out.parent.mkdir(parents=True, exist_ok=True)
    n = rp.build_demo_html(b, ROOT / "web" / "viewer.html", out); print("fixture viewer", out, n, "b64 bytes;", len(b["runs"][0]["frames"]), "frames")
