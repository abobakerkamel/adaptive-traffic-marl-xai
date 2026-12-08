"""Held-out evaluation, paired aggregation against Fixed-Time, plots, replay export, benchmark orchestration."""
import csv, json, math
from pathlib import Path
from . import xai
from .config import config_hash
from .policies import make_policy
from .simrun import ensure_network, make_core, run_episode
from .train import ckpt_path, train
from . import replay as rp

METRICS = ["mean_stationary_wait_entered_s", "mean_stationary_wait_arrived_s", "queue_mean", "queue_p95", "throughput_veh_per_h",
           "completion_fraction", "running_at_horizon", "never_inserted", "phase_changes", "eval_reward"]
T975 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23}

def load_policy(cfg, alg, seed, workdir):
    p = make_policy(alg, cfg, seed)
    if alg not in ("fixed_time", "fixed_time_15"):
        p.load(str(ckpt_path(workdir, alg, seed)))
    return p

def evaluate_run(cfg, net, policy, scenario, dseed, workdir, ckpt_id, record=False):
    frames = []
    run_id = f"{policy.id}_{ckpt_id}_{scenario}_{dseed}"
    core, dh = make_core(cfg, net, scenario, dseed, run_id, frames.append if record else None, workdir)
    summary, ep_reward = run_episode(core, policy, "predict", ckpt_id)
    summary["eval_reward"] = ep_reward
    valid = not summary["invalid_reasons"]
    row = {"run_id": run_id, "controller": policy.id, "checkpoint": ckpt_id, "scenario": scenario, "demand_seed": dseed,
           "demand_hash": dh, "valid": valid, **summary, "invalid_reasons": ";".join(summary["invalid_reasons"])}
    return row, frames, core.decisions, dh

def _mean(x):
    x = [v for v in x if v is not None]
    return sum(x) / len(x) if x else None

def _ci(diffs):
    n = len(diffs)
    if n == 0:
        return None, None, 0
    m = sum(diffs) / n
    if n == 1:
        return m, None, 1
    sd = math.sqrt(sum((d - m) ** 2 for d in diffs) / (n - 1))
    t = T975.get(n - 1, 1.96)
    return m, t * sd / math.sqrt(n), n

def aggregate(rows):
    """rows: dicts (one per controller/checkpoint/scenario/demand seed). Checkpoints are averaged within demand seed BEFORE pairing
    with Fixed-Time by demand seed. Invalid runs are excluded and counted."""
    ok = [r for r in rows if r.get("valid", True) in (True, "True", "true")]
    out = {"invalid_runs": len(rows) - len(ok), "scenarios": {}}
    for scen in sorted({r["scenario"] for r in ok}):
        sr = [r for r in ok if r["scenario"] == scen]
        per = {}
        for ctl in sorted({r["controller"] for r in sr}):
            by_seed = {}
            for r in sr:
                if r["controller"] == ctl:
                    by_seed.setdefault(int(r["demand_seed"]), []).append(r)
            per[ctl] = {s: {m: _mean([_f(x.get(m)) for x in rs]) for m in METRICS} | {"n_checkpoints": len(rs)} for s, rs in by_seed.items()}
        fixed = per.get("fixed_time", {})
        res = {}
        for ctl, seeds in per.items():
            entry = {"demand_seeds": sorted(seeds), "n_demand_seeds": len(seeds),
                     "n_checkpoints": max((v["n_checkpoints"] for v in seeds.values()), default=0)}
            for m in METRICS:
                vals = [seeds[s][m] for s in seeds]
                entry[m] = _mean(vals)
                if ctl != "fixed_time":
                    diffs = [seeds[s][m] - fixed[s][m] for s in seeds if s in fixed and seeds[s][m] is not None and fixed[s][m] is not None]
                    mean_d, half, n = _ci(diffs)
                    entry[m + "_delta_vs_fixed"] = {"mean": mean_d, "ci95_half": half, "n_pairs": n}
            res[ctl] = entry
        out["scenarios"][scen] = res
    return out

def _f(x):
    if x in (None, "", "None"):
        return None
    return float(x)

def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

def plots(agg, curves_dir, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    scens = list(agg["scenarios"])
    for metric, label, fname in (("mean_stationary_wait_entered_s", "Mean stationary wait, entered cohort (s)", "wait_by_controller.png"),
                                 ("queue_mean", "Mean halted vehicles in network (count)", "queue_by_controller.png"),
                                 ("throughput_veh_per_h", "Throughput (completed cohort vehicles per hour)", "throughput_by_controller.png")):
        fig, axs = plt.subplots(1, max(1, len(scens)), figsize=(4.6 * max(1, len(scens)), 3.8), squeeze=False)
        for ax, sc in zip(axs[0], scens):
            ctls = list(agg["scenarios"][sc]); vals = [agg["scenarios"][sc][c][metric] or 0 for c in ctls]
            ax.bar(range(len(ctls)), vals); ax.set_xticks(range(len(ctls))); ax.set_xticklabels(ctls, rotation=35, ha="right")
            ax.set_title(sc); ax.set_ylabel(label)
        fig.tight_layout(); fig.savefig(out / fname, dpi=130); plt.close(fig)
    curves = [json.loads(p.read_text()) for p in sorted(Path(curves_dir).glob("checkpoints/*/curve.json"))]
    if curves:
        fig, ax = plt.subplots(figsize=(6.4, 4))
        for c in curves:
            xs = [e["steps"] for e in c["curve"]]; ys = [e["eval_reward"] for e in c["curve"]]
            ax.plot(xs, ys, alpha=0.35, linewidth=0.8)
            k = max(1, min(10, len(ys) // 3)); roll = [sum(ys[max(0, i - k + 1):i + 1]) / len(ys[max(0, i - k + 1):i + 1]) for i in range(len(ys))]
            ax.plot(xs, roll, label=f"{c['algorithm']} s{c['seed']} (rolling mean, {k} ep)")
        ax.set_xlabel("Joint environment decisions"); ax.set_ylabel("Episode evaluation reward (sum of network-mean local rewards)")
        ax.legend(fontsize=6); fig.tight_layout(); fig.savefig(out / "learning_curves.png", dpi=130); plt.close(fig)

def _train_job(cfg, alg, seed, workdir):
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass
    return train(cfg, alg, seed, workdir, print)

def benchmark(cfg, workdir="build", resume=False, log=print, export_scenario=None, workers=None):
    work = Path(workdir); work.mkdir(parents=True, exist_ok=True)
    net = ensure_network(cfg, workdir)
    tc, ec = cfg["train"], cfg["eval"]
    learners = [a for a in tc["algorithms"] if a != "fixed_time"]
    jobs = []
    for alg in learners:
        for seed in tc["policy_seeds"]:
            p = ckpt_path(workdir, alg, seed)
            if resume and p.exists() and (p.parent / "curve.json").exists():
                log(f"skip trained {alg} s{seed}"); continue
            jobs.append((alg, seed))
    workers = max(1, int(workers or tc.get("workers", 1)))
    if workers > 1 and len(jobs) > 1:
        from concurrent.futures import ProcessPoolExecutor
        log(f"training {len(jobs)} runs with {workers} parallel workers")
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [(ex.submit(_train_job, cfg, a, s, workdir), a, s) for a, s in jobs]
            failed = []
            for f, a, s in futs:
                try:
                    f.result()
                except Exception as e:
                    log(f"worker failed for {a} s{s}: {type(e).__name__}: {e}; will retry alone")
                    failed.append((a, s))
        for a, s in failed:
            train(cfg, a, s, workdir, log)
    else:
        for alg, seed in jobs:
            train(cfg, alg, seed, workdir, log)
    rows, entries = [], []
    export_scenario = export_scenario or ("rush" if "rush" in ec["scenarios"] else ec["scenarios"][-1])
    export_set = set(ec.get("export_scenarios") or [export_scenario])
    first = ec["heldout_seeds"][0]
    extras = list(ec.get("extra_baselines", []))
    ctrls = [("fixed_time", 0)] + [(e, 0) for e in extras] + [(a, s) for a in learners for s in tc["policy_seeds"]]
    for scen in ec["scenarios"]:
        for dseed in ec["heldout_seeds"]:
            for alg, seed in ctrls:
                ck = "none" if (alg == "fixed_time" or alg in extras) else f"s{seed}"
                rec = scen in export_set and dseed == first and (alg == "fixed_time" or alg in extras or seed == tc["policy_seeds"][0])
                pol = load_policy(cfg, alg, seed, workdir)
                row, frames, decisions, dh = evaluate_run(cfg, net, pol, scen, dseed, workdir, ck, record=rec)
                rows.append(row)
                log(f"eval {row['run_id']} wait={row['mean_stationary_wait_entered_s']} valid={row['valid']}")
                if rec and row["valid"]:
                    entries.append(export_replay(cfg, net, work, pol, row, frames, decisions, dh))
    write_csv(work / "runs.csv", rows)
    agg = aggregate(rows)
    agg["provenance"] = {"profile": cfg["profile"], "configHash": config_hash(cfg), "mapId": net["mapId"], "trainDecisions": tc["decisions"],
                         "policySeeds": tc["policy_seeds"], "heldoutSeeds": ec["heldout_seeds"], "scenarios": ec["scenarios"]}
    (work / "summary.json").write_text(json.dumps(agg, indent=1))
    flat = [{"scenario": sc, "controller": c, **{k: v for k, v in e.items() if not isinstance(v, (dict, list))}} for sc, d in agg["scenarios"].items() for c, e in d.items()]
    write_csv(work / "summary.csv", flat)
    plots(agg, work, work / "plots")
    mp = json.loads((Path(workdir) / "network" / "map.json").read_text())
    rp.write_catalog(work / "replays", entries, mp)
    return agg

def export_replay(cfg, net, work, policy, row, frames, decisions, dh):
    """Write replay bundle + XAI (rule + counterfactual + feature importance) for every logged decision of a learned controller."""
    for d in decisions:
        d["xai"] = {"rule": xai.rule_explanation(d, cfg)}
        if not policy.id.startswith("fixed_time"):
            d["xai"]["counterfactual"] = xai.counterfactual(policy, d)
            d["xai"]["importance"] = xai.feature_importance(policy, d)
    info = {"runId": row["run_id"], "algorithm": row["controller"], "scenario": row["scenario"], "seed": row["demand_seed"],
            "demandHash": dh, "checkpoint": row["checkpoint"], "mapId": net["mapId"], "warmup": cfg["sim"]["warmup"], "horizon": cfg["sim"]["horizon"],
            "source": "sumo-traci"}
    meta = rp.write_run(work / "replays", row["run_id"], info, frames, decisions, {k: row[k] for k in METRICS if k in row})
    return meta
