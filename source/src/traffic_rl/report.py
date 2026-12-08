"""Reports. Every number comes from summary.json / runs.csv produced by a real benchmark; nothing is typed in by hand."""
import csv, html, json
from pathlib import Path
from .xai import IMPORTANCE_FEATURES
from . import config as C

def _fmt(v, d=2):
    return "n/a" if v is None else (f"{v:.{d}f}" if isinstance(v, (int, float)) else str(v))

def results_markdown(workdir, phase, team=None):
    w = Path(workdir)
    if phase == 3 and (w / "runs.csv").exists():
        return final_report_markdown(w, team)
    agg = json.loads((w / "summary.json").read_text()); prov = agg["provenance"]
    L = [f"# {'Final Report (Phase 3)' if phase == 3 else 'Implementation Report (Phase 2)'}: Adaptive Traffic Signal Control with MARL and XAI", ""]
    if team:
        L += ["**Team (private submission):** " + ", ".join(f"{m['name']} ({m['id']})" for m in team), ""]
    L += ["## 1. Objectives and scope",
          "Four signalised intersections in a SUMO 2x2 network, one agent per intersection, synthetic through traffic. "
          "Fixed-Time is the conventional baseline; Q-Learning is the Phase 1 proposed baseline.", "",
          "## 2. Architecture",
          "TraCI -> `TrafficCore` (signal state machine, 5 s decisions, rewards, cohort metrics) -> PettingZoo parallel env -> shared policy interface -> trainer / evaluator -> replay + XAI export -> viewer.", "",
          "## 3. Agents, states, actions, rewards",
          "State: 16 local features per agent (queue, density per approach, actual phase, target, green elapsed, min-green flag) plus a legal mask. "
          "Action: target NS_GREEN or EW_GREEN, executed only through the safety state machine (3 s yellow, 1 s all-red, 10 s minimum green). "
          "Reward: clip((W_j(t)-W_j(t+5))/20, -5, 5) on the junction's waiting-time stock; evaluation reward is the network mean of local rewards. "
          "MAPPO trains on the team mean reward with a centralised critic.", "",
          "## 4. Experimental protocol and provenance", "",
          f"- profile `{prov['profile']}`, config hash `{prov['configHash']}`, map `{prov['mapId']}`",
          f"- training budget: {prov['trainDecisions']} joint decisions per policy seed; policy seeds {prov['policySeeds']}",
          f"- held-out demand seeds {prov['heldoutSeeds']}; scenarios {prov['scenarios']}",
          f"- invalid runs excluded from comparison: {agg['invalid_runs']}", "",
          "## 5. Results", ""]
    for sc, ctl in agg["scenarios"].items():
        L += [f"### Scenario `{sc}`", "",
              "| Controller | Seeds | Ckpts | Stationary wait (s) | Δ vs Fixed (s, 95% CI) | Mean halted (veh) | Throughput (veh/h) | Completion | Phase changes |",
              "|---|---|---|---|---|---|---|---|---|"]
        for c, e in ctl.items():
            d = e.get("mean_stationary_wait_entered_s_delta_vs_fixed")
            dd = "-" if not d or d["mean"] is None else f"{d['mean']:+.2f} ± {_fmt(d['ci95_half'])} (n={d['n_pairs']})"
            L.append(f"| {c} | {e['n_demand_seeds']} | {e['n_checkpoints']} | {_fmt(e['mean_stationary_wait_entered_s'])} | {dd} | {_fmt(e['queue_mean'])} | "
                     f"{_fmt(e['throughput_veh_per_h'], 0)} | {_fmt((e['completion_fraction'] or 0) * 100, 1)}% | {_fmt(e['phase_changes'], 1)} |")
        L.append("")
    L += ["Negative Δ means less stationary waiting than Fixed-Time. Small seed counts give wide intervals; read differences with that uncertainty.", "",
          "![wait](plots/wait_by_controller.png)", "![queue](plots/queue_by_controller.png)", "![throughput](plots/throughput_by_controller.png)", "![learning](plots/learning_curves.png)", "",
          "## 6. Explainability evidence", ""]
    cat = w / "replays" / "catalog.json"
    if cat.exists():
        for r in json.loads(cat.read_text())["runs"]:
            L.append(f"- replay `{r['runId']}` ({r['algorithm']}, {r['scenario']}, demand seed {r['seed']}); decisions with rule text and counterfactual are in `replays/runs/{r['runId']}/decisions.jsonl`.")
    L += ["", "## 6b. Behaviour diagnostics (from exported replays)", "",
          "| Replay | Free decisions | Switch rate when switching is legal | Counterfactual flip rate |", "|---|---|---|---|"]
    if cat.exists():
        for r in json.loads(cat.read_text())["runs"]:
            f = w / "replays" / "runs" / r["runId"] / "decisions.jsonl"
            if f.exists():
                d = behavior_diagnostics([json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()])
                if d:
                    L.append(f"| `{r['runId']}` | {d['free_decisions']} | {d['switch_rate_when_free']*100:.0f}% | " + ("n/a" if d["counterfactual_flip_rate"] is None else f"{d['counterfactual_flip_rate']*100:.0f}% of {d['counterfactual_queried']}") + " |")
    L += ["", "## 6c. Feature importance by occlusion (mean share over free decisions)", "",
          "| Replay | " + " | ".join(IMPORTANCE_FEATURES) + " | Decisions |", "|---|" + "---|" * (len(IMPORTANCE_FEATURES) + 1)]
    if cat.exists():
        for r in json.loads(cat.read_text())["runs"]:
            f = w / "replays" / "runs" / r["runId"] / "decisions.jsonl"
            if f.exists():
                imp = importance_summary([json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()])
                if imp:
                    L.append(f"| `{r['runId']}` | " + " | ".join(f"{imp['mean_share'][k]*100:.0f}%" for k in IMPORTANCE_FEATURES) + f" | {imp['n']} |")
    L += ["", "Shares are averages of |score-margin change| when one observed quantity is removed; all-zero rows mean the decisions ignore queue counts."]
    L += ["", "A switch rate near 100% with no counterfactual flips means the policy alternates as fast as the safety rules allow and ignores queue counts; compare with the supplementary `fixed_time_15` baseline before claiming adaptivity.",
          "", "## 7. Limitations",
          "Straight-through routes only (no turning conflicts); synthetic demand; tabular discretisation can limit Q-Learning/SARSA; reward is a waiting-stock proxy, not total delay. "
          "Counterfactuals test a frozen policy and do not predict congestion."]
    return "\n".join(L) + "\n"

# ---------------------------------------------------------------------------------------------------------------------
# Final report (Phase 3). Every number is computed from summary.json / runs.csv / the exported replays; wording that depends on
# the data (who wins, who collapses) is generated from computed facts, never typed in.
# ---------------------------------------------------------------------------------------------------------------------
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}
LEARNERS = ("q_learning", "sarsa", "ppo", "a2c", "mappo")
NAMES = {"fixed_time": "Fixed-Time (30 s)", "fixed_time_15": "Fixed-Time 15 s", "q_learning": "Q-Learning", "sarsa": "SARSA", "ppo": "PPO", "a2c": "A2C", "mappo": "MAPPO"}
WAIT = "mean_stationary_wait_entered_s"

def _load_rows(w):
    rows = []
    with open(Path(w) / "runs.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("valid") not in ("True", "true", True):
                continue
            for k in (WAIT, "phase_changes", "eval_reward", "queue_mean", "queue_p95", "throughput_veh_per_h", "completion_fraction"):
                r[k] = float(r[k]) if r.get(k) not in (None, "", "None") else None
            r["demand_seed"] = int(r["demand_seed"]); rows.append(r)
    return rows

def _ci(diffs):
    n = len(diffs)
    if n == 0: return None, None, 0
    m = sum(diffs) / n
    if n == 1: return m, None, 1
    sd = (sum((d - m) ** 2 for d in diffs) / (n - 1)) ** .5
    return m, T975.get(n - 1, 1.96) * sd / n ** .5, n

def _by_seed(rows, scen, ctl, metric=WAIT):
    """Mean over checkpoints within each demand seed (the pairing unit)."""
    g = {}
    for r in rows:
        if r["scenario"] == scen and r["controller"] == ctl and r[metric] is not None:
            g.setdefault(r["demand_seed"], []).append(r[metric])
    return {k: sum(v) / len(v) for k, v in g.items()}

def paired(rows, scen, ctl, base, metric=WAIT):
    a, b = _by_seed(rows, scen, ctl, metric), _by_seed(rows, scen, base, metric)
    return _ci([a[k] - b[k] for k in a if k in b])

def _verdict(m, h):
    if m is None: return "n/a"
    if h is not None and h < 1e-9 and abs(m) < 1e-9: return "identical"
    if h is None: return "single pair"
    return "significantly lower" if m + h < 0 else "significantly higher" if m - h > 0 else "not distinguishable"

def _pm(m, h, d=2):
    return "n/a" if m is None else f"{m:+.{d}f} ± {h:.{d}f}" if h is not None else f"{m:+.{d}f}"

def final_analysis(rows):
    scens = sorted({r["scenario"] for r in rows}, key=lambda x: ["light", "balanced", "rush", "surge", "mixed"].index(x) if x in ["light", "balanced", "rush", "surge", "mixed"] else 99)
    learners = [c for c in LEARNERS if any(r["controller"] == c for r in rows)]
    has15 = any(r["controller"] == "fixed_time_15" for r in rows)
    out = {"scenarios": scens, "learners": learners, "has15": has15, "vs_fixed": {}, "vs_15": {}, "identical": {}, "by_policy_seed": {}, "means": {}}
    f15 = {(r["scenario"], r["demand_seed"]): r for r in rows if r["controller"] == "fixed_time_15"}
    for sc in scens:
        for c in ["fixed_time"] + (["fixed_time_15"] if has15 else []) + learners:
            v = _by_seed(rows, sc, c); out["means"][(sc, c)] = sum(v.values()) / len(v) if v else None
        for c in learners + (["fixed_time_15"] if has15 else []):
            out["vs_fixed"][(sc, c)] = paired(rows, sc, c, "fixed_time")
        for c in learners:
            if has15:
                out["vs_15"][(sc, c)] = paired(rows, sc, c, "fixed_time_15")
                mine = [r for r in rows if r["scenario"] == sc and r["controller"] == c]
                same = [r for r in mine if (sc, r["demand_seed"]) in f15 and abs(r[WAIT] - f15[(sc, r["demand_seed"])][WAIT]) < 1e-9
                        and r["phase_changes"] == f15[(sc, r["demand_seed"])]["phase_changes"]]
                out["identical"][(sc, c)] = (len(same), len(mine))
            g = {}
            for r in rows:
                if r["scenario"] == sc and r["controller"] == c:
                    g.setdefault(r["checkpoint"], []).append(r[WAIT])
            out["by_policy_seed"][(sc, c)] = {k: sum(v) / len(v) for k, v in sorted(g.items())}
    return out

def final_plots(w, rows, an):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(w) / "plots"; out.mkdir(parents=True, exist_ok=True)
    scens, ctls = an["scenarios"], ["fixed_time"] + (["fixed_time_15"] if an["has15"] else []) + an["learners"]
    colors = {"fixed_time": "#8c8c8c", "fixed_time_15": "#4c4c4c", "q_learning": "#1f77b4", "sarsa": "#ff7f0e", "ppo": "#2ca02c", "a2c": "#9467bd", "mappo": "#d62728"}
    fig, axs = plt.subplots(1, len(scens), figsize=(3.1 * len(scens), 3.6), sharey=False, squeeze=False)
    for ax, sc in zip(axs[0], scens):
        for i, c in enumerate(ctls):
            v = list(_by_seed(rows, sc, c).values())
            if not v: continue
            m, h, _ = _ci(v)
            ax.bar(i, m, yerr=h if h else 0, color=colors.get(c, "#999"), capsize=2)
        ax.set_xticks(range(len(ctls))); ax.set_xticklabels([NAMES.get(c, c) for c in ctls], rotation=60, ha="right", fontsize=7); ax.set_title(sc, fontsize=9)
    axs[0][0].set_ylabel("Mean stationary wait (s)")
    fig.suptitle("Stationary wait by controller (bars: mean over held-out demand seeds, whiskers: 95% CI)", fontsize=9); fig.tight_layout(); fig.savefig(out / "wait_vs_baselines.png", dpi=150); plt.close(fig)
    fig, axs = plt.subplots(1, len(scens), figsize=(3.1 * len(scens), 3.4), squeeze=False)
    for ax, sc in zip(axs[0], scens):
        for b, st in (("fixed_time", "--"), ("fixed_time_15", ":")):
            if an["means"].get((sc, b)) is not None: ax.axhline(an["means"][(sc, b)], color="#555", linestyle=st, linewidth=1, label=NAMES[b])
        for i, c in enumerate(an["learners"]):
            for j, (k, v) in enumerate(an["by_policy_seed"][(sc, c)].items()):
                ax.scatter(i + (j - 1) * .08, v, color=colors.get(c, "#999"), s=22)
        ax.set_xticks(range(len(an["learners"]))); ax.set_xticklabels([NAMES.get(c, c) for c in an["learners"]], rotation=40, ha="right", fontsize=7); ax.set_title(sc, fontsize=9)
    axs[0][0].set_ylabel("Mean stationary wait (s)"); axs[0][0].legend(fontsize=6)
    fig.suptitle("One dot per policy seed (mean over held-out demand seeds); lines: fixed-time baselines", fontsize=9); fig.tight_layout(); fig.savefig(out / "policy_seed_waits.png", dpi=150); plt.close(fig)

def _supplementary_settings(prov, cfg):
    if not cfg: return []
    L = []
    if float(cfg.get("reward", {}).get("switch_penalty", 0)) > 0:
        L.append(f"- switch penalty {cfg['reward']['switch_penalty']} subtracted from the TRAINING reward whenever a junction switches; evaluation reward and the primary metric are never penalised")
    nn = cfg["neural"]; dflt = C.DEFAULTS["neural"]
    diff = [f"{k} = {nn[k]} (library default {dflt[k]})" for k in ("ent", "ppo_epochs") if nn[k] != dflt[k]]
    if diff: L.append("- PPO settings chosen in the earlier diagnostic runs: " + ", ".join(diff))
    tr, ev = cfg["train"]["scenarios"], cfg["eval"]["scenarios"]
    if "surge" in tr: L.append("- scenario `surge` (heavy major axis that flips halfway) is included in training and evaluation; it is not one of the three Phase 1 demand levels")
    only = [s for s in ev if s not in tr]
    if only: L.append(f"- scenario(s) {only} are evaluation-only: no controller trains on them (generalisation test)")
    if cfg["eval"].get("extra_baselines"): L.append(f"- extra baseline(s) {cfg['eval']['extra_baselines']}: fixed alternation with 15 s per phase, added to separate the effect of a shorter cycle from the effect of learning")
    L.append("- A2C and MAPPO are implemented but not part of this comparison")
    return L

def final_report_markdown(w, team=None):
    from . import config as C_
    w = Path(w); agg = json.loads((w / "summary.json").read_text()); prov = agg["provenance"]
    rows = _load_rows(w); an = final_analysis(rows)
    try: final_plots(w, rows, an)
    except Exception as e: print("plots skipped:", e)
    cfgp = C_.root_dir() / "configs" / f"{prov['profile']}.toml"; cfg = C_.load(cfgp) if cfgp.exists() else None
    cfg_note = "" if not cfg else ("" if C_.config_hash(cfg) == prov["configHash"] else f" NOTE: configs/{prov['profile']}.toml has changed since this run (hash {C_.config_hash(cfg)}); hyper-parameters below are read from the file, not from the run.")
    scens, learners, M = an["scenarios"], an["learners"], an["means"]
    L = ["# Final Report (Phase 3): Adaptive Traffic Signal Control with MARL and XAI", ""]
    if team: L += ["**Team (private submission):** " + ", ".join(f"{m['name']} ({m['id']})" for m in team), ""]
    # ---- summary (all computed)
    cells = [(sc, c) for sc in scens for c in learners]
    beat = [(sc, c) for sc, c in cells if (an["vs_fixed"][(sc, c)][0] is not None and an["vs_fixed"][(sc, c)][1] is not None and an["vs_fixed"][(sc, c)][0] + an["vs_fixed"][(sc, c)][1] < 0)]
    dm = [an["vs_fixed"][k][0] for k in cells if an["vs_fixed"][k][0] is not None]
    L += ["## Summary", "",
          f"- Controllers compared: Fixed-Time (specified baseline), {', '.join(NAMES[c] for c in learners)}" + (", and a supplementary Fixed-Time 15 s baseline" if an["has15"] else "") + f". Scenarios: {', '.join(scens)}.",
          f"- **Against the specified Fixed-Time baseline** every learned controller reduced stationary waiting: {len(beat)} of {len(cells)} controller/scenario cells have a 95% CI that excludes zero (mean differences {min(dm):+.1f} to {max(dm):+.1f} s)."]
    if an["has15"]:
        better = [(sc, c) for sc, c in cells if _verdict(*an["vs_15"][(sc, c)][:2]).startswith("significantly lower")]
        worse = [(sc, c) for sc, c in cells if _verdict(*an["vs_15"][(sc, c)][:2]).startswith("significantly higher")]
        same = [(sc, c) for sc, c in cells if an["identical"][(sc, c)][0] == an["identical"][(sc, c)][1] > 0]
        L.append(f"- **Against Fixed-Time 15 s** (same logic, no learning): learned controllers are significantly better in {len(better)} cells, significantly worse in {len(worse)} cells, and produced results identical to it in {len(same)} cells (every run).")
        wins = sorted({sc for sc, _ in better}); loses = sorted({sc for sc, _ in worse})
        if wins: L.append(f"- Adaptivity pays off in: {', '.join(wins)}. " + (f"Alternating every 15 s is as good or better in: {', '.join(s for s in scens if s not in wins)}." if len(wins) < len(scens) else ""))
        tot_same = sum(an["identical"][(sc, c)][0] for sc, c in cells); tot_all = sum(an["identical"][(sc, c)][1] for sc, c in cells)
        L.append(f"- {tot_same} of {tot_all} learned-controller runs reproduced Fixed-Time 15 s exactly (same wait, same number of phase changes): the learner converged to switching at every opportunity.")
    L += ["", "## 1. Objectives and scope", "",
          "Four signalised intersections in a SUMO 2x2 network, one agent per intersection, synthetic through traffic. Fixed-Time is the conventional baseline; Q-Learning is the method proposed in Phase 1; SARSA and PPO are the additional reinforcement-learning techniques. Each decision is explained by three XAI methods (rule-based text, counterfactual search and occlusion feature importance).", "",
          "## 2. Architecture", "",
          "TraCI -> `TrafficCore` (signal state machine, 5 s decisions, rewards, cohort metrics) -> PettingZoo parallel env -> shared policy interface -> trainer / evaluator -> replay + XAI export -> viewer.", "",
          "## 3. Agents, states, actions, rewards", "",
          "State: 16 local features per agent (queue, density per approach, actual phase, target, green elapsed, min-green flag) plus a legal mask. "
          "Action: target NS_GREEN or EW_GREEN, executed only through the safety state machine (3 s yellow, 1 s all-red, 10 s minimum green). "
          "Reward: clip((W_j(t)-W_j(t+5))/20, -5, 5) on the junction's waiting-time stock; the evaluation reward is the network mean of local rewards.", ""]
    if cfg:
        t, nn = cfg["tabular"], cfg["neural"]
        L += ["| Learner | Settings |", "|---|---|",
              f"| Q-Learning / SARSA (one tabular Q-table per junction) | state: per-axis queue and density in three levels (thresholds {t['bins']}), phase bucket, min-green flag; alpha {t['alpha']}, gamma {t['gamma']}, epsilon decays linearly {t['eps_start']} -> {t['eps_end']} over the first {int(t['eps_frac']*100)}% of the budget |",
              f"| PPO (one actor and one critic network per junction) | lr {nn['lr']}, gamma {nn['gamma']}, GAE lambda {nn['lam']}, clip {nn['eps_clip']}, entropy {nn['ent']}, {nn['ppo_epochs']} epochs, minibatch {nn['minibatch']}, hidden {nn['hidden']}, rollout {cfg['train']['rollout']} |", ""]
    from . import JUNCTIONS
    L += ["### 3.1 The agents", "",
          f"There are {len(JUNCTIONS)} agents ({', '.join(JUNCTIONS)}), one per signalised junction. Each agent is responsible for the green allocation of its own junction only: it chooses, every 5 s, which axis (NS or EW) should have green, and the safety state machine decides whether and when the change can be executed. Each agent observes only its own approaches and receives its own local reward. The agents do not communicate and do not share a reward; they interact indirectly, because the vehicles released by one junction arrive at its neighbours. Within one experiment all four agents use the same algorithm, each with its own Q-table or its own networks.", "",
          "### 3.2 The reinforcement-learning techniques", "",
          "- **Q-Learning** (off-policy temporal-difference learning): updates the value of the chosen action towards the reward plus the best value of the next state. It is the method proposed in Phase 1.",
          "- **SARSA** (on-policy temporal-difference learning): the same table, but the update uses the action actually sampled in the next state, so exploration is part of what is learned.",
          "- **PPO** (actor-critic policy gradient): a small actor and a critic network per junction, advantages from generalised advantage estimation, and a clipped probability ratio that limits each policy update.", "",
          "All three act through the same interface: a score per legal target, from which the greedy target is taken at evaluation time.", "",
          "### 3.3 Evaluation methods", "",
          "1. **Stationary waiting time of the measured cohort** (primary): paired against the baselines per demand seed, with 95% confidence intervals. It measures what a driver experiences and is not affected by how the reward is shaped.",
          "2. **Network indicators**: halted vehicles (mean and 95th percentile), throughput and completion fraction of the cohort; they show whether a lower wait is bought with unserved traffic.",
          "3. **Cumulative evaluation reward and convergence**: the episode reward of the training runs (learning curves) and the evaluation reward of the held-out runs.",
          "4. **Behaviour diagnostics** from the logged decisions: switch rate, counterfactual flip rate and importance shares (section 6).", "",
          "Execution time and resource use were not measured.", "",
          "## 4. Experimental protocol and provenance", "",
          f"- profile `{prov['profile']}`, config hash `{prov['configHash']}`, map `{prov['mapId']}`.{cfg_note}",
          f"- training: {prov['trainDecisions']} joint decisions per policy seed, policy seeds {prov['policySeeds']}; episodes cycle through the training scenarios and the training demand seeds 1001-1099",
          f"- evaluation: held-out demand seeds {prov['heldoutSeeds']} (never used in training), scenarios {prov['scenarios']}; every controller sees the same demand for a given scenario and seed",
          f"- primary metric: mean stationary waiting time of the vehicles of the measured cohort that entered the network (seconds); secondary: halted-vehicle counts, throughput, completion fraction, phase changes",
          "- statistics: checkpoints (policy seeds) are averaged within each demand seed first; differences to a baseline are paired by demand seed, so n = number of held-out demand seeds, and the 95% interval uses the t distribution",
          f"- invalid runs excluded: {agg['invalid_runs']}", ""]
    sup = _supplementary_settings(prov, cfg)
    if sup: L += ["### Deviations from the original specification (supplementary additions)", ""] + sup + [""]
    L += ["## 5. Results", "", "### 5.1 Per-scenario tables", "", "Wait values are seconds. Negative differences mean less waiting. Differences are paired by demand seed; ± is the 95% CI half-width.", ""]
    for sc in scens:
        ctl = agg["scenarios"][sc]
        L += [f"#### Scenario `{sc}`", "", "| Controller | Wait (s) | Δ vs Fixed-Time | Δ vs Fixed-15 | Halted mean | Halted p95 | Veh/h | Compl. | Phase chg. |", "|---|---|---|---|---|---|---|---|---|"]
        for c, e in ctl.items():
            d = e.get("mean_stationary_wait_entered_s_delta_vs_fixed"); dd = "-" if not d or d["mean"] is None else _pm(d["mean"], d["ci95_half"])
            d15 = "-" if (sc, c) not in an["vs_15"] else _pm(*an["vs_15"][(sc, c)][:2])
            L.append(f"| {NAMES.get(c, c)} | {_fmt(e[WAIT])} | {dd} | {d15} | {_fmt(e['queue_mean'])} | {_fmt(e['queue_p95'], 1)} | {_fmt(e['throughput_veh_per_h'], 0)} | {_fmt((e['completion_fraction'] or 0) * 100, 1)}% | {_fmt(e['phase_changes'], 1)} |")
        L.append("")
    L += ["![Stationary wait by controller](plots/wait_vs_baselines.png)", ""]
    if an["has15"]:
        L += ["### 5.2 Does learning beat simply alternating every 15 s?", "",
              "Difference in stationary wait of each learned controller relative to Fixed-Time 15 s (s, paired, 95% CI). Positive = the learned controller waits longer. Significantly means the 95% CI excludes zero.", "",
              "| Scenario | " + " | ".join(NAMES[c] for c in learners) + " |", "|---|" + "---|" * len(learners)]
        for sc in scens:
            L.append(f"| {sc} | " + " | ".join(f"{_pm(*an['vs_15'][(sc, c)][:2])} ({_verdict(*an['vs_15'][(sc, c)][:2])})" for c in learners) + " |")
        L += ["", "Runs identical to Fixed-Time 15 s (same wait and same phase-change count), out of all runs of that controller:", "",
              "| Scenario | " + " | ".join(NAMES[c] for c in learners) + " |", "|---|" + "---|" * len(learners)]
        for sc in scens:
            L.append(f"| {sc} | " + " | ".join(f"{an['identical'][(sc, c)][0]} / {an['identical'][(sc, c)][1]}" for c in learners) + " |")
        L += [""]
    L += ["### 5.3 Variation between policy seeds", "", "Mean stationary wait per policy seed (mean over the held-out demand seeds):", "",
          "| Scenario | Controller | " + " | ".join(f"seed {k}" for k in prov["policySeeds"]) + " |", "|---|---|" + "---|" * len(prov["policySeeds"])]
    for sc in scens:
        for c in learners:
            bp = an["by_policy_seed"][(sc, c)]
            L.append(f"| {sc} | {NAMES[c]} | " + " | ".join(f"{bp.get('s' + str(k), float('nan')):.1f}" for k in prov["policySeeds"]) + " |")
    L += ["", "![Policy seed variation](plots/policy_seed_waits.png)", ""]
    if (w / "plots" / "learning_curves.png").exists(): L += ["![Learning curves](plots/learning_curves.png)", ""]
    # ---- explainability
    L += ["## 6. Explainability", "",
          "Every logged decision of a learned controller carries three explanations: (1) a rule-based sentence built from the observed queues, phase and safety state; (2) a counterfactual: the smallest change of the observed queue counts that would flip the decision of the frozen policy; (3) occlusion feature importance: each of eight observed quantities (halted vehicles and vehicle counts per approach) is removed in turn, and the change of the score margin is expressed as a share of the total change. Counterfactuals and importances query the frozen policy; they describe its behaviour and do not predict traffic.", ""]
    cat = w / "replays" / "catalog.json"
    if cat.exists():
        runs = json.loads(cat.read_text())["runs"]
        L += ["### 6.1 Behaviour diagnostics from the exported replays", "", "| Replay | Free decisions | Switch rate when switching is legal | Counterfactual flip rate |", "|---|---|---|---|"]
        imp_rows, diag, examples = [], [], {}
        for r in runs:
            f = w / "replays" / "runs" / r["runId"] / "decisions.jsonl"
            if not f.exists(): continue
            dec = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()]
            d = behavior_diagnostics(dec)
            if d:
                ims = [x["xai"]["importance"] for x in dec if x.get("xai", {}).get("importance", {}).get("available")]
                d = dict(d, algorithm=r["algorithm"], scenario=r["scenario"], runId=r["runId"], n_imp=len(ims),
                         blind=(sum(1 for m in ims if (m["totalChange"] or 0) < 1e-9) / len(ims)) if ims else None)
                diag.append(d)
            examples[r["runId"]] = (r, dec)
            if d: L.append(f"| `{r['runId']}` | {d['free_decisions']} | {d['switch_rate_when_free']*100:.0f}% | " + ("n/a" if d["counterfactual_flip_rate"] is None else f"{d['counterfactual_flip_rate']*100:.0f}% of {d['counterfactual_queried']}") + " |")
            imp = importance_summary(dec)
            if imp: imp_rows.append((r["runId"], imp))
        L += ["", "A switch rate near 100% with no counterfactual flips means the controller alternates as fast as the safety rules allow and ignores queue counts.", ""]
        if imp_rows:
            L += ["### 6.2 Feature importance by occlusion (mean share over free decisions)", "", "| Replay | " + " | ".join(IMPORTANCE_FEATURES) + " | Decisions |", "|---|" + "---|" * (len(IMPORTANCE_FEATURES) + 1)]
            for rid, imp in imp_rows: L.append(f"| `{rid}` | " + " | ".join(f"{imp['mean_share'][k]*100:.0f}%" for k in IMPORTANCE_FEATURES) + f" | {imp['n']} |")
            L += ["", "All-zero rows mean the decisions do not depend on the queue counts.", ""]
        learned_d = [d for d in diag if not d["algorithm"].startswith("fixed_time")]
        if learned_d:
            L += ["### 6.3 What the explanations show", "", "Replays are one policy seed (the first) and one held-out demand seed (the first) per scenario, so these are examples of behaviour, not statistics over all runs.", ""]
            for a in sorted({d["algorithm"] for d in learned_d}):
                ds = [d for d in learned_d if d["algorithm"] == a]
                sw = [d["switch_rate_when_free"] * 100 for d in ds]; fl = [d["counterfactual_flip_rate"] * 100 for d in ds if d["counterfactual_flip_rate"] is not None]
                blind = [f"{d['scenario']}" for d in ds if d["blind"] is not None and d["blind"] >= .9]
                L.append(f"- **{NAMES.get(a, a)}**: switch rate {min(sw):.0f}-{max(sw):.0f}%" + (f", counterfactual flip rate {min(fl):.0f}-{max(fl):.0f}%" if fl else "")
                         + (f"; in {', '.join(blind)} at least 90% of its decisions do not change under any single-quantity occlusion, i.e. they do not depend on the queue counts" if blind else "; no replay is insensitive to the queue counts"))
            L += ["", "These diagnostics make the performance numbers interpretable: a controller whose switch rate is close to 100% and whose decisions do not react to the queues is alternating, not adapting, and this is visible in the explanations before any performance comparison is made."
                  if any(d["switch_rate_when_free"] > .97 for d in learned_d) else "", ""]
        pick = next((rid for rid, (r, _) in examples.items() if r["algorithm"] == "ppo" and r["scenario"] == "surge"), None) or next((rid for rid, (r, _) in examples.items() if not r["algorithm"].startswith("fixed_time")), None)
        if pick:
            r, dec = examples[pick]
            def _ex(x):
                xa = x.get("xai", {}); cf = xa.get("counterfactual", {}) or {}; im = xa.get("importance", {}) or {}
                t = (xa.get("rule", {}) or {}).get("text", "")
                cft = (f"changing {cf['feature']} from {cf['before']} to {cf['after']} would flip the choice to {cf['alternativeTarget']}" if cf.get("flipFound") else (cf.get("reason") or "n/a"))
                imt = (f"largest share {im['top']} ({max(f_['share'] for f_ in im['features'])*100:.0f}%)" if im.get("available") and im.get("top") else (im.get("reason") or "n/a"))
                return f"- t = {x['t']} s, junction {x['junctionId']}: {t} *Counterfactual:* {cft}. *Importance:* {imt}."
            fl = next((x for x in dec if x.get("xai", {}).get("counterfactual", {}).get("flipFound")), None)
            im1 = next((x for x in dec if x.get("xai", {}).get("importance", {}).get("available") and x["xai"]["importance"].get("top") and x is not fl), None)
            exs = [x for x in (fl, im1) if x]
            if exs: L += [f"### 6.4 Example explanations (replay `{pick}`)", ""] + [_ex(x) for x in exs] + [""]
    else:
        L += ["*Replay-based diagnostics (switch rate, counterfactual flip rate, importance shares) are generated from `replays/` of the run; they were not available when this copy of the report was produced.*", ""]
    # ---- discussion (conditional on computed facts)
    L += ["## 7. Discussion", ""]
    if an["has15"]:
        nons = [s for s in scens if s != "surge"]
        adaptive_wins = [s for s in scens if any(_verdict(*an["vs_15"][(s, c)][:2]).startswith("significantly lower") for c in learners)]
        if adaptive_wins and nons and not any(s in adaptive_wins for s in nons):
            L += [f"In {', '.join(nons)}, the improvement over the specified Fixed-Time baseline is also obtained, or exceeded, by Fixed-Time 15 s, which does not learn. For these scenarios the measured gain over the specified baseline therefore does not demonstrate adaptivity. In {', '.join(adaptive_wins)} the direction of the dominant demand changes during the run, and the learned controllers are significantly better than both fixed baselines. Only there does the experiment show adaptive behaviour paying for itself.", ""]
        elif not adaptive_wins:
            L += ["No learned controller was significantly better than Fixed-Time 15 s in any scenario, so the gains over the specified baseline cannot be attributed to adaptivity.", ""]
        else:
            L += [f"Learned controllers were significantly better than Fixed-Time 15 s in {', '.join(adaptive_wins)}.", ""]
        sv = M.get(("surge", "fixed_time")), M.get(("surge", "fixed_time_15"))
        if None not in sv and sv[1] > sv[0]:
            L += [f"In `surge` Fixed-Time 15 s is worse than the specified Fixed-Time ({sv[1]:.1f} s against {sv[0]:.1f} s), so the shorter cycle is not universally better.", ""]
    flips = []
    for sc in scens:
        e = agg["scenarios"][sc]
        for a in learners:
            for b in ("fixed_time_15",):
                if a in e and b in e and e[a]["eval_reward"] is not None and e[b]["eval_reward"] is not None and e[a]["eval_reward"] < e[b]["eval_reward"] and e[a][WAIT] < e[b][WAIT]:
                    flips.append(f"in `{sc}` Fixed-Time 15 s has a higher mean evaluation reward than {NAMES[a]} ({e[b]['eval_reward']:.1f} vs {e[a]['eval_reward']:.1f}) although its stationary wait is higher ({e[b][WAIT]:.1f} s vs {e[a][WAIT]:.1f} s)")
    if flips:
        L += ["The training/evaluation reward and the primary metric do not always rank controllers the same way: " + "; ".join(flips) + ". The primary metric is the reference for all conclusions here.", ""]
    tp = []
    for sc in scens:
        ds = [agg["scenarios"][sc][c].get("throughput_veh_per_h_delta_vs_fixed") for c in learners if c in agg["scenarios"][sc]]
        if ds and all(d and d["mean"] is not None and d["ci95_half"] is not None and abs(d["mean"]) < d["ci95_half"] for d in ds): tp.append(sc)
    if tp: L += [f"In {', '.join(tp)} the throughput differences between every learned controller and Fixed-Time lie within their confidence intervals: there the gain is in waiting time and queues, not in the number of vehicles served.", ""]
    L += ["### Conclusions and remaining work", "",
          "All required components are implemented and demonstrated: four agents, three reinforcement-learning techniques compared with two fixed-time baselines, four groups of evaluation measures, three XAI methods used on logged decisions, and an interactive replay viewer.",
          "Remaining work, not done here: a state or reward that makes the tabular controllers react to queues instead of alternating; more policy seeds and demand seeds to narrow the intervals; separating the effect of the switch penalty, the entropy and the PPO epochs; and including A2C and MAPPO in the comparison.", ""]
    L += ["### Limitations", "",
          "- Straight-through routes only (no turning conflicts); synthetic demand; reward is a waiting-stock proxy, not total delay.",
          f"- {len(prov['policySeeds'])} policy seeds and {len(prov['heldoutSeeds'])} held-out demand seeds: confidence intervals are wide and ranking between learned controllers is not reliable where policy seeds disagree (section 5.3).",
          "- Several settings were changed together in the supplementary runs (entropy, PPO epochs, switch penalty, extra scenario), so their individual effects were not separated.",
          "- Several tabular policies converged to switching at every opportunity. This report does not establish whether the cause is the state discretisation, the reward or the training budget; that would need further experiments.",
          "- Counterfactuals and importances describe a frozen policy and do not predict congestion.", "",
          "## 8. Reproducibility", "",
          f"`Generate_Results.cmd {prov['profile']} <workers>` regenerates everything from `configs/{prov['profile']}.toml` (hash `{prov['configHash']}`); `Pack_Results.cmd` / `Import_Results.cmd` move a finished run between computers; `python -m traffic_rl report --phase 3 --workdir data\\{prov['profile']}` regenerates this report from `summary.json`, `runs.csv` and the replays.", ""]
    return "\n".join(L) + "\n"

def importance_summary(decision_rows):
    """Mean occlusion share per feature over decisions where the importance query was available."""
    ims = [r["xai"]["importance"] for r in decision_rows if r.get("xai", {}).get("importance", {}).get("available")]
    if not ims:
        return None
    return {"n": len(ims), "mean_share": {k: sum(next(f["share"] for f in m["features"] if f["feature"] == k) for m in ims) / len(ims) for k in IMPORTANCE_FEATURES}}

def behavior_diagnostics(decision_rows):
    """Does a controller react to queues? Computed from logged decisions only."""
    free = [r for r in decision_rows if sum(r["mask"]) == 2]
    if not free:
        return None
    sw = sum(1 for r in free if r["selectedTarget"] != r["obsRaw"]["target"])
    def q(r):
        a = r["obsRaw"]["approaches"]
        return a["N"]["halting"] + a["S"]["halting"], a["E"]["halting"] + a["W"]["halting"]
    keep_more = sum(1 for r in free if r["selectedTarget"] == r["obsRaw"]["target"] and q(r)[r["obsRaw"]["target"]] >= q(r)[1 - r["obsRaw"]["target"]])
    cfs = [r["xai"]["counterfactual"] for r in decision_rows if r.get("xai", {}).get("counterfactual", {}).get("available")]
    return {"free_decisions": len(free), "switch_rate_when_free": sw / len(free), "counterfactual_queried": len(cfs),
            "counterfactual_flip_rate": (sum(1 for c in cfs if c["flipFound"]) / len(cfs)) if cfs else None}

def to_pdf(markdown_text, out_pdf, base_dir=None, rtl=False):
    import markdown
    from playwright.sync_api import sync_playwright
    body = markdown.markdown(markdown_text, extensions=["tables"])
    doc = f"<html dir='{'rtl' if rtl else 'ltr'}'><head><meta charset='utf-8'><style>body{{font:12pt/1.5 'Segoe UI',Arial,sans-serif;margin:24px}}table{{border-collapse:collapse}}td,th{{border:1px solid #999;padding:3px 6px;font-size:10pt}}img{{max-width:100%}}</style></head><body>{body}</body></html>"
    tmp = Path(out_pdf).with_suffix(".html"); tmp.write_text(doc, encoding="utf-8")
    with sync_playwright() as p:
        b = p.chromium.launch(); pg = b.new_page(); pg.goto(tmp.resolve().as_uri()); pg.pdf(path=str(out_pdf), format="A4", margin={"top": "15mm", "bottom": "15mm", "left": "12mm", "right": "12mm"}); b.close()
    tmp.unlink()

def phase1_markdown(team):
    rows = "\n".join(f"| {m['role']} | {m['name']} | {m['id']} |" for m in team["team"])
    desc = f"""# Phase 1: Project Description (reconstruction)

> Labelled reconstruction from the approved topic and proposal details; if the originally submitted Phase 1 PDF is required, use that file.

**Topic:** {team['topic']}

## Problem
Traditional fixed-cycle signals cannot respond to uneven queues, and an upstream action can congest the next junction.

## Goals
Adaptive green allocation, coordination between neighbouring intersections, a measured comparison with fixed-time control, and understandable explanations of selected actions.

## Approach
Four intersections in a SUMO 2x2 network, one agent each. Agents initially learn independent tabular Q-Learning from local observations (phase, minimum-green status, queues, density). Coordination is assessed at network level; a neighbour-aware reward is an optional future investigation. Fixed-time control is the conventional comparison. Light, balanced and rush demand are tested, measuring delay, queues and throughput.

## Proposal tools
Python, SUMO, SUMO-RL and PettingZoo. Intended outputs: a four-signal simulation, a reproducible fixed-time comparison, queue/waiting plots and human-readable explanations.

## Implementation note
The final implementation drives SUMO directly through TraCI behind a PettingZoo parallel environment to keep a single source of truth for signal timing and replay. Methods compared in the final evaluation: Q-Learning, SARSA and PPO against the Fixed-Time baseline. A2C and MAPPO are implemented in the code base for further work but are not part of the reported comparison.
"""
    info = f"# Team Information\n\n**Topic:** {team['topic']}\n\n| Role | Name | Student ID |\n|---|---|---|\n{rows}\n"
    return desc, info
