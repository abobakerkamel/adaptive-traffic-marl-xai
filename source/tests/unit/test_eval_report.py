import json
from traffic_rl import evaluate as ev, report
from traffic_rl.metrics import CohortTracker

def row(ctl, ck, scen, seed, wait, valid=True):
    return {"controller": ctl, "checkpoint": ck, "scenario": scen, "demand_seed": seed, "valid": valid, "mean_stationary_wait_entered_s": wait,
            "queue_mean": wait / 2, "throughput_veh_per_h": 1000.0, "completion_fraction": .9, "phase_changes": 10, "eval_reward": 0.0,
            "mean_stationary_wait_arrived_s": wait, "queue_p95": 1.0, "running_at_horizon": 1, "never_inserted": 0}

def test_pairing_averages_checkpoints_before_diff_and_excludes_invalid():
    rows = []
    for s, f in ((2001, 20.0), (2002, 30.0)):
        rows.append(row("fixed_time", "none", "rush", s, f))
        rows += [row("ppo", "s101", "rush", s, f - 4), row("ppo", "s102", "rush", s, f - 8)]
    rows.append(row("ppo", "s103", "rush", 2001, 1.0, valid=False))
    agg = ev.aggregate(rows); e = agg["scenarios"]["rush"]["ppo"]
    d = e["mean_stationary_wait_entered_s_delta_vs_fixed"]
    assert agg["invalid_runs"] == 1 and e["n_demand_seeds"] == 2 and e["n_checkpoints"] == 2
    assert d["mean"] == -6.0 and d["n_pairs"] == 2 and d["ci95_half"] is not None
    assert "mean_stationary_wait_entered_s_delta_vs_fixed" not in agg["scenarios"]["rush"]["fixed_time"]

def test_cohort_reconciliation_and_zero_denominator():
    veh = [{"id": f"v{i}", "depart": d} for i, d in enumerate([10, 40, 70, 80, 100])]    # warmup 60, depart_end 120 -> cohort v2..v4
    tr = CohortTracker(veh, 60, 120, 200)
    tr.tick(70, ["v2"], [], {"v2": 0.0}); tr.tick(71, [], [], {"v2": 0.0}); tr.tick(72, ["v3"], ["v2"], {"v3": 5.0})
    s = tr.summary()
    assert s["scheduled"] == 3 and s["arrived"] == 1 and s["running_at_horizon"] == 1 and s["never_inserted"] == 1
    assert s["mean_stationary_wait_arrived_s"] == 2 and s["pending_insertion_count"] == 1 and s["pending_insertion_time_s"] == 100
    empty = CohortTracker([], 60, 120, 200).summary()
    assert empty["scheduled"] == 0 and empty["completion_fraction"] is None and empty["mean_stationary_wait_entered_s"] is None

def test_report_numbers_come_from_summary(tmp_path):
    rows = [row("fixed_time", "none", "rush", 2001, 20.0), row("ppo", "s101", "rush", 2001, 12.5)]
    agg = ev.aggregate(rows); agg["provenance"] = {"profile": "t", "configHash": "abc", "mapId": "m", "trainDecisions": 10, "policySeeds": [101], "heldoutSeeds": [2001], "scenarios": ["rush"]}
    (tmp_path / "summary.json").write_text(json.dumps(agg))
    md = report.results_markdown(tmp_path, 3)
    assert "12.50" in md and "20.00" in md and "-7.50" in md and "Final Report" in md

def test_fixed_only_benchmark_outputs_aggregate_and_plot(tmp_path):
    rows = [row(c, "none", sc, s, w) for sc in ("balanced", "mixed") for s in (2001, 2002) for c, w in (("fixed_time", 20.0), ("fixed_time_15", 6.0))]
    agg = ev.aggregate(rows)
    assert set(agg["scenarios"]["mixed"]) == {"fixed_time", "fixed_time_15"} and agg["invalid_runs"] == 0
    ev.plots(agg, tmp_path, tmp_path / "plots")
    assert (tmp_path / "plots" / "wait_by_controller.png").exists()


def test_final_report_detects_alternation_collapse_and_adaptivity_win(tmp_path):
    import csv
    rows = []
    def add(ctl, ck, scen, seed, wait, pc):
        r = row(ctl, ck, scen, seed, wait); r["phase_changes"] = pc; rows.append(r)
    for scen, f30, f15, learned in (("balanced", 20.0, 6.0, 9.0), ("surge", 30.0, 36.0, 20.0)):
        for s in (2001, 2002, 2003):
            add("fixed_time", "none", scen, s, f30 + s % 3, 112); add("fixed_time_15", "none", scen, s, f15 + s % 3, 224)
            for ck in ("s101", "s102"):
                add("sarsa", ck, scen, s, (f15 + s % 3) if scen == "balanced" else learned - 5 + s % 3, 224 if scen == "balanced" else 190)   # collapses in balanced only
                add("ppo", ck, scen, s, learned + s % 3, 200)
    agg = ev.aggregate(rows)
    agg["provenance"] = {"profile": "t", "configHash": "abc", "mapId": "m", "trainDecisions": 10, "policySeeds": [101, 102], "heldoutSeeds": [2001, 2002, 2003], "scenarios": ["balanced", "surge"]}
    (tmp_path / "summary.json").write_text(json.dumps(agg))
    with open(tmp_path / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    md = report.results_markdown(tmp_path, 3)
    assert "6 / 6" in md                                    # SARSA reproduces Fixed-Time 15 s in every balanced run
    assert "0 / 6" in md                                    # but not in surge
    assert "Adaptivity pays off in: surge" in md
    assert "significantly lower" in md and "significantly higher" in md
    assert (tmp_path / "plots" / "wait_vs_baselines.png").exists()


def test_final_report_reads_replays_for_diagnostics_examples_and_conclusions(tmp_path):
    import copy, csv, importlib.util
    from pathlib import Path
    from traffic_rl import config, network, demand, replay as rp
    spec = importlib.util.spec_from_file_location("make_fixture", Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "make_fixture.py") if False else \
        importlib.util.spec_from_file_location("make_fixture", Path(__file__).resolve().parent.parent / "fixtures" / "make_fixture.py")
    mf = importlib.util.module_from_spec(spec); spec.loader.exec_module(mf)
    cfg = config.load(mf.ROOT / "configs" / "smoke.toml"); cfg["sim"].update(horizon=120, warmup=30, depart_end=100)
    meta = network.build_meta(cfg); veh = demand.generate(cfg, "balanced", 2001, meta); mp = network.export_map(meta, "FIXTURE")
    entries = []
    for ctl in ("fixed_time", "fixture_greedy"):
        fr, dec, met = mf.run_toy(cfg, meta, copy.deepcopy(veh), "fixed_time" if ctl == "fixed_time" else "fixture_greedy", 120, 30)
        info = {"runId": f"R_{ctl}", "algorithm": ctl, "scenario": "balanced", "seed": 2001, "demandHash": "h", "checkpoint": "none", "mapId": "FIXTURE", "warmup": 30, "horizon": 120, "source": "test"}
        entries.append(rp.write_run(tmp_path / "replays", info["runId"], info, fr, dec, met))
    rp.write_catalog(tmp_path / "replays", entries, mp)
    rows = []
    for s in (2001, 2002):
        for ctl, ck in (("fixed_time", "none"), ("fixed_time_15", "none"), ("ppo", "s101")):
            r = row(ctl, ck, "balanced", s, 20.0 if ctl == "fixed_time" else 6.0 + (3 if ctl == "ppo" else 0)); rows.append(r)
    agg = ev.aggregate(rows)
    agg["provenance"] = {"profile": "t", "configHash": "abc", "mapId": "m", "trainDecisions": 10, "policySeeds": [101], "heldoutSeeds": [2001, 2002], "scenarios": ["balanced"]}
    (tmp_path / "summary.json").write_text(json.dumps(agg))
    with open(tmp_path / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    md = report.results_markdown(tmp_path, 3)
    for h in ("### 3.1 The agents", "### 3.2 The reinforcement-learning techniques", "### 3.3 Evaluation methods", "### 6.1", "### 6.3 What the explanations show", "### 6.4 Example explanations", "### Conclusions and remaining work"):
        assert h in md, h
