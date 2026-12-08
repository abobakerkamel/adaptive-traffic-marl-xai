import pytest
from traffic_rl import config, xai, observation as ob
from traffic_rl.policies import make_policy
from traffic_rl.policies.base import choose_greedy
from traffic_rl.signals import fixed_target

CFG = config.load("configs/smoke.toml")

def raw(qn=0, qe=0, cap=10, phase="NS", target=0, served=True):
    ap = {s: {"count": 0, "halting": 0, "meanSpeed": 0.0, "capacity": cap, "laneIds": []} for s in ob.SIDES}
    ap["N"].update(halting=qn, count=qn); ap["E"].update(halting=qe, count=qe)
    return {"approaches": ap, "phase": phase, "target": target, "greenElapsed": 15.0 if served else 3.0, "minGreenServed": served}

def test_tie_break_prefers_current_then_lower():
    assert choose_greedy([1.0, 1.0], [True, True], 1) == (1, "greedy")
    assert choose_greedy([1.0, 1.0], [True, True], 0) == (0, "greedy")
    assert choose_greedy([0.0, 0.0], [False, True], 0) == (1, "safety_mask")

def test_q_learning_uses_legal_max_sarsa_uses_sampled():
    r0, r1 = raw(qn=3), raw(qn=3, qe=8)
    ql, sa = make_policy("q_learning", CFG), make_policy("sarsa", CFG)
    for p in (ql, sa):
        p.q("J_NW", ob.tab_key(r1, p.bins), create=True)[:] = [1.0, 5.0]
    mask_next = [True, True]
    ql.update("J_NW", r0, 0, 1.0, r1, mask_next)
    assert ql.q("J_NW", ob.tab_key(r0))[0] == pytest.approx(0.15 * (1 + 0.99 * 5.0))
    sa.update("J_NW", r0, 0, 1.0, r1, mask_next, next_action=0)
    assert sa.q("J_NW", ob.tab_key(r0))[0] == pytest.approx(0.15 * (1 + 0.99 * 1.0))
    ql2 = make_policy("q_learning", CFG)
    ql2.q("J_NW", ob.tab_key(r1), create=True)[:] = [1.0, 5.0]
    ql2.update("J_NW", r0, 0, 0.0, r1, [True, False])     # max over LEGAL actions only
    assert ql2.q("J_NW", ob.tab_key(r0))[0] == pytest.approx(0.15 * 0.99 * 1.0)
    with pytest.raises(ValueError): sa.update("J_NW", r0, 0, 0.0, r1, [True, False], next_action=1)

def test_epsilon_schedule_and_seeded_sampling():
    p = make_policy("sarsa", CFG); p.budget = 1000
    assert p.eps() == pytest.approx(0.90); p.steps = 350; assert p.eps() == pytest.approx(0.475)
    p.steps = 700; assert p.eps() == pytest.approx(0.05); p.steps = 999; assert p.eps() == pytest.approx(0.05)
    a, b = make_policy("sarsa", CFG, 7), make_policy("sarsa", CFG, 7)
    r = raw(qn=2)
    assert [a.sample("J_NW", r, None, [True, True])["target"] for _ in range(20)] == [b.sample("J_NW", r, None, [True, True])["target"] for _ in range(20)]

def test_fixed_time_through_mask():
    f = make_policy("fixed_time", CFG)
    p = f.predict("J_NW", raw(), None, [True, True], 30)
    assert p["target"] == fixed_target(30, 0, CFG) == 1 and p["mode"] == "schedule" and p["scores"] == [None, None]
    p = f.predict("J_NW", raw(), None, [True, False], 30)
    assert p["target"] == 0 and p["mode"] == "safety_mask" and p["scheduledTarget"] == 1

def test_checkpoint_round_trip_and_reject(tmp_path):
    p = make_policy("q_learning", CFG, 5); p.q("J_SE", (1, 0, 1, 0, 0, 1), create=True)[:] = [0.5, -0.5]; p.steps = 9
    p.save(str(tmp_path / "c.json"))
    q = make_policy("q_learning", CFG, 5); q.load(str(tmp_path / "c.json"))
    assert q.Q["J_SE"][(1, 0, 1, 0, 0, 1)] == [0.5, -0.5] and q.steps == 9
    with pytest.raises(ValueError): make_policy("sarsa", CFG).load(str(tmp_path / "c.json"))

def trained_policy():
    p = make_policy("q_learning", CFG)
    # state with NS queue high -> prefers NS ; make EW preferred when EW queue bins up
    for qn, qe, best in ((0, 0, 0), (5, 0, 0), (0, 5, 1), (0, 9, 1)):
        for tgt in (0, 1):
            for ph in (0, 1):
                key = ob.tab_key(raw(qn=qn, qe=qe, target=ph))
                p.q("J_NW", key, create=True)[:] = [1.0, 0.0] if best == 0 else [0.0, 1.0]
    return p

def record(r, p, mask=(True, True), controller="q_learning", mode="greedy"):
    pred = p.predict("J_NW", r, ob.vector(r), list(mask), 100)
    return {"decisionId": "x:1", "runId": "x", "t": 100, "junctionId": "J_NW", "controller": controller, "obsRaw": r,
            "mask": list(mask), "selectedTarget": pred["target"], "scores": pred["scores"], "scoreType": "q_value", "decisionMode": mode if pred["mode"] != "safety_mask" else "safety_mask"}

def test_rule_explanation_uses_exact_observation():
    p = trained_policy(); r = raw(qn=8, qe=2)
    ex = xai.rule_explanation(record(r, p))
    assert "8" in ex["text"] and "NS had 8 halted" in ex["text"] and "EW had 2" in ex["text"] and ex["rule"] == "greedy_choice"
    r2 = raw(qn=2, qe=8, phase="YELLOW", target=1, served=True)
    ex = xai.rule_explanation(record(r2, p, mask=(False, True)))
    assert ex["rule"] == "only_safe_action" and "YELLOW" in ex["text"]
    ex = xai.rule_explanation(record(raw(served=False), p, mask=(True, False)))
    assert "minimum green" in ex["text"]

def test_rule_explanation_larger_queue_rejected_is_not_causal():
    p = trained_policy(); r = raw(qn=0, qe=0)
    rec = record(r, p); rec["obsRaw"] = raw(qn=3, qe=9); rec["selectedTarget"] = 0; rec["scores"] = [1.0, 0.0]
    ex = xai.rule_explanation(rec)
    assert "was not chosen" in ex["text"] and "do not by themselves show why" in ex["text"]

def test_counterfactual_supported_flip_and_one_feature_only():
    p = trained_policy(); r = raw(qn=0, qe=0)           # prefers NS(0)
    r["approaches"]["E"].update(halting=0, count=3)      # E has 3 moving vehicles: raising halting to 3 is feasible
    cf = xai.counterfactual(p, record(r, p))
    assert cf["available"] and cf["flipFound"] and cf["feature"] == "halting_count_E"
    assert cf["originalTarget"] == "NS_GREEN" and cf["alternativeTarget"] == "EW_GREEN" and cf["before"] == 0 and cf["after"] == 3
    assert cf["trainingSupport"] is True and cf["scoreBefore"] == 0.0 and cf["scoreAfter"] == 1.0

def test_counterfactual_unsupported_flip_is_labelled():
    p = make_policy("q_learning", CFG)
    r = raw(qn=0, qe=0, target=1)                        # EW is current target, min green served
    r["approaches"]["E"].update(count=4)
    p.q("J_NW", ob.tab_key(r), create=True)[:] = [1.0, 0.0]     # only this state was ever visited; greedy = NS
    cf = xai.counterfactual(p, record(r, p))
    assert cf["flipFound"] and cf["trainingSupport"] is False and "outside observed training support" in cf["reason"]

def test_counterfactual_no_flip_blocked_and_fixed():
    p = make_policy("q_learning", CFG)                   # untrained: ties -> current target, never flips
    cf = xai.counterfactual(p, record(raw(), p)); assert cf["available"] and not cf["flipFound"] and "No flip" in cf["reason"]
    cf = xai.counterfactual(p, record(raw(), p, mask=(True, False))); assert not cf["available"] and "one legal" in cf["reason"]
    rec = record(raw(), p); rec["controller"] = "fixed_time"
    assert not xai.counterfactual(make_policy("fixed_time", CFG), rec)["available"]

def test_supplementary_fixed_15_schedule_and_labels():
    f = make_policy("fixed_time_15", CFG)
    assert f.id == "fixed_time_15"
    seq = [f.predict("J_NW", raw(), None, [True, True], t)["target"] for t in (0, 14, 15, 29, 30)]
    assert seq == [0, 0, 1, 1, 0]
    rec = record(raw(), make_policy("q_learning", CFG)); rec["controller"] = "fixed_time_15"
    assert not xai.counterfactual(f, rec)["available"] and "Fixed-time" in xai.rule_explanation({**rec, "decisionMode": "schedule", "scheduledTarget": 0})["text"]

def test_behavior_diagnostics_flags_always_switching_policy():
    from traffic_rl import report
    rows = [{"mask": [True, True], "selectedTarget": 1 - (i % 2), "obsRaw": raw(qn=5 if i % 2 else 0, qe=0 if i % 2 else 5, target=i % 2),
             "xai": {"counterfactual": {"available": True, "flipFound": False}}} for i in range(10)]
    d = report.behavior_diagnostics(rows)
    assert d["switch_rate_when_free"] == 1.0 and d["counterfactual_flip_rate"] == 0.0

def test_feature_importance_finds_driving_feature_and_handles_degenerate_cases():
    p = trained_policy(); r = raw(qn=0, qe=0)
    r["approaches"]["E"].update(halting=0, count=3)
    im = xai.feature_importance(p, record(r, p))
    assert im["available"] and len(im["features"]) == 8
    assert sum(f["share"] for f in im["features"]) == pytest.approx(1.0, abs=1e-3)
    assert xai.feature_importance(make_policy("q_learning", CFG), record(raw(), make_policy("q_learning", CFG)))["top"] is None
    cf = xai.feature_importance(p, record(r, p, mask=(True, False))); assert not cf["available"] and "one legal" in cf["reason"]
    rec = record(r, p); rec["controller"] = "fixed_time"
    assert not xai.feature_importance(make_policy("fixed_time", CFG), rec)["available"]
