import numpy as np, pytest
from traffic_rl import config, network, demand, signals, observation as ob
from traffic_rl.engine import FakeEngine
from traffic_rl.env import TrafficCore
from traffic_rl.signals import JunctionSignal, SignalError

CFG = config.load("configs/smoke.toml")
META = network.build_meta(CFG)

def test_network_geometry_and_routes():
    assert len(META["edges"]) == 24 and len(META["routes"]) == 8
    for j, a in META["approaches"].items():
        assert set(a) == {"N", "E", "S", "W"}
    for r in META["routes"].values():  # each through route crosses two signals
        assert sum(1 for n in r["nodes"] if n.startswith("J_")) == 2
    assert META["edges"]["BW_T__J_NW"]["length"] == 150

def test_write_sources_deterministic(tmp_path):
    _, h1 = network.write_sources(CFG, tmp_path / "a"); _, h2 = network.write_sources(CFG, tmp_path / "b")
    assert h1 == h2
    assert (tmp_path / "a" / "net.con.xml").read_text().count("<connection ") == 4 * 4 * 2

def test_demand_deterministic_and_rates(tmp_path):
    full = config.load()
    a = demand.generate(full, "balanced", 2001, META); b = demand.generate(full, "balanced", 2001, META)
    assert a == b and demand.demand_hash(a) == demand.demand_hash(b)
    assert all(a[i]["depart"] <= a[i + 1]["depart"] for i in range(len(a) - 1))
    assert max(v["depart"] for v in a) < 840
    expect = 8 * 420 / 3600 * 840
    assert 0.8 * expect < len(a) < 1.2 * expect
    h1 = demand.write_rou(full, a, META, tmp_path / "1.rou.xml"); h2 = demand.write_rou(full, b, META, tmp_path / "2.rou.xml")
    assert h1 == h2 and (tmp_path / "1.rou.xml").read_bytes() == (tmp_path / "2.rou.xml").read_bytes()

def test_rush_major_axis_flips_by_parity():
    r_even = demand.route_rates(CFG, "rush", 2002, META["routes"]); r_odd = demand.route_rates(CFG, "rush", 2003, META["routes"])
    assert r_even["EB_T"] == 780 and r_even["SB_L"] == 220
    assert r_odd["EB_T"] == 220 and r_odd["SB_L"] == 780

AX = ["NS", "EW"] * 4
def test_min_green_yellow_allred_timing():
    s = JunctionSignal("J", AX)
    assert s.mask(0) == [True, False]
    s.update(5); assert s.mask(5) == [True, False]          # min green not served
    with pytest.raises(SignalError): s.request(1, 5)
    s.update(10); assert s.mask(10) == [True, True]
    s.request(1, 10); assert s.phase == "YELLOW" and s.mask(10) == [False, True]
    assert s.state_string() == "".join("y" if a == "NS" else "r" for a in AX)
    for t in (11, 12): s.update(t); assert s.phase == "YELLOW"
    s.update(13); assert s.phase == "ALL_RED" and set(s.state_string()) == {"r"}
    s.update(14); assert s.phase == "EW" and s.stable == "EW" and s.green_t0 == 14
    assert s.mask(20) == [False, True] and s.mask(24) == [True, True]

def test_no_conflicting_greens():
    s = JunctionSignal("J", AX)
    for t in range(0, 200):
        s.update(t)
        m = s.mask(t)
        s.request(1 if (t // 11) % 2 else 0, t) if m[1 if (t // 11) % 2 else 0] else None
        st = s.state_string()
        gs = {AX[i] for i, c in enumerate(st) if c == "G"}
        assert len(gs) <= 1

def test_link_axes_validation():
    heading = {"a": "E", "b": "N"}
    assert signals.link_axes_from_lanes([[("a_0", "x", "v")], [("b_0", "x", "v")]], heading) == ["EW", "NS"]
    with pytest.raises(SignalError): signals.link_axes_from_lanes([[("a_0", "x", "v")]], heading)

def test_fixed_schedule():
    assert [signals.fixed_target(t, 0, CFG) for t in (0, 29, 30, 59, 60)] == [0, 0, 1, 1, 0]
    assert signals.fixed_target(0, 1, CFG) == 0 and signals.fixed_target(15, 1, CFG) == 1

def raw_example(qn=3, qe=0, cap=10, **kw):
    ap = {s: {"count": 0, "halting": 0, "meanSpeed": 0.0, "capacity": cap, "laneIds": []} for s in ob.SIDES}
    ap["N"]["halting"] = qn; ap["E"]["halting"] = qe; ap["N"]["count"] = qn; ap["E"]["count"] = qe
    r = {"approaches": ap, "phase": "NS", "target": 0, "greenElapsed": 15.0, "minGreenServed": True}; r.update(kw); return r

def test_observation_vector_and_key():
    v = ob.vector(raw_example(qn=20, cap=10))
    assert v.shape == (16,) and v[0] == 1.0 and v[12] == 1.0 and v[14] == 0.5 and v[15] == 1.0
    assert ob.capacity(300) == 40 and ob.capacity(1) == 1
    k = ob.tab_key(raw_example(qn=3, qe=0, cap=10))
    assert k[0] == 1 and k[1] == 0 and k[4] == 0 and k[5] == 1   # mean NS queue .15 -> bin 1

def test_env_contract_and_same_snapshot():
    meta = META
    core = TrafficCore(CFG, meta, [], lambda: FakeEngine(meta, 1), "t")
    obs = core.reset()
    assert core.t == CFG["sim"]["warmup"] and set(obs) == set(signals.__dict__.get("x", obs))
    assert all(o["vector"].shape == (16,) for o in obs.values())
    t_prev = core.t; n = 0
    while not core.done:
        acts = {j: int(np.argmax(o["mask"])) for j, o in obs.items()}
        obs, rew, term, trunc, info = core.step(acts)
        n += 1
        assert all(-5 <= r <= 5 for r in rew.values())
    assert core.t == CFG["sim"]["horizon"] and n == (180 - 30) // 5 and all(trunc.values())
    times = {d["t"] for d in core.decisions}
    assert len(core.decisions) == 4 * n and all(d["mask"] for d in core.decisions)
    with pytest.raises(SignalError):
        core.step({"J_NW": 0})
    core.close()

def test_illegal_action_fails_with_context():
    core = TrafficCore(CFG, META, [], lambda: FakeEngine(META, 1), "t"); core.reset()
    bad = {j: (1 if o["mask"][1] is False else 0) for j, o in core.obs.items()}
    if any(not o["mask"][bad[j]] for j, o in core.obs.items()):
        with pytest.raises(SignalError, match="illegal target"):
            core.step(bad)


def test_surge_flips_major_axis_midway():
    a = demand.route_rates(CFG, "surge", 2002, META["routes"], t=0)
    b = demand.route_rates(CFG, "surge", 2002, META["routes"], t=CFG["sim"]["depart_end"] // 2)
    assert a["EB_T"] == 1700 and a["SB_L"] == 100 and b["EB_T"] == 100 and b["SB_L"] == 1700
    full = config.load()
    v = demand.generate(full, "surge", 2002, META)
    assert v == demand.generate(full, "surge", 2002, META)
    half = full["sim"]["depart_end"] // 2
    ew = lambda xs: sum(1 for d in xs if META["routes"][d["route"]]["axis"] == "EW")
    first = [d for d in v if d["depart"] < half]; second = [d for d in v if d["depart"] >= half]
    assert ew(first) > len(first) / 2 > ew(second)

def test_step_reports_switched_flag():
    core = TrafficCore(CFG, META, [], lambda: FakeEngine(META, 1), "t")
    obs = core.reset()
    acts = {j: int(np.argmax(o["mask"])) for j, o in obs.items()}
    _, _, _, _, info = core.step(acts)
    assert all(isinstance(i["switched"], bool) for i in info.values())
    core.close()

def test_mixed_scenario_mix_and_legacy_scenarios_untouched(tmp_path):
    full = config.load()
    m = demand.generate(full, "mixed", 2001, META)
    assert m == demand.generate(full, "mixed", 2001, META)
    kinds = {d["vtype"] for d in m}
    assert {"car", "bus", "pickup", "microbus", "boxtruck", "semi"} <= kinds
    share = sum(1 for d in m if d["vtype"] in ("boxtruck", "semi")) / len(m)
    assert 0.05 < share < 0.25
    b = demand.generate(full, "balanced", 2001, META)
    assert {d["vtype"] for d in b} <= {"car", "bus"}
    demand.write_rou(full, m, META, tmp_path / "m.rou.xml")
    txt = (tmp_path / "m.rou.xml").read_text()
    assert 'id="semi" vClass="truck" length="16.0"' in txt and 'id="bus" vClass="bus"' in txt and 'id="microbus" vClass="passenger"' in txt
    assert abs(sum(full["traffic"]["mix"].values()) - 1.0) < 1e-9
