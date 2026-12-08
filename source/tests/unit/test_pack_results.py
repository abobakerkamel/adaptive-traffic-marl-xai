import json, zipfile
import pytest
from traffic_rl import cli


def _fake_workdir(w):
    (w / "replays" / "runs" / "r1").mkdir(parents=True)
    (w / "network").mkdir()
    (w / "summary.json").write_text(json.dumps({"provenance": {"profile": "final", "configHash": "abc123", "trainDecisions": 30000,
                                                              "policySeeds": [101], "scenarios": ["light", "mixed"]}}))
    (w / "runs.csv").write_text("a,b\n1,2\n")
    (w / "replays" / "catalog.json").write_text("{}")
    (w / "replays" / "runs" / "r1" / "frames_000.json").write_text("[1,2,3]")
    (w / "network" / "map.json").write_text("{}")
    (w / "__pycache__").mkdir(); (w / "__pycache__" / "x.pyc").write_bytes(b"x")


def test_pack_then_import_roundtrip_and_existing_folder_is_moved_aside(tmp_path, capsys):
    src = tmp_path / "pc2" / "data" / "final"; src.mkdir(parents=True); _fake_workdir(src)
    out = tmp_path / "Results_final.zip"
    assert cli.main.__name__ == "main"
    a = type("A", (), {"workdir": str(src), "out": str(out)})()
    assert cli.pack_results_cmd(a) == 0
    names = zipfile.ZipFile(out).namelist()
    assert "PACK_INFO.json" in names and "summary.json" in names and "replays/runs/r1/frames_000.json" in names
    assert not any("__pycache__" in n for n in names)

    root = tmp_path / "pc1" / "data"; (root / "final").mkdir(parents=True); (root / "final" / "OLD.txt").write_text("old")
    b = type("B", (), {"zip": str(out), "data_root": str(root), "profile": None, "build_demo": False})()
    assert cli.import_results_cmd(b) == 0
    assert (root / "final" / "summary.json").exists() and (root / "final" / "replays" / "catalog.json").exists()
    assert not (root / "final" / "OLD.txt").exists()
    moved = [p for p in root.iterdir() if p.name.startswith("final_old_")]
    assert len(moved) == 1 and (moved[0] / "OLD.txt").read_text() == "old"
    text = capsys.readouterr().out
    assert "abc123" in text and "30000" in text


def test_pack_warns_when_benchmark_not_finished(tmp_path, capsys):
    w = tmp_path / "data" / "final"; w.mkdir(parents=True); (w / "checkpoints").mkdir(); (w / "checkpoints" / "x.json").write_text("{}")
    a = type("A", (), {"workdir": str(w), "out": str(tmp_path / "p.zip")})()
    assert cli.pack_results_cmd(a) == 0
    assert "summary.json is missing" in capsys.readouterr().out
    root = tmp_path / "d2"
    assert cli.import_results_cmd(type("B", (), {"zip": str(tmp_path / "p.zip"), "data_root": str(root), "profile": None, "build_demo": False})()) == 0
    assert "no summary.json" in capsys.readouterr().out


def test_import_refuses_path_traversal_and_foreign_zips(tmp_path, capsys):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("PACK_INFO.json", json.dumps({"profile": "final"})); z.writestr("../evil.txt", "x")
    root = tmp_path / "data"
    assert cli.import_results_cmd(type("B", (), {"zip": str(bad), "data_root": str(root), "profile": None, "build_demo": False})()) == 1
    assert not (tmp_path / "evil.txt").exists() and not root.exists()   # nothing created or moved before the check passes
    foreign = tmp_path / "foreign.zip"
    with zipfile.ZipFile(foreign, "w") as z: z.writestr("a.txt", "x")
    assert cli.import_results_cmd(type("B", (), {"zip": str(foreign), "data_root": str(root), "profile": None, "build_demo": False})()) == 1
    assert cli.import_results_cmd(type("B", (), {"zip": str(bad), "data_root": str(root), "profile": "../x", "build_demo": False})()) == 1


def test_pack_missing_folder_is_a_clear_error(tmp_path, capsys):
    assert cli.pack_results_cmd(type("A", (), {"workdir": str(tmp_path / "nope"), "out": None})()) == 1
    assert "does not exist" in capsys.readouterr().out


def test_end_to_end_pack_import_and_demo_build_from_real_replay_layout(tmp_path):
    """Replay folder written by the real exporter (toy kinematics) -> pack -> import on 'another computer' -> demo HTML builds."""
    import copy, importlib.util
    from pathlib import Path
    from traffic_rl import config, network, demand, replay as rp
    spec = importlib.util.spec_from_file_location("make_fixture", Path(__file__).resolve().parents[1] / "fixtures" / "make_fixture.py")
    mf = importlib.util.module_from_spec(spec); spec.loader.exec_module(mf)
    cfg = config.load(mf.ROOT / "configs" / "smoke.toml"); cfg["sim"].update(horizon=120, warmup=30, depart_end=100)
    meta = network.build_meta(cfg); veh = demand.generate(cfg, "balanced", 2001, meta); dh = demand.demand_hash(veh)
    mp = network.export_map(meta, "FIXTURE")
    src = tmp_path / "pc2" / "data" / "final"; entries = []
    (src / "network").mkdir(parents=True); (src / "network" / "map.json").write_text(json.dumps(mp))
    for ctl in ("fixed_time", "fixture_greedy"):
        fr, dec, met = mf.run_toy(cfg, meta, copy.deepcopy(veh), "fixed_time" if ctl == "fixed_time" else "fixture_greedy", 120, 30)
        info = {"runId": f"R_{ctl}", "algorithm": ctl, "scenario": "balanced", "seed": 2001, "demandHash": dh, "checkpoint": "none", "mapId": "FIXTURE", "warmup": 30, "horizon": 120, "source": "test"}
        entries.append(rp.write_run(src / "replays", info["runId"], info, fr, dec, met))
    rp.write_catalog(src / "replays", entries, mp)
    (src / "summary.json").write_text(json.dumps({"provenance": {"profile": "final", "configHash": "x", "trainDecisions": 1, "policySeeds": [1], "scenarios": ["balanced"]}}))
    z = tmp_path / "Results_final.zip"
    assert cli.pack_results_cmd(type("A", (), {"workdir": str(src), "out": str(z)})()) == 0
    root = tmp_path / "pc1" / "data"; demo = tmp_path / "pc1" / "demo" / "Traffic_Demo.html"; demo.parent.mkdir(parents=True)
    assert cli.import_results_cmd(type("B", (), {"zip": str(z), "data_root": str(root), "profile": None, "build_demo": True, "demo_out": str(demo)})()) == 0
    assert demo.exists() and demo.stat().st_size > 10_000
