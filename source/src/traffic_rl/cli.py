import argparse, json, os, platform, shutil, sys, zipfile
from pathlib import Path
from . import config as C, ALGORITHMS, SCENARIOS
from .network import find_sumo_tool

ROOT = C.root_dir()          # .../source

def _cfg(a):
    return C.load(a.config) if getattr(a, "config", None) else C.load()

def doctor(a):
    ok = True
    def line(name, good, fix):
        nonlocal ok
        print(("[ OK ] " if good else "[MISS] ") + name + ("" if good else "  -> FIX: " + fix)); ok &= good
    line(f"Python >= 3.11 (found {platform.python_version()})", sys.version_info >= (3, 11), "install Python 3.11+ or use runtime/python")
    for m, pipn in (("numpy", "numpy"), ("torch", "torch"), ("gymnasium", "gymnasium"), ("pettingzoo", "pettingzoo"), ("fastapi", "fastapi"),
                    ("uvicorn", "uvicorn"), ("matplotlib", "matplotlib"), ("traci", "traci"), ("sumolib", "sumolib"), ("pytest", "pytest")):
        try:
            __import__(m); line(f"python package {m}", True, "")
        except Exception:
            line(f"python package {m}", False, f"pip install {pipn}   (or run Setup_Full_Local.cmd)")
    for t in ("sumo", "netconvert"):
        line(f"SUMO tool {t}", bool(find_sumo_tool(t)), "install Eclipse SUMO and set SUMO_HOME, or place it in runtime/sumo")
    node = shutil.which("node"); print(("[ OK ] " if node else "[info] ") + "Node (only needed to rebuild the web UI): " + (node or "not found, not required to run"))
    print("Offline demo needs only a browser (demo/Traffic_Demo.html)." if not ok else "All prerequisites present.")
    return 0 if ok else 1

def network_cmd(a):
    from .simrun import ensure_network
    cfg = _cfg(a); n = ensure_network(cfg, a.workdir); print("network ready:", n["net"], "mapId", n["mapId"])

def train_cmd(a):
    from .train import train
    cfg = _cfg(a); print(train(cfg, a.algorithm, a.seed, a.workdir))

def benchmark_cmd(a):
    from .evaluate import benchmark
    cfg = _cfg(a); agg = benchmark(cfg, a.workdir, a.resume, workers=a.workers); print(json.dumps(agg["provenance"], indent=1))

def evaluate_cmd(a):
    from . import evaluate as ev
    from .simrun import ensure_network
    cfg = _cfg(a); net = ensure_network(cfg, a.workdir); pol = ev.load_policy(cfg, a.algorithm, a.seed, a.workdir)
    row, *_ = ev.evaluate_run(cfg, net, pol, a.scenario, a.demand_seed, a.workdir, "none" if a.algorithm == "fixed_time" else f"s{a.seed}")
    print(json.dumps(row, indent=1))

def export_cmd(a):
    from . import evaluate as ev
    from .simrun import ensure_network
    cfg = _cfg(a); net = ensure_network(cfg, a.workdir); pol = ev.load_policy(cfg, a.algorithm, a.seed, a.workdir)
    row, fr, dec, dh = ev.evaluate_run(cfg, net, pol, a.scenario, a.demand_seed, a.workdir, "none" if a.algorithm == "fixed_time" else f"s{a.seed}", record=True)
    print(json.dumps(ev.export_replay(cfg, net, Path(a.workdir), pol, row, fr, dec, dh), indent=1))

def build_demo_cmd(a):
    from . import replay as rp
    rdir = Path(a.workdir) / "replays"; cat = json.loads((rdir / "catalog.json").read_text())
    runs = []
    for r in cat["runs"]:
        d = rdir / "runs" / r["runId"]; meta = json.loads((d / "summary.json").read_text())
        fr = [x for i in range(meta["run"]["chunks"]) for x in json.loads((d / f"frames_{i:03d}.json").read_text())["frames"]]
        dec = [json.loads(l) for l in (d / "decisions.jsonl").read_text(encoding="utf-8").splitlines()]
        c = rp.compact_run(fr, dec, meta["run"], meta["run"]["warmup"]); c["metrics"] = meta["metrics"]; runs.append(c)
    mfile = rdir / "maps" / f"{cat['runs'][0]['mapId']}.json"
    if not mfile.exists():   # fall back to the map exported next to the network (same geometry), never fail the demo build on a missing copy
        mfile = Path(a.workdir) / "network" / "map.json"
        print(f"note: replays/maps copy missing, using {mfile}")
    mp = json.loads(mfile.read_text(encoding="utf-8"))
    n = rp.build_demo_html({"map": mp, "runs": runs, "genuine": True}, ROOT / "web" / "viewer.html", a.out)
    print("demo written", a.out, n, "bytes (base64)")

def serve_cmd(a):
    import uvicorn
    from .api import create_app
    web = ROOT.parent / "app"
    uvicorn.run(create_app(a.workdir, web if web.exists() else None, _cfg(a)), host=a.host, port=a.port)

def package_cmd(a):
    base = ROOT.parent; name = "Adaptive_Traffic_Windows"
    out = base.parent / "dist" / (f"{name}.zip" if a.phase == 3 else f"{name}_Phase2.zip"); out.parent.mkdir(exist_ok=True, parents=True)
    skip = {"__pycache__", ".pytest_cache", "dist", "dist_private", ".git", "node_modules", "private", "build"}
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(base.rglob("*")):
            if p.is_file() and not (set(p.parts) & skip) and not p.suffix == ".pyc":
                z.write(p, Path(name) / p.relative_to(base))
    print("package:", out, f"({out.stat().st_size/1e6:.1f} MB)")

def report_cmd(a):
    from . import report
    w = Path(a.workdir); team = json.loads((ROOT / "private" / "team.json").read_text(encoding="utf-8"))["team"] if a.private else None
    md = report.results_markdown(w, a.phase, team); out = Path(a.out or w / f"report_phase{a.phase}"); out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text(md, encoding="utf-8"); print("markdown:", out.with_suffix(".md"))
    try:
        report.to_pdf(md, out.with_suffix(".pdf")); print("pdf:", out.with_suffix(".pdf"))
    except Exception as e:
        print("PDF export unavailable (", e, "): open the .md or print it from a browser.")

def submission_cmd(a):
    """Private submission bundle (contains student IDs: never part of the public ZIP)."""
    from . import report
    team = json.loads((ROOT / "private" / "team.json").read_text(encoding="utf-8")); out = Path(a.out)
    p1 = out / "Phase 1"; p1.mkdir(parents=True, exist_ok=True); d, i = report.phase1_markdown(team)
    for md, name in ((d, "Project_Description"), (i, "Team_Information")):
        try: report.to_pdf(md, p1 / f"{name}.pdf")
        except Exception: (p1 / f"{name}.md").write_text(md, encoding="utf-8")
    for ph, folder, rep, res in ((2, "Phase 2", "Implementation_Report", "Experimental_Results"), (3, "Phase 3", "Final_Report", "Final_Experimental_Results")):
        w = Path(a.phase2_dir if ph == 2 else a.phase3_dir) if (a.phase2_dir if ph == 2 else a.phase3_dir) else None
        d = out / folder; d.mkdir(exist_ok=True)
        if w and (w / "summary.json").exists():
            md = report.results_markdown(w, ph, team["team"])
            try: report.to_pdf(md, d / f"{rep}.pdf")
            except Exception: (d / f"{rep}.md").write_text(md, encoding="utf-8")
            shutil.copytree(w, d / res, dirs_exist_ok=True, ignore=shutil.ignore_patterns("network", "demand", "checkpoints"))
            shutil.copytree(w / "checkpoints", d / res / "checkpoints", dirs_exist_ok=True) if (w / "checkpoints").exists() else None
        else:
            (d / "MISSING_RESULTS.txt").write_text(f"No benchmark results were supplied for {folder}. Run Generate_Results.cmd and re-run this command.\n")
        shutil.copytree(ROOT, d / ("Source_Code" if ph == 2 else "Final_Project_Implementation"), dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("build", "__pycache__", ".pytest_cache", "private", "*.pyc"))
        (d / "Demonstration").mkdir(exist_ok=True)
    print("submission bundle:", out)

PACK_SKIP = {"__pycache__", ".pytest_cache"}

def pack_results_cmd(a):
    """Zip one results folder (data/<profile>) so it can be moved to another computer and finished there."""
    import datetime
    w = Path(a.workdir).resolve()
    if not w.is_dir():
        print(f"error: {w} does not exist. Run Generate_Results.cmd {w.name} first."); return 1
    done = (w / "summary.json").exists()
    if not done:
        print("WARNING: summary.json is missing, so the benchmark has not finished. The pack will still hold the checkpoints and partial data;")
        print("         finishing it needs Generate_Results.cmd (it resumes) on a computer that has SUMO.")
    out = Path(a.out or w.parent.parent / f"Results_{w.name}.zip").resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    info = {"profile": w.name, "finished": done, "created": datetime.datetime.now().isoformat(timespec="seconds"), "python": platform.python_version(), "platform": platform.platform()}
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr("PACK_INFO.json", json.dumps(info, indent=1))
        for p in sorted(w.rglob("*")):
            if p.is_file() and not (set(p.relative_to(w).parts) & PACK_SKIP) and p.suffix != ".pyc":
                z.write(p, p.relative_to(w).as_posix()); n += 1
    print(f"packed {n} files from {w} -> {out} ({out.stat().st_size/1e6:.1f} MB)")
    print("Copy this ONE file to the other computer, then run: Import_Results.cmd " + out.name)
    return 0

def import_results_cmd(a):
    """Unpack a results zip made by pack-results into data/<profile>. An existing folder is moved aside, never deleted."""
    import datetime
    zp = Path(a.zip).resolve()
    if not zp.is_file():
        print(f"error: {zp} not found."); return 1
    with zipfile.ZipFile(zp) as z:
        names = z.namelist()
        if "PACK_INFO.json" not in names:
            print("error: this zip was not made by Pack_Results.cmd (no PACK_INFO.json)."); return 1
        info = json.loads(z.read("PACK_INFO.json"))
        profile = a.profile or info["profile"]
        if not profile.replace("_", "").replace("-", "").isalnum():
            print(f"error: unsafe profile name {profile!r}"); return 1
        root = Path(a.data_root).resolve(); dest = root / profile
        for m in z.infolist():     # check every path BEFORE touching anything on disk
            t = (dest / m.filename).resolve()
            if m.filename != "PACK_INFO.json" and dest.resolve() != t and dest.resolve() not in t.parents:
                print(f"error: unsafe path in zip: {m.filename}"); return 1
        if dest.exists() and any(dest.iterdir()):
            aside = root / f"{profile}_old_{datetime.datetime.now():%Y%m%d_%H%M%S}"
            dest.rename(aside); print(f"existing {dest} moved to {aside}")
        dest.mkdir(parents=True, exist_ok=True); base = dest.resolve()
        n = 0
        for m in z.infolist():
            if m.is_dir() or m.filename == "PACK_INFO.json":
                continue
            t = (base / m.filename).resolve()
            if base != t and base not in t.parents:      # refuse paths that would escape the target folder
                print(f"error: unsafe path in zip: {m.filename}"); return 1
            t.parent.mkdir(parents=True, exist_ok=True)
            with z.open(m) as src, open(t, "wb") as dst:
                shutil.copyfileobj(src, dst)
            n += 1
    print(f"unpacked {n} files into {dest} (packed {info.get('created')} on Python {info.get('python')})")
    sj = dest / "summary.json"
    if sj.exists():
        pv = json.loads(sj.read_text(encoding="utf-8")).get("provenance", {})
        print(f"results: profile {pv.get('profile')} | config {pv.get('configHash')} | {pv.get('trainDecisions')} training decisions | policy seeds {pv.get('policySeeds')} | scenarios {pv.get('scenarios')}")
    else:
        print("WARNING: no summary.json in this pack: the benchmark had not finished on the other computer.")
    if not (dest / "replays" / "catalog.json").exists():
        print("note: no replays/catalog.json, so the demo cannot be built from this pack.")
    elif a.build_demo:
        out = getattr(a, "demo_out", None) or ROOT.parent / "demo" / "Traffic_Demo.html"
        try:
            build_demo_cmd(type("D", (), {"workdir": str(dest), "out": str(out)})())
        except Exception as e:
            print(f"demo build failed: {type(e).__name__}: {e}. The data is in place: try Build_Demo.cmd {profile}"); return 1
    return 0

def main(argv=None):
    ap = argparse.ArgumentParser(prog="traffic_rl"); sp = ap.add_subparsers(dest="cmd", required=True)
    def add(name, fn, **kw):
        p = sp.add_parser(name); p.set_defaults(fn=fn); p.add_argument("--config"); p.add_argument("--workdir", default=str(ROOT / "build"))
        return p
    add("doctor", doctor)
    add("network", network_cmd)
    p = add("train", train_cmd); p.add_argument("--algorithm", required=True, choices=["q_learning", "sarsa", "a2c", "ppo", "mappo"]); p.add_argument("--seed", type=int, default=101)
    p = add("benchmark", benchmark_cmd); p.add_argument("--resume", action="store_true"); p.add_argument("--workers", type=int, default=None, help="parallel training runs (default from config, 1)")
    for n, f in (("evaluate", evaluate_cmd), ("export-replay", export_cmd)):
        p = add(n, f); p.add_argument("--algorithm", required=True, choices=ALGORITHMS + ["fixed_time_15"]); p.add_argument("--scenario", required=True, choices=SCENARIOS)
        p.add_argument("--demand-seed", type=int, required=True); p.add_argument("--seed", type=int, default=101)
    p = add("build-demo", build_demo_cmd); p.add_argument("--out", default=str(ROOT.parent / "demo" / "Traffic_Demo.html"))
    p = add("serve", serve_cmd); p.add_argument("--host", default="127.0.0.1"); p.add_argument("--port", type=int, default=8000)
    p = add("report", report_cmd); p.add_argument("--phase", type=int, choices=[2, 3], default=3); p.add_argument("--out"); p.add_argument("--private", action="store_true")
    p = add("submission", submission_cmd); p.add_argument("--out", required=True); p.add_argument("--phase2-dir"); p.add_argument("--phase3-dir")
    p = add("pack-results", pack_results_cmd); p.add_argument("--out")
    p = add("import-results", import_results_cmd); p.add_argument("--zip", required=True); p.add_argument("--data-root", default=str(ROOT.parent / "data")); p.add_argument("--profile"); p.add_argument("--build-demo", action="store_true"); p.add_argument("--demo-out")
    p = add("package", package_cmd); p.add_argument("--phase", type=int, choices=[2, 3], default=3)
    a = ap.parse_args(argv)
    r = a.fn(a); sys.exit(r or 0)
