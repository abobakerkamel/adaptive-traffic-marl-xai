"""FastAPI server (loopback by default). All IDs are validated against the catalog manifest; no path or shell input is ever accepted."""
import asyncio, json, re
from pathlib import Path

ID_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,120}$")
from . import ALGORITHMS, SCENARIOS, SCHEMA_VERSION

def create_app(root="build", webroot=None, cfg=None):
    from fastapi import FastAPI, HTTPException, Query, WebSocket
    from fastapi.responses import FileResponse, JSONResponse
    from fastapi.staticfiles import StaticFiles
    from pydantic import BaseModel
    from . import config as C, replay as rp
    cfg = cfg or C.load()
    root = Path(root).resolve(); rdir = root / "replays"
    app = FastAPI(title="Adaptive Traffic")

    def catalog():
        f = rdir / "catalog.json"
        return json.loads(f.read_text()) if f.exists() else {"schemaVersion": SCHEMA_VERSION, "runs": []}

    def run_dir(run_id):
        if not ID_RE.match(run_id) or run_id not in {r["runId"] for r in catalog()["runs"]}:
            raise HTTPException(404, "unknown run")
        return rdir / "runs" / run_id

    @app.get("/api/health")
    def health():
        return {"ok": True, "schemaVersion": SCHEMA_VERSION, "runs": len(catalog()["runs"])}

    @app.get("/api/catalog")
    def cat():
        return catalog()

    @app.get("/api/maps/{map_id}")
    def get_map(map_id: str):
        if not ID_RE.match(map_id) or not (rdir / "maps" / f"{map_id}.json").exists():
            raise HTTPException(404, "unknown map")
        return FileResponse(rdir / "maps" / f"{map_id}.json")

    @app.get("/api/runs/{run_id}/summary")
    def summary(run_id: str):
        return json.loads((run_dir(run_id) / "summary.json").read_text())

    @app.get("/api/runs/{run_id}/frames")
    def frames(run_id: str, frm: int = Query(0, alias="from"), to: int = 60):
        d = run_dir(run_id)
        if frm < 0 or to < frm or to - frm > 120:
            raise HTTPException(400, "range must satisfy 0<=from<=to and span<=120 s")
        meta = json.loads((d / "summary.json").read_text())["run"]
        out = []
        for i in range(frm // meta["chunkSeconds"], min(meta["chunks"] - 1, to // meta["chunkSeconds"]) + 1):
            out += [f for f in json.loads((d / f"frames_{i:03d}.json").read_text())["frames"] if frm <= f["t"] <= to]
        return {"schemaVersion": SCHEMA_VERSION, "frames": out}

    @app.get("/api/runs/{run_id}/decisions")
    def decisions(run_id: str, junction: str = "", frm: int = Query(0, alias="from"), to: int = 10 ** 6):
        d = run_dir(run_id); out = []
        if junction and not re.match(r"^J_(NW|NE|SW|SE)$", junction):
            raise HTTPException(400, "bad junction")
        for line in (d / "decisions.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if (not junction or r["junctionId"] == junction) and frm <= r["t"] <= to:
                out.append(r)
        return {"schemaVersion": SCHEMA_VERSION, "decisions": out[:5000]}

    @app.get("/api/runs/{run_id}/bundle")
    def bundle(run_id: str):
        d = run_dir(run_id)
        meta = json.loads((d / "summary.json").read_text())["run"]
        fr = []
        for i in range(meta["chunks"]):
            fr += json.loads((d / f"frames_{i:03d}.json").read_text())["frames"]
        dec = [json.loads(l) for l in (d / "decisions.jsonl").read_text(encoding="utf-8").splitlines()]
        return rp.compact_run(fr, dec, meta, meta["warmup"])

    @app.websocket("/api/live/{run_id}")
    async def live(ws: WebSocket, run_id: str):
        await ws.accept()
        try:
            d = run_dir(run_id)
        except HTTPException:
            await ws.send_json({"status": "error", "source": "none", "message": "unknown run"}); await ws.close(); return
        meta = json.loads((d / "summary.json").read_text())["run"]
        await ws.send_json({"status": "replay", "source": "recorded", "message": "Recorded replay (not a live simulation)"})
        for i in range(meta["chunks"]):
            for fr in json.loads((d / f"frames_{i:03d}.json").read_text())["frames"]:
                await ws.send_json({"status": "replay", "source": "recorded", "frame": fr}); await asyncio.sleep(0.05)
        await ws.close()

    class SimReq(BaseModel):
        algorithm: str
        scenario: str
        demandSeed: int
        checkpointSeed: int = 101

    @app.post("/api/simulate")
    def simulate(req: SimReq):
        """Short genuine SUMO run with an included checkpoint. Allowlisted inputs only."""
        from . import evaluate as ev
        from .simrun import ensure_network
        if req.algorithm not in ALGORITHMS or req.scenario not in SCENARIOS or not (1 <= req.demandSeed <= 99999) or req.checkpointSeed not in cfg["train"]["policy_seeds"]:
            raise HTTPException(400, "invalid selector")
        c = json.loads(json.dumps(cfg)); c["sim"]["horizon"] = 300; c["sim"]["depart_end"] = 240
        net = ensure_network(c, str(root))
        pol = ev.load_policy(c, req.algorithm, req.checkpointSeed, str(root))
        row, frames_, decs, dh = ev.evaluate_run(c, net, pol, req.scenario, req.demandSeed, str(root), "live", record=True)
        meta = ev.export_replay(c, net, root, pol, row, frames_, decs, dh)
        cat_ = catalog(); cat_["runs"] = [r for r in cat_["runs"] if r["runId"] != meta["runId"]] + [meta]
        rp.write_catalog(rdir, cat_["runs"], json.loads((root / "network" / "map.json").read_text()))
        return meta

    if webroot and Path(webroot).exists():
        app.mount("/", StaticFiles(directory=str(webroot), html=True), name="app")
    return app
