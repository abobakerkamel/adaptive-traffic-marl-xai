"""Replay bundles (schemaVersion=1): per-run frames in 30 s chunks, decisions.jsonl, summary.json, catalog manifest."""
import base64, gzip, json
from pathlib import Path
from . import SCHEMA_VERSION

CHUNK = 30
TYPE_CODE = {"car": 0, "bus": 1, "pickup": 2, "microbus": 3, "boxtruck": 4, "semi": 5}

def write_run(root, run_id, info, frames, decisions, summary):
    d = Path(root) / "runs" / run_id; d.mkdir(parents=True, exist_ok=True)
    chunks = 0
    for i in range(0, len(frames), CHUNK):
        (d / f"frames_{chunks:03d}.json").write_text(json.dumps({"schemaVersion": SCHEMA_VERSION, "from": frames[i]["t"], "frames": frames[i:i + CHUNK]}), encoding="utf-8")
        chunks += 1
    with open(d / "decisions.jsonl", "w", encoding="utf-8") as f:
        for r in decisions:
            f.write(json.dumps(r) + "\n")
    meta = dict(info, schemaVersion=SCHEMA_VERSION, chunks=chunks, chunkSeconds=CHUNK, frameCount=len(frames),
                duration=frames[-1]["t"] if frames else 0)
    (d / "summary.json").write_text(json.dumps({"run": meta, "metrics": summary}), encoding="utf-8")
    return meta

def write_catalog(root, entries, map_json):
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    (root / "catalog.json").write_text(json.dumps({"schemaVersion": SCHEMA_VERSION, "runs": entries}), encoding="utf-8")
    (root / "maps").mkdir(exist_ok=True)
    (root / "maps" / f"{map_json['mapId']}.json").write_text(json.dumps(map_json), encoding="utf-8")

def compact_run(frames, decisions, meta, warmup):
    """Compact encoding for the offline demo (vehicle id table + arrays). Evaluation window only."""
    ids, idx, out = [], {}, []
    for fr in frames:
        if fr["t"] < warmup:
            continue
        veh = []
        for v in fr["vehicles"]:
            if v["id"] not in idx:
                idx[v["id"]] = len(ids); ids.append(v["id"])
            veh.append([idx[v["id"]], v["x_m"], v["y_m"], v["heading_deg"], v["speed_mps"], TYPE_CODE.get(v["type"], 0), int(v["braking"]), v["routeId"]])
        out.append({"t": fr["t"], "v": veh, "s": fr["signals"], "n": fr["networkMetrics"], "j": fr["junctionMetrics"]})
    return {"meta": meta, "ids": ids, "frames": out, "decisions": decisions}

def build_demo_html(bundle, viewer_path, out_path):
    """Inline a gzip+base64 JSON bundle into the single-file viewer (works from file:// with no fetch)."""
    raw = json.dumps(bundle, separators=(",", ":")).encode("utf-8")
    b64 = base64.b64encode(gzip.compress(raw, 9)).decode("ascii")
    html = Path(viewer_path).read_text(encoding="utf-8")
    marker = "/*__EMBEDDED_BUNDLE__*/"
    if marker not in html:
        raise RuntimeError("viewer template has no embed marker")
    Path(out_path).write_text(html.replace(marker, f'window.__BUNDLE_GZ_B64__="{b64}";'), encoding="utf-8")
    return len(b64)
