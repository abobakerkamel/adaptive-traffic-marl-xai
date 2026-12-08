"""2x2 SUMO network generator (metric coordinates, straight-through connections only)."""
import hashlib, json, os, shutil, subprocess
from pathlib import Path

JUNCTIONS = {"J_NW": (0, 220), "J_NE": (220, 220), "J_SW": (0, 0), "J_SE": (220, 0)}
BOUNDARY = {"BW_T": (-150, 220), "BW_B": (-150, 0), "BE_T": (370, 220), "BE_B": (370, 0),
            "BN_L": (0, 370), "BN_R": (220, 370), "BS_L": (0, -150), "BS_R": (220, -150)}
LINKS = [("BW_T", "J_NW"), ("J_NW", "J_NE"), ("J_NE", "BE_T"),
         ("BW_B", "J_SW"), ("J_SW", "J_SE"), ("J_SE", "BE_B"),
         ("BN_L", "J_NW"), ("J_NW", "J_SW"), ("J_SW", "BS_L"),
         ("BN_R", "J_NE"), ("J_NE", "J_SE"), ("J_SE", "BS_R")]
ROUTES = [  # id, axis, node path (eastbound/westbound rows, northbound/southbound columns)
    ("EB_T", "EW", ["BW_T", "J_NW", "J_NE", "BE_T"]), ("WB_T", "EW", ["BE_T", "J_NE", "J_NW", "BW_T"]),
    ("EB_B", "EW", ["BW_B", "J_SW", "J_SE", "BE_B"]), ("WB_B", "EW", ["BE_B", "J_SE", "J_SW", "BW_B"]),
    ("SB_L", "NS", ["BN_L", "J_NW", "J_SW", "BS_L"]), ("NB_L", "NS", ["BS_L", "J_SW", "J_NW", "BN_L"]),
    ("SB_R", "NS", ["BN_R", "J_NE", "J_SE", "BS_R"]), ("NB_R", "NS", ["BS_R", "J_SE", "J_NE", "BN_R"]),
]

def coords(n):
    return JUNCTIONS.get(n) or BOUNDARY[n]

def edge_id(a, b):
    return f"{a}__{b}"

def build_meta(cfg):
    lanes = cfg["sim"]["lanes"]
    edges, approaches = {}, {j: {} for j in JUNCTIONS}
    for a, b in LINKS:
        for fa, fb in ((a, b), (b, a)):
            (x0, y0), (x1, y1) = coords(fa), coords(fb)
            eid = edge_id(fa, fb)
            heading = {(1, 0): "E", (-1, 0): "W", (0, 1): "N", (0, -1): "S"}[
                ((x1 > x0) - (x1 < x0), (y1 > y0) - (y1 < y0))]
            edges[eid] = {"from": fa, "to": fb, "p0": [x0, y0], "p1": [x1, y1], "heading": heading,
                          "length": abs(x1 - x0) + abs(y1 - y0), "lanes": lanes}
            if fb in JUNCTIONS:  # approach side = where traffic comes from (opposite of travel heading)
                side = {"E": "W", "W": "E", "N": "S", "S": "N"}[heading]
                approaches[fb][side] = eid
    routes = {rid: {"axis": axis, "edges": [edge_id(p[i], p[i + 1]) for i in range(len(p) - 1)], "nodes": p}
              for rid, axis, p in ROUTES}
    return {"junctions": {j: list(c) for j, c in JUNCTIONS.items()}, "edges": edges,
            "approaches": approaches, "routes": routes, "laneWidth": cfg["sim"]["lane_width"]}

def write_sources(cfg, outdir):
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    meta = build_meta(cfg)
    nod = ['<nodes>']
    for j, (x, y) in JUNCTIONS.items():
        nod.append(f'  <node id="{j}" x="{x}" y="{y}" type="traffic_light" tl="{j}"/>')
    for b, (x, y) in BOUNDARY.items():
        nod.append(f'  <node id="{b}" x="{x}" y="{y}" type="priority"/>')
    nod.append('</nodes>')
    edg = ['<edges>']
    for eid, e in meta["edges"].items():
        edg.append(f'  <edge id="{eid}" from="{e["from"]}" to="{e["to"]}" numLanes="{e["lanes"]}" '
                   f'speed="{cfg["sim"]["speed_limit"]}" width="{cfg["sim"]["lane_width"]}"/>')
    edg.append('</edges>')
    con = ['<connections>']
    for j in JUNCTIONS:
        for side, ein in meta["approaches"][j].items():
            e = meta["edges"][ein]
            eout = next(k for k, v in meta["edges"].items() if v["from"] == j and v["heading"] == e["heading"])
            for ln in range(e["lanes"]):
                con.append(f'  <connection from="{ein}" to="{eout}" fromLane="{ln}" toLane="{ln}"/>')
    con.append('</connections>')
    for name, lines in (("net.nod.xml", nod), ("net.edg.xml", edg), ("net.con.xml", con)):
        (out / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    h = hashlib.sha256()
    for name in ("net.nod.xml", "net.edg.xml", "net.con.xml"):
        h.update((out / name).read_bytes())
    return meta, h.hexdigest()[:12]

def find_sumo_tool(name):
    home = os.environ.get("SUMO_HOME")
    here = Path(__file__).resolve().parents[3] / "runtime" / "sumo" / "bin"
    for cand in ([here / (name + ".exe"), here / name] + ([Path(home) / "bin" / name] if home else [])):
        if cand.exists():
            return str(cand)
    try:  # pip wheel "eclipse-sumo" ships the binaries
        import sumo
        cand = Path(sumo.SUMO_HOME) / "bin" / (name + (".exe" if os.name == "nt" else ""))
        if cand.exists():
            return str(cand)
    except Exception:
        pass
    return shutil.which(name)

def build_network(cfg, outdir):
    """Generate XML sources and run netconvert. Raises RuntimeError if netconvert is missing."""
    meta, nhash = write_sources(cfg, outdir)
    out = Path(outdir)
    tool = find_sumo_tool("netconvert")
    if not tool:
        raise RuntimeError("netconvert not found. Install Eclipse SUMO, set SUMO_HOME or put it in runtime/sumo.")
    net = out / "net.net.xml"
    cmd = [tool, "-n", str(out / "net.nod.xml"), "-e", str(out / "net.edg.xml"), "-x", str(out / "net.con.xml"),
           "-o", str(net), "--no-turnarounds", "true", "--offset.disable-normalization", "true"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not net.exists():
        raise RuntimeError("netconvert failed: " + r.stderr[-800:])
    return {"net": str(net), "meta": meta, "mapId": nhash}

def export_map(meta, map_id):
    """Viewer map: lane centre lines in metric coordinates (generator geometry == SUMO net, normalization disabled)."""
    w = meta["laneWidth"]; lanes = []
    for eid, e in meta["edges"].items():
        (x0, y0), (x1, y1) = e["p0"], e["p1"]
        dx, dy = (x1 > x0) - (x1 < x0), (y1 > y0) - (y1 < y0)
        nx, ny = dy, -dx  # right-hand normal
        for k in range(e["lanes"]):
            off = (k + 0.5) * w
            lanes.append({"id": f"{eid}_{k}", "edge": eid, "shape": [[x0 + nx * off, y0 + ny * off], [x1 + nx * off, y1 + ny * off]]})
    xs = [p for e in meta["edges"].values() for p in (e["p0"][0], e["p1"][0])]
    ys = [p for e in meta["edges"].values() for p in (e["p0"][1], e["p1"][1])]
    return {"schemaVersion": 1, "mapId": map_id, "bounds": [min(xs), min(ys), max(xs), max(ys)], "laneWidth": w,
            "junctions": meta["junctions"], "lanes": lanes, "approaches": meta["approaches"],
            "edges": {k: {"p0": v["p0"], "p1": v["p1"], "heading": v["heading"]} for k, v in meta["edges"].items()}}
