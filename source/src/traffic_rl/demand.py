"""Deterministic demand: Bernoulli departures per second per inbound route."""
import hashlib, json
import numpy as np

def route_rates(cfg, scenario, seed, routes, t=0):
    v = cfg["traffic"]["vph"]
    rates = {}
    if scenario in ("light", "balanced"):
        for rid in routes:
            rates[rid] = v[scenario]
    elif scenario == "rush":
        major = "EW" if seed % 2 == 0 else "NS"   # invert major axis by seed parity
        for rid, r in routes.items():
            rates[rid] = v["rush_major"] if r["axis"] == major else v["rush_minor"]
    elif scenario == "mixed":
        for rid in routes:
            rates[rid] = v["mixed"]
    elif scenario == "surge":
        # heavy, asymmetric demand whose major axis flips at mid-demand: a fixed cycle cannot serve both halves
        major = "EW" if seed % 2 == 0 else "NS"
        if t >= int(cfg["sim"]["depart_end"]) // 2:
            major = "NS" if major == "EW" else "EW"
        for rid, r in routes.items():
            rates[rid] = v["surge_major"] if r["axis"] == major else v["surge_minor"]
    else:
        raise ValueError(f"unknown scenario {scenario!r}")
    return rates

def generate(cfg, scenario, seed, meta):
    """Return sorted list of dicts {id, depart, route, vtype, lane}."""
    rng = np.random.default_rng([seed, abs(hash_str(scenario)) % (2 ** 31)])
    routes = meta["routes"]
    rates = route_rates(cfg, scenario, seed, routes)
    end = int(cfg["sim"]["depart_end"])
    half = end // 2
    rates2 = route_rates(cfg, scenario, seed, routes, t=half) if scenario == "surge" else rates
    bus = cfg["traffic"]["bus_frac"]
    out = []
    for t in range(end):
        cur = rates2 if t >= half else rates
        for rid in sorted(routes):  # fixed order => deterministic
            p = cur[rid] / 3600.0
            if rng.random() < p:
                r = rng.random()
                if scenario == "mixed":
                    acc, vt = 0.0, "car"
                    for name, fr in cfg["traffic"]["mix"].items():
                        acc += fr
                        if r < acc:
                            vt = name; break
                else:
                    vt = "bus" if r < bus else "car"
                lane = int(rng.integers(0, 2))
                out.append({"depart": t, "route": rid, "vtype": vt, "lane": lane})
    out.sort(key=lambda d: (d["depart"], d["route"], d["lane"]))
    for n, d in enumerate(out):
        d["id"] = f"{scenario[:1]}{seed}_{n:05d}"
    return out

def hash_str(s):
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)

def write_rou(cfg, vehicles, meta, path):
    vt = cfg["traffic"]["vtypes"]
    L = ['<routes>']
    for name, p in vt.items():
        vc = p.get("vClass", "bus" if name == "bus" else "passenger")
        wd = f' width="{p["width"]}"' if "width" in p else ""
        L.append(f'  <vType id="{name}" vClass="{vc}" length="{p["length"]}"{wd} '
                 f'accel="{p["accel"]}" decel="{p["decel"]}" maxSpeed="{p["maxSpeed"]}" sigma="0"/>')
    for rid, r in meta["routes"].items():
        L.append(f'  <route id="{rid}" edges="{" ".join(r["edges"])}"/>')
    for v in vehicles:
        L.append(f'  <vehicle id="{v["id"]}" type="{v["vtype"]}" route="{v["route"]}" depart="{v["depart"]}" '
                 f'departLane="{v["lane"]}" departSpeed="max"/>')
    L.append('</routes>')
    text = "\n".join(L) + "\n"
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return hashlib.sha256(text.encode()).hexdigest()[:16]

def demand_hash(vehicles):
    return hashlib.sha256(json.dumps(vehicles, sort_keys=True).encode()).hexdigest()[:16]
