"""Three XAI methods on recorded decisions: (1) rule-based explanation, (2) counterfactual policy query on a FROZEN policy,
(3) feature importance by occlusion (which observed quantity moves the policy score the most)."""
import copy
from .observation import SIDES, vector as obs_vector

TARGET = ["NS_GREEN", "EW_GREEN"]
SCORE_WORD = {"q_value": "Q-value", "policy_probability": "policy probability", "schedule": "schedule"}

def _axis_queues(raw):
    a = raw["approaches"]
    return {"NS": a["N"]["halting"] + a["S"]["halting"], "EW": a["E"]["halting"] + a["W"]["halting"]}

def lock_reason(rec):
    raw = rec["obsRaw"]
    if raw["phase"] in ("YELLOW", "ALL_RED"):
        return f"signal is in {raw['phase']} handover; target is fixed to {TARGET[raw['target']]}"
    if not raw["minGreenServed"]:
        return f"minimum green not served ({raw['greenElapsed']:.0f}s of 10s)"
    return None

def rule_explanation(rec, cfg=None):
    """Structured facts + text built only from the logged decision. Rule order: schedule, only-safe action, exploration/sampling, deterministic."""
    raw, mode, tgt = rec["obsRaw"], rec["decisionMode"], rec["selectedTarget"]
    q = _axis_queues(raw)
    facts = {"queuesHalted": q, "selectedTarget": TARGET[tgt], "mask": rec["mask"], "actualPhase": raw["phase"],
             "scoreType": rec["scoreType"], "scores": rec["scores"], "decisionMode": mode, "t": rec["t"]}
    ctx = f"At t={rec['t']}s NS had {q['NS']} halted vehicles and EW had {q['EW']}."
    if mode == "schedule" or str(rec["controller"]).startswith("fixed_time"):
        sched = rec.get("scheduledTarget", tgt)
        if mode == "safety_mask" and sched != tgt:
            text = f"Fixed schedule asked for {TARGET[sched]} but the safety state machine kept {TARGET[tgt]} ({lock_reason(rec)}). No learned score. {ctx}"
        else:
            text = f"Fixed-time rule floor((t+offset)/30) mod 2 selected {TARGET[tgt]}. No learned score is involved. {ctx}"
        rule = "fixed_schedule"
    elif mode == "safety_mask":
        text = f"{TARGET[tgt]} was the only legal action: {lock_reason(rec) or 'no alternative was legal'}. Scores are not used. {ctx}"
        rule = "only_safe_action"
    elif mode == "exploration":
        text = f"{TARGET[tgt]} was chosen by random exploration (epsilon-greedy), not by the greedy score. {ctx}"
        rule = "exploration"
    elif mode == "sampled":
        s = rec["scores"][tgt]
        text = f"{TARGET[tgt]} was sampled from the policy distribution (probability {s:.2f} among legal actions). {ctx}"
        rule = "sampled"
    else:
        s = rec["scores"][tgt]; word = SCORE_WORD.get(rec["scoreType"], "score")
        other = [x for i, x in enumerate(rec["scores"]) if i != tgt and x is not None]
        text = f"{TARGET[tgt]} was selected with {word} {s:.2f} among legal actions" + (f" (other legal action: {other[0]:.2f})." if other else ".") + f" {ctx}"
        bigger = max(q, key=q.get)
        if q["NS"] != q["EW"] and TARGET[tgt][:2] != bigger:
            text += f" The axis with the larger queue ({bigger}) was not chosen; scores rank actions and do not by themselves show why."
        rule = "greedy_choice"
    return {"rule": rule, "text": text, "facts": facts}

def _modified(raw, side, new_halt):
    r = copy.deepcopy(raw)
    a = r["approaches"][side]
    a["halting"] = int(new_halt)
    a["count"] = max(a["count"], int(new_halt))   # halting vehicles are vehicles
    return r

def counterfactual(policy, rec, max_delta=10):
    """Search single-approach halting-count changes (|delta| ascending; N,E,S,W; lower count first) for a flip of the greedy choice."""
    base = {"available": False, "flipFound": False, "reason": None, "feature": None, "before": None, "after": None,
            "originalTarget": None, "alternativeTarget": None, "scoreBefore": None, "scoreAfter": None, "trainingSupport": None,
            "actualTarget": TARGET[rec["selectedTarget"]]}
    if str(rec["controller"]).startswith("fixed_time") or str(getattr(policy, "id", "")).startswith("fixed_time"):
        base["reason"] = "Fixed-Time has no queue-dependent policy to query."; return base
    mask, raw = rec["mask"], rec["obsRaw"]
    if sum(mask) == 1:
        base["reason"] = "Only one legal action; a counterfactual cannot change the choice."; return base
    vec0 = obs_vector(raw)
    p0 = policy.predict(rec["junctionId"], raw, vec0, mask, rec["t"])
    orig = p0["target"]
    base.update(available=True, originalTarget=TARGET[orig], scoreBefore=p0["scores"][orig])
    total = sum(raw["approaches"][s]["count"] for s in SIDES)
    for d in range(1, max_delta + 1):
        for side in SIDES:
            cur = raw["approaches"][side]["halting"]; cap = raw["approaches"][side]["capacity"]
            for new in (cur - d, cur + d):
                if new < 0 or new > cap or new > max(total, cur):
                    continue
                r2 = _modified(raw, side, new); v2 = obs_vector(r2)
                p = policy.predict(rec["junctionId"], r2, v2, mask, rec["t"])
                if p["target"] != orig:
                    sup = policy.supports(rec["junctionId"], r2) if hasattr(policy, "Q") else policy.supports(rec["junctionId"], v2, mask)
                    base.update(flipFound=True, feature=f"halting_count_{side}", before=cur, after=new,
                                alternativeTarget=TARGET[p["target"]], scoreAfter=p["scores"][p["target"]], trainingSupport=bool(sup),
                                reason=None if sup else "Flip found but the altered state is outside observed training support (heuristic).")
                    return base
    base["reason"] = f"No flip found within +/-{max_delta} halted vehicles on any single approach."
    return base


IMPORTANCE_FEATURES = [f"halting_{s}" for s in SIDES] + [f"vehicles_{s}" for s in SIDES]

def _occluded(raw, feature):
    """Remove one quantity: halting_X -> 0 halted vehicles on approach X; vehicles_X -> only the halted vehicles remain (moving ones removed)."""
    r = copy.deepcopy(raw); kind, side = feature.split("_"); a = r["approaches"][side]
    if kind == "halting":
        a["halting"] = 0
    else:
        a["count"] = a["halting"]
    return r

def feature_importance(policy, rec):
    """Occlusion importance on a FROZEN policy: for each of 8 observed quantities (halted / all vehicles per approach) remove it, re-query the
    policy and measure the change of the score margin (selected action minus the other legal action). share = |change| / sum |change|.
    Local and model-agnostic (tabular and neural); it explains the policy's reaction to the inputs, not the cause of congestion."""
    base = {"available": False, "reason": None, "features": None, "top": None, "margin": None, "anyFlip": None, "totalChange": None}
    if str(rec["controller"]).startswith("fixed_time") or str(getattr(policy, "id", "")).startswith("fixed_time"):
        base["reason"] = "Fixed-Time has no queue-dependent policy to query."; return base
    mask, raw = rec["mask"], rec["obsRaw"]
    if sum(mask) != 2:
        base["reason"] = "Only one legal action; no score margin to explain."; return base
    def margin(r):
        p = policy.predict(rec["junctionId"], r, obs_vector(r), mask, rec["t"])
        return p["scores"][0] - p["scores"][1], p["target"]
    m0, t0 = margin(raw)
    sign = 1.0 if t0 == 0 else -1.0
    rows = []
    for f in IMPORTANCE_FEATURES:
        m, t = margin(_occluded(raw, f))
        rows.append({"feature": f, "change": round(sign * (m - m0), 5), "flips": t != t0})
    tot = sum(abs(r["change"]) for r in rows)
    for r in rows:
        r["share"] = round(abs(r["change"]) / tot, 5) if tot > 1e-12 else 0.0
    base.update(available=True, features=rows, margin=round(sign * m0, 5), totalChange=round(tot, 5), anyFlip=any(r["flips"] for r in rows),
                top=max(rows, key=lambda r: r["share"])["feature"] if tot > 1e-12 else None,
                reason=None if tot > 1e-12 else "No single observed quantity changes the policy scores: the decision does not depend on queue counts.")
    return base
