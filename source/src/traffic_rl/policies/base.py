"""Common policy interface. predict() = deterministic evaluation, sample() = training behaviour.
Both return {target, scores[2] (null where blocked), scoreType, mode}."""
import json, os, tempfile

class Policy:
    id = "base"
    trainable = False
    score_type = None
    def predict(self, jid, raw, vector, mask, t=0): raise NotImplementedError
    def sample(self, jid, raw, vector, mask, t=0): return self.predict(jid, raw, vector, mask, t)
    def save(self, path, meta=None): pass
    def load(self, path): pass

def choose_greedy(scores, mask, current):
    """Highest legal score; ties -> current target, then lower index. Returns (target, mode)."""
    legal = [i for i in (0, 1) if mask[i]]
    if not legal:
        raise RuntimeError("no legal action (empty mask)")
    if len(legal) == 1:
        return legal[0], "safety_mask"
    best = max(scores[i] for i in legal)
    tied = [i for i in legal if scores[i] == best]
    if len(tied) == 1:
        return tied[0], "greedy"
    return (current if current in tied else min(tied)), "greedy"

def atomic_write_json(path, obj):
    d = os.path.dirname(os.path.abspath(path)); os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    os.replace(tmp, path)
