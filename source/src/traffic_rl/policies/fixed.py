from .base import Policy
from .. import JUNCTIONS
from ..signals import fixed_target

class FixedTime(Policy):
    id = "fixed_time"; score_type = "schedule"
    def __init__(self, cfg, period=None, pid="fixed_time"):
        self.cfg, self.period, self.id = cfg, period, pid
    def predict(self, jid, raw, vector, mask, t=0):
        want = fixed_target(t, JUNCTIONS.index(jid), self.cfg, self.period)
        if mask[want]:
            return {"target": want, "scores": [None, None], "scoreType": "schedule", "mode": "schedule", "scheduledTarget": want}
        legal = mask.index(True)
        return {"target": legal, "scores": [None, None], "scoreType": "schedule", "mode": "safety_mask", "scheduledTarget": want}
