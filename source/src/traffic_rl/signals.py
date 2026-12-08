"""Per-junction signal state machine. Policies only choose a target (0=NS_GREEN, 1=EW_GREEN);
this module owns yellow / all-red / minimum-green and writes the lamp strings."""
AXES = ("NS", "EW")

class SignalError(RuntimeError):
    pass

def link_axes_from_lanes(controlled_links, lane_heading):
    """controlled_links: list (per link index) of (incoming_lane_id, ...). lane_heading: lane/edge id -> E/W/N/S."""
    axes = []
    for i, grp in enumerate(controlled_links):
        if not grp:
            raise SignalError(f"link index {i} has no connection")
        inlane = grp[0][0]
        edge = inlane.rsplit("_", 1)[0]
        h = lane_heading[edge]
        axes.append("EW" if h in ("E", "W") else "NS")
    if set(axes) != {"NS", "EW"}:
        raise SignalError(f"junction does not control both axes: {axes}")
    return axes

class JunctionSignal:
    def __init__(self, jid, axes, yellow=3, all_red=1, min_green=10, initial="NS"):
        self.jid, self.axes = jid, list(axes)
        self.yellow, self.all_red, self.min_green = yellow, all_red, min_green
        self.stable = initial          # axis currently (or about to be) green
        self.phase = initial           # NS | EW | YELLOW | ALL_RED
        self.pending = None
        self.phase_t0 = 0              # onset of current phase
        self.green_t0 = 0              # onset of current stable green
        self.old = None                # axis that was green before a transition
        self.changes = 0               # number of green->yellow transitions started

    # ---- time progression: call once per simulated second BEFORE the step that begins at time t
    def update(self, t):
        if self.phase == "YELLOW" and t - self.phase_t0 >= self.yellow:
            self.phase, self.phase_t0 = "ALL_RED", t
        if self.phase == "ALL_RED" and t - self.phase_t0 >= self.all_red:
            self.stable, self.phase, self.phase_t0, self.green_t0 = self.pending, self.pending, t, t
            self.pending, self.old = None, None

    def in_transition(self):
        return self.phase in ("YELLOW", "ALL_RED")

    def green_elapsed(self, t):
        return 0 if self.in_transition() else t - self.green_t0

    def min_green_served(self, t):
        return (not self.in_transition()) and self.green_elapsed(t) >= self.min_green

    def mask(self, t):
        """Legal targets [NS, EW]. Lock => only current/pending target."""
        if self.in_transition():
            m = [False, False]; m[AXES.index(self.pending)] = True; return m
        if self.min_green_served(t):
            return [True, True]
        m = [False, False]; m[AXES.index(self.stable)] = True; return m

    def request(self, target_idx, t):
        """Apply a policy/schedule target. Returns applied target index (may differ from request)."""
        m = self.mask(t)
        if not m[target_idx]:
            raise SignalError(f"{self.jid}: illegal target {target_idx} at t={t}, mask={m}")
        tgt = AXES[target_idx]
        if not self.in_transition() and tgt != self.stable:
            self.old, self.pending = self.stable, tgt
            self.phase, self.phase_t0 = "YELLOW", t
            self.changes += 1
        return AXES.index(self.pending if self.in_transition() else self.stable)

    def applied_target(self):
        return AXES.index(self.pending if self.in_transition() else self.stable)

    def state_string(self):
        if self.phase in ("NS", "EW"):
            return "".join("G" if a == self.phase else "r" for a in self.axes)
        if self.phase == "YELLOW":
            return "".join("y" if a == self.old else "r" for a in self.axes)
        return "r" * len(self.axes)

    def lamps(self):
        """Per-axis colour for the viewer: {'NS': 'G'|'y'|'r', 'EW': ...}"""
        s = self.state_string()
        out = {}
        for a in AXES:
            out[a] = s[self.axes.index(a)]
        return out

def fixed_target(t, idx, cfg, period=None):
    f = cfg["fixed"]
    return int((t + f["offsets"][idx]) // (period or f["period"])) % 2
