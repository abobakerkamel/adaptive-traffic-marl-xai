from .base import Policy, atomic_write_json, choose_greedy
def make_policy(algorithm, cfg, seed=0):
    if algorithm == "fixed_time":
        from .fixed import FixedTime; return FixedTime(cfg)
    if algorithm == "fixed_time_15":   # SUPPLEMENTARY baseline (not one of the six controllers): same schedule, 15 s phases
        from .fixed import FixedTime; return FixedTime(cfg, 15, "fixed_time_15")
    if algorithm in ("q_learning", "sarsa"):
        from .tabular import Tabular; return Tabular(algorithm, cfg, seed)
    if algorithm == "a2c":
        from .a2c import A2C; return A2C(cfg, seed)
    if algorithm == "ppo":
        from .ppo import PPO; return PPO(cfg, seed)
    if algorithm == "mappo":
        from .mappo import MAPPO; return MAPPO(cfg, seed)
    raise ValueError(f"unknown algorithm {algorithm!r}")
