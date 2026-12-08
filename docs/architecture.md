# Architecture
`network.py` (24 directed edges, 2 lanes, straight-through connections only) -> `demand.py` (Bernoulli per second per route, persisted `.rou.xml`, hashed) -> `engine.py` (`TraciEngine` for SUMO, `FakeEngine` for unit tests only) -> `env.py:TrafficCore` (warm-up with fixed schedule, 5 s simultaneous decisions, safety state machine in `signals.py`, rewards, cohort metrics in `metrics.py`, per-decision logs) -> `TrafficParallelEnv` (PettingZoo) -> `policies/*` -> `train.py` / `evaluate.py` -> `replay.py` + `xai.py` -> `api.py` / `web/viewer.html`.

Safety: policies output only a target (NS_GREEN/EW_GREEN). `JunctionSignal` owns yellow 3 s, all-red 1 s, minimum green 10 s, and the lamp strings built from verified link axes. Illegal actions raise `SignalError`; Fixed-Time goes through the same mask (safety-delayed changes are logged as scheduled vs applied).

Checkpoints: tabular = JSON; neural = tensors loaded with `weights_only=True` (never untrusted pickle). Dependencies: `source/requirements.txt` (a pinned `requirements.lock` must be produced on a networked machine).
