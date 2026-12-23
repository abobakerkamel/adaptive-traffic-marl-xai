<p align="center">
  <img src="docs/images/banner.png" alt="Adaptive Traffic Signal Control with Multi-Agent RL and Explainable AI" width="100%">
</p>

# Adaptive Traffic Signal Control with Multi-Agent RL and Explainable AI

![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![SUMO](https://img.shields.io/badge/simulator-SUMO%20%2B%20TraCI-41D8EF)
![RL](https://img.shields.io/badge/RL-Q--Learning%20%C2%B7%20SARSA%20%C2%B7%20PPO-22C55E)
![XAI](https://img.shields.io/badge/XAI-rule%20%C2%B7%20counterfactual%20%C2%B7%20occlusion-F5A623)
![Tests](https://img.shields.io/badge/tests-52%20passing-22C55E)
![Platform](https://img.shields.io/badge/platform-Windows%20launchers-0078D6)

Four signalised intersections in a SUMO 2x2 network, one learning agent per junction, and a full pipeline around them: a safety layer, a paired-comparison evaluation, three explainability methods, and an interactive 2.5D control-center viewer that replays every recorded decision.

**In 30 seconds:** we trained three reinforcement-learning agents (Q-Learning, SARSA, PPO) to run four connected traffic lights in SUMO, replayed identical traffic for every controller, and compared them with fixed-time signals using paired statistics. All three cut waiting time by about 33% to 70% against the specified 30 s fixed timer in every scenario, and every decision they make can be explained and replayed in a 3D viewer.

<!-- Demo video: add the LinkedIn/YouTube link here, e.g. [Watch the 3-minute demo](https://...) -->

The project asks a question most signal-control demos skip: **when does learning actually beat a simple fixed timing, and how do we know?**

> Student project. The numbers below come from the `final` profile (config hash `93da982de3d8`) and are reproducible with the commands in this repo.

---

## Headline results

Mean stationary wait of the entered cohort, in seconds (lower is better). Every cell is the mean over 3 policy seeds x 5 held-out demand seeds.

| Scenario | Fixed-Time 30 s | Fixed-Time 15 s* | Q-Learning | SARSA | PPO |
|---|---:|---:|---:|---:|---:|
| light | 18.9 | 5.8 | 10.2 | 5.8 | 9.4 |
| balanced | 19.8 | 6.0 | 8.3 | 6.0 | 9.0 |
| rush | 20.5 | 6.8 | 8.8 | 6.8 | 9.1 |
| mixed (never trained on) | 19.6 | 6.9 | 8.5 | 6.9 | 9.4 |
| **surge** (main axis flips mid-run) | 29.6 | 35.1 | 19.8 | **14.7** | 19.9 |

\* Fixed-Time 15 s is an extra baseline we added ourselves (see below).

![Mean wait per vehicle by scenario and controller](docs/images/results_mean_wait.png)

**What this says, honestly**

1. **All 15 learner x scenario pairs beat the specified Fixed-Time baseline**, with paired 95% confidence intervals that exclude zero (reduction of 8.7 to 14.9 s).
2. **A trivial 15 s alternation equals or beats the learners in 4 of 5 scenarios.** The baseline we were given is weak, so we added a harder one rather than stop at an easy win.
3. **Learning wins clearly where demand changes.** In `surge`, every learner beats both fixed timings by 15 to 20 s, and the 95th-percentile queue drops from about 123 to 55-70 vehicles.
4. **The XAI layer explained why.** 90 of 225 learned runs reproduced the 15 s alternation exactly (SARSA in every non-surge run, 60 of 60; Q-Learning in 30 of 60; PPO never). Occlusion importance for SARSA is about 0% in `light`, `balanced` and `mixed`: its decisions do not depend on the queues. PPO spreads importance over all eight inputs.

Limits we state up front: 3 policy seeds and 5 demand seeds are small, so the ranking *between* learners in `surge` is not reliable (SARSA's policy seeds range from 9.4 to 19.1 s); the gap to the baselines is the robust finding. Replays are single runs, so they illustrate behaviour and are not statistics.

---

## How it works

```mermaid
flowchart LR
    S[SUMO via TraCI] --> L[Safety layer<br/>signal state machine]
    L --> E[Environment<br/>PettingZoo, 4 agents]
    E --> A[Agents<br/>Q-Learning / SARSA / PPO]
    A --> L
    E --> V[Evaluation<br/>paired deltas, 95% CI]
    E --> R[Replay log<br/>every decision]
    R --> X[XAI<br/>3 methods]
    R --> W[Control-center viewer]
```

- **Network:** 2x2 grid, 4 junctions, 24 directed edges, 2 lanes, straight-through connections.
- **Decisions:** every 5 s each agent picks which axis gets green. A safety layer owns minimum green (10 s), yellow (3 s) and all-red (1 s), so illegal switches cannot happen; Fixed-Time goes through the same mask.
- **Observation:** a 16-value vector per junction (queue and density per approach, current phase and target, green elapsed, minimum-green flag).
- **Reward:** the change in waiting at the junction across the decision, scaled and clipped. A small switch penalty (0.1) is used in training only.
- **Horizon:** 900 s per run with a 60 s warm-up; demand ends at 840 s.

### Controllers

| Controller | Type | Notes |
|---|---|---|
| Fixed-Time 30 s | Baseline (specified) | Conventional fixed cycle |
| Fixed-Time 15 s | Baseline (added) | Shows how much of the gain is just a shorter cycle |
| Q-Learning | Off-policy tabular TD | One Q-table per junction; the method proposed in Phase 1 |
| SARSA | On-policy tabular TD | Same state and settings as Q-Learning, different update |
| PPO | Actor-critic policy gradient | One actor and one critic per junction (lr 3e-4, clip 0.2, entropy 0.05, 10 epochs) |

A2C and MAPPO are implemented in `source/src/traffic_rl/policies/` but are not part of the reported comparison.

### Scenarios

`light` (low demand), `balanced` (even), `rush` (heavy main axis), `surge` (heavy main axis that flips at t = 420 s), and `mixed` (cars, buses, pickups, microbuses, trucks). `mixed` is evaluated only: no controller trains on it, so it tests generalisation.

### Evaluation protocol

- Training budget of 30,000 joint decisions per policy seed, 3 policy seeds (101, 102, 103), training demand seeds cycling over 1001-1099.
- Evaluation on 5 held-out demand seeds (2001-2005) that were never trained on; the same demand is replayed for every controller (275 runs in total).
- Primary metric: mean stationary wait of the entered cohort. Also reported: queue mean and p95, throughput, completion fraction.
- Checkpoints are averaged within a demand seed, then compared with paired deltas and a t-based 95% confidence interval.

### Explainability (XAI)

Every logged decision of a learned controller carries three explanations:

1. **Rule-based text:** a plain sentence built from the observed queues, phase and safety state.
2. **Counterfactual:** the smallest change of the observed queue counts (up to +/-10 halted vehicles on one approach) that flips the decision of the frozen policy.
3. **Occlusion feature importance:** each of eight observed quantities is removed in turn and the change in score margin is expressed as a share of the total.

These describe the behaviour of a frozen policy; they do not predict traffic.

---

## The control-center viewer

A single-file Canvas 2.5D isometric viewer that replays recorded runs from real data.

- Scenario selector (all five; unrecorded ones are listed as disabled)
- **Compare** two controllers side by side on identical demand, synchronised
- Views: isometric, high, low, top; time of day: day, dusk, night
- **XAI overlay** on the junction, decision-by-decision stepping, follow-a-vehicle camera
- Quality levels (low / medium / high) and zoom up to 16x

Build it from your own results with `Build_Demo.cmd`, then open it with `Start_Demo.cmd`. It is also covered by browser tests (Chromium) on synthetic fixture data.

---

## Quick start (Windows)

Requirements: Windows 10/11 (64-bit), 8 GB RAM, Python 3.11-3.13 (with "Add python.exe to PATH"), internet for the first setup.

1. `Setup_Full_Local.cmd`: creates the environment and installs PyTorch and SUMO. Every line of the final check must start with `[ OK ]`.
2. `Generate_Results.cmd` (no argument = `smoke`, a few minutes) to check the machine.
3. `Generate_Results.cmd final 6`: the full run (hours; replace 6 with CPU cores minus 2). It resumes where it stopped if interrupted.
4. `Build_Demo.cmd` then `Start_Demo.cmd` to open the viewer.
5. `Make_Report.cmd final` to produce the Phase 3 report draft from your results.
6. `Pack_Results.cmd final` and `Import_Results.cmd` to move results between machines.

The Arabic step-by-step guide is in [`STEPS.txt`](STEPS.txt) and [`START_HERE.md`](START_HERE.md).

### Command line

Run from `source/`:

```bash
python -m traffic_rl doctor
python -m traffic_rl benchmark --config configs/final.toml --resume --workers 4
python -m traffic_rl evaluate --config configs/final.toml --workdir ../data/final --algorithm ppo --scenario surge --demand-seed 2001
python -m traffic_rl build-demo --workdir ../data/final
python -m traffic_rl report --phase 3 --workdir ../data/final
python -m pytest -q tests
```

Run the tests from `source/` (`cd source && python -m pytest -q tests`).

---

## Repository layout

```
.
├── source/
│   ├── src/traffic_rl/      core package: env, signals, observation, metrics,
│   │   └── policies/        fixed, tabular (Q-Learning, SARSA), PPO, A2C, MAPPO
│   ├── configs/             smoke, phase2, final profiles (TOML)
│   ├── web/viewer.html      the 2.5D control-center viewer
│   └── tests/               unit tests and browser tests
├── docs/                    architecture, experiment protocol, presentation material
├── tools/                   PowerShell launchers
├── *.cmd                    Windows entry points (setup, generate, demo, report, pack/import)
├── STEPS.txt, START_HERE.md Arabic guides
└── data/                    results are written here (not committed)
```

Presentation material (slides and guides) is in [`docs/presentation/`](docs/presentation/).

---

## Reproducibility

- Every run records the configuration hash, seeds and demand hash.
- Demand is generated per run from a seed and saved, so every controller sees identical traffic.
- Neural checkpoints are loaded with `weights_only=True`.
- 52 automated tests cover network and demand generation, the signal state machine, observations, cohort metrics, the environment contract, the tabular learners, XAI, aggregation, the report generator, result packing and the viewer.

## Verification status

| Area | Status |
|---|---|
| Core logic, learners, XAI, aggregation, report, packing | Unit-tested (52 tests passing) |
| Viewer | Browser-tested in Chromium on synthetic fixture data; opened on real `final` data, full check of the XAI overlay and follow camera on real data still pending |
| `final` run on Windows with SUMO and PyTorch | Executed; results above |
| `Make_Report.cmd`, `Start_Full_Local.cmd`, `Stop_Local.cmd`, IDE profiles | Written, not yet verified end to end on Windows |

## Limitations and next steps

- 3 policy seeds and 5 demand seeds; the order of the learners in `surge` is not established.
- The reward (change in local waiting) is not the same quantity as the evaluation metric (cohort mean wait). Whether that explains the always-switch behaviour of the tabular learners is a hypothesis, not a finding.
- The scene is a simulation with synthetic demand, not real traffic data.
- Next: a richer state or a reward closer to the metric, more seeds, and adding A2C and MAPPO to the comparison.

## Supplementary additions

Three additions beyond the original plan are labelled as such in the report: the `surge` scenario, the training-only switch penalty, and the PPO settings (entropy 0.05, 10 epochs).

## License

MIT. See [LICENSE](LICENSE).
