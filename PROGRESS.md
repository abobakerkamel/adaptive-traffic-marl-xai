# PROGRESS
Gate A (environment): code written; SUMO/netconvert unavailable in authoring sandbox -> NOT run.
Gate B (policies): interface + tabular tested; PyTorch policies written, NOT run.
Gate C (data/XAI): XAI unit-tested; real frame/decision schema produced only by TraciEngine (NOT run); fixture used for UI.
Gate D (viewer): done, Chromium-tested on fixture.
Gate E/F (benchmarks): need `Generate_Results.cmd phase2|final` on a machine with SUMO+PyTorch.
Gate G (handoff): ZIP built; Windows launchers NOT tested on Windows.
Next failing task: first real `doctor` + `Generate_Results.cmd smoke` run.
