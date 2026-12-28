# Flow Operator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `flow(w0, t)` for LETd water, learned from solver runs, that agrees with the solver and with itself over split jumps.

**Architecture:** `experiments/flow/` with `data.py` (runs), `model.py` (`FlowJump`, on the power-law network's layers), `train.py` (single and double jumps, Muon, averaged weights), `score.py` (errors, semigroup, speed, verdict).

**Spec:** `docs/superpowers/specs/2026-12-28-flow-operator-design.md`

## Global Constraints

- Work on `main`; push only when asked; no weights or data in git. Lambda at most $20, watchdog first, terminate and confirm.
- Black-box tests, plain scripts. The test split is scored only for a chosen design.

## Tasks

- [x] **1 Data.** `data.run(seed, times) -> (len(times), N, N)`; `data.build(split, count, out_dir, workers)`; `data.load(split, out_dir) -> (frames, times)`, frames kept as 16-bit whole numbers, `data.unpack`. Tests: a run is the solver's; packing is within 1e-5; splits share no start.
- [x] **2 Model.** `FlowJump.fresh(width, N, seed)`, `flow(w0, t)`, `.raw`, `.save`, `.load`; t in seconds. Tests: exact start, water, even and dry sheets, flips, refusals, save and load.
- [x] **3 Training.** `train(name, data_dir, hours, steps, width, batch, lr, split_weight, device, init, seed)`. Test: a tiny run lowers the error.
- [x] **4 Scoring.** `score(flow, split)`, `semigroup(flow, split)`, `speed(flow)`, `verdict`. Tests: the solver itself passes, doing nothing fails.
- [x] **5 On Lambda.** Build the data there; 10-minute trials (loss, width, split weight, option 2); long run; copy back; terminate.
- [ ] **6 Report.** Score the test split; `RESULTS.md`; review; report to the user.
