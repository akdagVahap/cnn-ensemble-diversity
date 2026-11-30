# Project Roadmap

> **This file shows where the project stands.** Each member ticks their own tasks (`[ ]` → `[x]`) and updates the Status Board.
> Scope is defined in [SPEC.md](SPEC.md). Every task here maps to a section of it, so if something isn't in the spec, it doesn't go here either.

---

## Status Board

| Milestone | Owner | Target week | Status |
|---|---|---|---|
| M0 Kickoff and spec freeze | All | Week 1 | ⬜ Not started |
| M1 Pipeline and model ready | Member 1 | Week 1 | ✅ Done |
| M2 All 6 models trained, outputs saved | Member 1 | Week 2 | ✅ Done |
| M3 Accuracy and diversity results (RQ1, RQ2) | Member 2 | Week 3 | ⬜ Not started |
| M4 Latency and cost-benefit results (RQ3) | Member 3 | Week 3 | 🟨 In progress (final timing done; verdict waits for Member 2) |
| M5 Report and presentation done | All (lead: Member 3) | Week 4 | ⬜ Not started |

Status values: ⬜ Not started · 🟨 In progress · 🟥 Blocked · ✅ Done

---

## Who owns what

| Member | Role | Answers | Writes in report |
|---|---|---|---|
| **Member 1** | Models and training | (supplies everyone's inputs) | Dataset and Method |
| **Member 2** | Accuracy and diversity analysis | RQ1, RQ2 | Results RQ1, Results RQ2 |
| **Member 3** | Efficiency and integration | RQ3 | Results RQ3, Introduction, Discussion, Conclusion, final assembly |

**Dependency:** Members 2 and 3 need Member 1's outputs, but they don't have to wait for them. Once the interface contract is fixed (SPEC 8.1), they build their analysis against placeholder or early-checkpoint outputs and only re-run it when the final outputs arrive.

---

## M0 Kickoff (all together, Week 1)

- [ ] Everyone reads SPEC.md
- [ ] Lock decisions D1–D8 (SPEC Section 9), filling in the "Final" column
- [ ] Agree on the interface contract (SPEC 8.1)
- [ ] Set up the shared repo and storage (D8)
- [ ] All three sign the v1.0 freeze in the SPEC Change Log

---

## Member 1: Models and training

**M1 Pipeline and model ready (Week 1)**
- [x] T1.1 Load Fashion-MNIST with the official 60k/10k split and shared normalization (SPEC 3)
- [x] T1.2 Implement bootstrap sampling: 60k images drawn with replacement, seeded (SPEC 5, D3)
- [x] T1.3 Implement the CNN exactly as decided in D4 (SPEC 4)
- [x] T1.4 Implement the fixed training recipe from D5, read from the shared config
- [x] T1.5 Quick training run to confirm it learns; send early sample outputs to Members 2 and 3

**M2 All models trained (Week 2)**
- [x] T1.6 Train Ensemble A: A1, A2, A3 on the full training set with seeds from D2
- [x] T1.7 Train Ensemble B: B1, B2, B3 on bootstrap samples with seeds from D3
- [x] T1.8 Save the 6 checkpoints
- [x] T1.9 Save the test-set softmax outputs and labels in the agreed format (SPEC 8.1)
- [x] T1.10 Record training curves and the exact settings used

**Report (Week 4)**
- [x] T1.11 Write Dataset and Method: data, architecture, recipe, both diversity strategies, probability averaging

**Handoff requirements (Colab setup, D6/D8):** these let Members 2 and 3 use the outputs without changes
- [x] Put the CNN class in **one shared file** (`model.py` in the repo). The Colab notebook and Member 3's benchmark both import it, so the checkpoints always load.
- [x] Mount the shared Google Drive in Colab and save **straight to Drive**, because Colab erases its files when a session ends.
- [x] Save checkpoints as `state_dict` files named `A1.pt` … `B3.pt`.
- [x] Save softmax outputs and labels exactly as named in SPEC 8.1.
- [x] Save each bootstrap sample's indices (`bootstrap_idx_B1.npy` …), so Ensemble B can be reproduced.
- [x] Record the Colab GPU type and the PyTorch version, for the Method section.
- [x] Tell Members 2 and 3 when the files are on Drive, and update the Status Board.

---

## Member 2: Accuracy and diversity (RQ1, RQ2)

**Prep (Weeks 1–2, using placeholder outputs)**
- [ ] T2.1 Build the probability averaging and ensemble prediction step (SPEC 5)
- [ ] T2.2 Build the accuracy metrics from SPEC 6.1
- [ ] T2.3 Build the disagreement metrics from SPEC 6.2: pairwise rates, agreement breakdown
- [ ] T2.4 Build the error metrics from SPEC 6.2: error overlap, corrected/broken cases, net effect

**M3 Results (Week 3, using the final outputs)**
- [ ] T2.5 RQ1 table: all 6 model accuracies, member mean ± std, both ensemble accuracies, both gains
- [ ] T2.6 RQ2 table: disagreement and error-overlap metrics for both ensembles
- [ ] T2.7 Figures: disagreement vs. gain comparison for A vs. B; corrected vs. broken counts
- [ ] T2.8 *(Optional)* Confusion matrix for one member and for the ensemble

**Report (Week 4)**
- [ ] T2.9 Write Results RQ1 and Results RQ2, interpreting the numbers, not just listing them

---

## Member 3: Efficiency and integration (RQ3)

**Prep (Weeks 1–2, using any checkpoint)**
- [x] T3.1 Write down the timing protocol (SPEC 6.3): warm-up, ≥10 repetitions, fixed batch size from D7, fixed machine from D6 → `docs/timing_protocol.md`
- [x] T3.2 Build the single-model timing benchmark → `benchmark/benchmark_latency.py`
- [x] T3.3 Build the sequential ensemble timing benchmark (3 passes + averaging) → same script. Preliminary run with untrained weights on the RTX 4060: single 43.7 ms, ensemble 129.8 ms, **2.97×** (`results/latency_untrained_cuda_bs256.json`)
- [x] T3.6/T3.7 prep: table generator → `benchmark/make_rq3_tables.py` (fills Tables 3 and 4 from the latency JSON plus Member 2's gains)
- [x] T3.4 Set up the report skeleton with all sections from SPEC 8 → `report/report_draft.md` (Introduction drafted)

> Note: the benchmark imports the shared `CNN` from `model.py`. Final run on the trained checkpoints done 2026-11-30 (`results/latency_trained_cuda_bs256.json`): A 2.98×, B 2.96×.

**M4 Results (Week 3, using the final checkpoints)**
- [x] T3.5 Run both benchmarks for Ensemble A and Ensemble B
- [x] T3.6 RQ3 table: latency (total and per image), mean ± std, latency multiplier
- [ ] T3.7 Cost-to-benefit table: accuracy gain (from Member 2) vs. latency multiplier, plus a written verdict

**Report and presentation (Week 4)**
- [ ] T3.8 Write Results RQ3, Introduction, Discussion and Conclusion
- [ ] T3.9 Merge all sections; make sure the wording and figure style are consistent
- [ ] T3.10 Build the presentation slides

---

## M5 Final review (all, end of Week 4)

- [ ] Every number in the report matches the saved outputs
- [ ] Every RQ1–RQ3 has a clear answer in the Conclusion
- [ ] Nothing in the report is outside SPEC.md
- [ ] Code runs from the shared config, and the hardware used for timing is stated
- [ ] Submitted

---

## Blockers and notes

| Date | Who | Blocker or note | Resolved? |
|---|---|---|---|
| | | | |
