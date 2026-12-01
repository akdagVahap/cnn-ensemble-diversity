**Table 1. Test accuracy (%)**

| Model | Ensemble A (seeds) | Ensemble B (bootstrap) |
|---|---|---|
| Model 1 (A1 / B1) | 91.97 | 90.59 |
| Model 2 (A2 / B2) | 91.85 | 90.76 |
| Model 3 (A3 / B3) | 91.46 | 91.52 |
| Model mean ± std | 91.76 ± 0.27 | 90.96 ± 0.50 |
| **Ensemble** | **93.10** | **92.11** |
| Gain over best member (pp) | +1.13 | +0.59 |
| Gain over mean member (pp) | +1.34 | +1.15 |

**Table 2. Diversity metrics (% of test set)**

| Metric | Ensemble A | Ensemble B |
|---|---|---|
| Pairwise disagreement (M1–M2 / M1–M3 / M2–M3) | 6.74 / 6.86 / 7.22 | 7.83 / 7.47 / 6.78 |
| Mean pairwise disagreement | 6.94 | 7.36 |
| All 3 agree / exactly 2 agree / all differ | 89.91 / 9.45 / 0.64 | 89.27 / 10.11 / 0.62 |
| All 3 wrong | 4.05 | 4.54 |
| At least one right | 95.95 | 95.46 |
| Corrected by ensemble | 6.40 (640) | 6.46 (646) |
| Broken by ensemble | 2.85 (285) | 3.37 (337) |
| Net effect (corrected − broken) | +3.55 (+355) | +3.09 (+309) |
