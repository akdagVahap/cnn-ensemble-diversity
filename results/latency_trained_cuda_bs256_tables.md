Setup: NVIDIA GeForce RTX 4060, PyTorch 2.11.0+cu128, batch size 256, 5 warm-up, 20 timed reps, trained weights, run 2026-11-30T21:48:08.

**Table 3. Inference latency on the 10,000-image test set**

| | Ensemble A | Ensemble B |
|---|---|---|
| Single model, total (ms, mean ± std) | 45.25 ± 0.50 | 45.53 ± 0.58 |
| Single model, per image (ms) | 0.0045 | 0.0046 |
| Ensemble, total (ms, mean ± std) | 134.67 ± 0.99 | 134.92 ± 0.38 |
| Ensemble, per image (ms) | 0.0135 | 0.0135 |
| Latency multiplier | 2.98× | 2.96× |

**Table 4. Cost-to-benefit**

| | Ensemble A | Ensemble B |
|---|---|---|
| Accuracy gain over best member (pp) | [from Member 2] | [from Member 2] |
| Latency multiplier | 2.98× | 2.96× |
| Extra latency per image (ms) | 0.0089 | 0.0089 |
