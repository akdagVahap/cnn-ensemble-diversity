Setup: NVIDIA GeForce RTX 4060, PyTorch 2.11.0+cu128, batch size 256, 5 warm-up, 20 timed reps, untrained weights, run 2026-11-29T11:51:38.

**Table 3. Inference latency on the 10,000-image test set**

| | Ensemble untrained |
|---|---|
| Single model, total (ms, mean ± std) | 43.69 ± 0.17 |
| Single model, per image (ms) | 0.0044 |
| Ensemble, total (ms, mean ± std) | 129.77 ± 0.17 |
| Ensemble, per image (ms) | 0.0130 |
| Latency multiplier | 2.97× |

**Table 4. Cost-to-benefit**

| | Ensemble untrained |
|---|---|
| Accuracy gain over best member (pp) | [from Member 2] |
| Latency multiplier | 2.97× |
| Extra latency per image (ms) | 0.0086 |
