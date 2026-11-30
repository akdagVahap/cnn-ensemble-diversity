# Timing Protocol (SPEC 6.3 · ROADMAP T3.1)

**Owner:** Member 3. This protocol applies to every latency number in the report.

## What is measured

| Measurement | What is inside the timer |
|---|---|
| **Single model** | 1 forward pass over the full test set, then softmax and argmax |
| **Ensemble (sequential)** | 3 forward passes over the full test set, one model after another, then probability averaging and argmax |

- Both measurements use the **same code path**. A single model is simply an "ensemble" of one model, so the two numbers differ only by the extra models.
- **Not timed:** model loading and moving the test set to the device. The test set (10,000 × 1 × 28 × 28) is placed on the device before timing starts. These steps cost the same for both pipelines and aren't part of the comparison.
- **Untrained weights give the same timing as trained ones.** A CNN does the same amount of work whatever its weights or pixel values are. So the benchmark can run before training is finished; the final numbers are re-run with the real checkpoints.

## Fixed conditions

| Setting | Value |
|---|---|
| Machine (D6) | One machine for all runs: *GPU: NVIDIA RTX 4060 (8 GB), CPU: Intel 13th/14th-gen, 16 threads* (confirm at kickoff) |
| Device | GPU (CUDA). The CPU can be run as a separate column only if all three members agree |
| Batch size (D7) | 256 (optionally also 1, to report per-image latency) |
| Mode | `eval()` mode, gradients disabled |
| Warm-up | 5 full passes, not timed |
| Timed repetitions | 20 (spec minimum: 10) |
| Timer | High-resolution `time.perf_counter()` |
| GPU sync | The GPU is synchronized before the timer starts and before it stops. GPU work runs asynchronously, so without this the timer would stop too early |

## Before running

- Laptop plugged in, power mode set to *Best performance*.
- Close other heavy programs (games, browsers with video, other training jobs).
- Run all measurements in **one session**, one after another.

## What gets reported

For each ensemble (A and B):
- **Single-model latency:** mean ± std over the 20 repetitions, for each of the 3 members and averaged across them. Reported in total seconds for the test set and in ms per image.
- **Ensemble latency:** mean ± std, in total seconds and in ms per image.
- **Latency multiplier** = ensemble mean ÷ single-model mean. About 3× is expected.
- **Hardware and software:** GPU, CPU, PyTorch version, batch size, warm-up count and repetition count. The benchmark script saves all of these automatically.

The multiplier is then combined with Member 2's accuracy gain in the cost-to-benefit table (T3.7).
