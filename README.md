# Does Model Diversity Make Ensembles Better?

An empirical study on **Fashion-MNIST** for the *Introduction to Deep Learning* course. We train three copies of the same small CNN in two ways and combine each group by averaging their predicted probabilities:
- **Ensemble A:** three different random seeds on the full training set.
- **Ensemble B:** three different bootstrap samples of the training set, with one fixed seed.

We then compare each ensemble with its individual models on accuracy, prediction disagreement and inference time.

**Team**

| Member | Responsibility |
|---|---|
| Abdulvahap Akdağ | Models and training |
| Akif Şenyiğit | Accuracy and diversity analysis |
| Kerem Can Baş | Inference cost, report and slides |

## Results at a glance

| | Ensemble A (seeds) | Ensemble B (bootstrap) |
|---|---|---|
| Individual models (test accuracy) | 91.46 – 91.97% | 90.59 – 91.52% |
| **Ensemble accuracy** | **93.10%** | **92.11%** |
| Gain over the best member | +1.13 points | +0.59 points |
| Mean pairwise disagreement | 6.94% | 7.36% |
| Corrected / broken test images | 640 / 285 | 646 / 337 |
| Inference time vs. one model | ×2.98 | ×2.96 |

- **Both ensembles beat every one of their members.**
- **More diversity did not mean more gain.** The bootstrap models disagree more, but they are individually weaker, so the ensemble breaks more correct predictions.
- **The ensemble costs about three times the inference time.** That's worth it for the seed ensemble when accuracy matters, and hard to justify for the bootstrap ensemble.

The full write-up is in the [report (PDF)](report/report.pdf).

## Documents

| | |
|---|---|
| [`ensemble_diversity.ipynb`](ensemble_diversity.ipynb) | **Main notebook:** every step from data to results, with explanations and outputs |
| [`report/report.pdf`](report/report.pdf) | Final report (source: [`report/report_draft.md`](report/report_draft.md)) |
| [`slides/ensemble-diversity.html`](slides/ensemble-diversity.html) | 10-minute presentation in three sections (Introduction, Methodology, Results). Open it in a browser; arrow keys to navigate, F11 for full screen |
| [`docs/project_guide.pdf`](docs/project_guide.pdf) · [Türkçe](docs/project_guide_tr.pdf) | Background, results and likely questions |
| [`docs/presenter_notes.pdf`](docs/presenter_notes.pdf) · [Türkçe](docs/presenter_notes_tr.pdf) | Slide-by-slide presenter notes |
| [`docs/timing_protocol.md`](docs/timing_protocol.md) | How inference latency was measured |
| [`SPEC.md`](SPEC.md) | Fixed experimental design, metrics and scope |
| [`ROADMAP.md`](ROADMAP.md) | Tasks and milestones |

## Repository layout

```
ensemble_diversity.ipynb   main notebook: data, model, training, analysis and timing in one place
config.py                  fixed settings: normalization, recipe, seeds (shared by all code)
model.py                   the CNN architecture (421,642 parameters)
data.py                    Fashion-MNIST loading and seeded bootstrap sampling
train.py                   trains A1-A3 and B1-B3, saves checkpoints and test-set probabilities
train_colab.ipynb          runs the training on Google Colab and saves to Google Drive
smoke_test.py              quick one-epoch check of the training pipeline
analysis/
  analyze_ensembles.py     accuracy, disagreement and error analysis (RQ1, RQ2)
benchmark/
  benchmark_latency.py     single model vs. ensemble inference timing (RQ3)
  make_rq3_tables.py       builds the latency and cost-benefit tables
results/                   metrics (JSON), tables (Markdown) and figures
report/  slides/  docs/    report, presentation and supporting documents
```

## Reproducing the results

The simplest way is to run [`ensemble_diversity.ipynb`](ensemble_diversity.ipynb) from top to bottom. By default it reuses the trained models in `outputs/`, so every number matches the report; set `RETRAIN = True` in its settings cell to train all six models again. The steps below do the same with the stand-alone scripts.

Requires Python 3 with PyTorch and torchvision for training and timing, and NumPy and Matplotlib for the analysis. Trained checkpoints and probabilities are not stored in this repository; step 1 creates them in `outputs/`.

1. **Train the six models.** Either run `train_colab.ipynb` on Google Colab (it saves to a Google Drive folder), or train locally:
   ```
   python train.py --out-dir outputs
   ```
   This writes, for each model:
   - its weights: `A1.pt` … `B3.pt`;
   - its test-set probabilities: `probs_A1.npy` … `probs_B3.npy`, each 10,000 × 10;
   - `test_labels.npy` and the bootstrap indices.

   Finished models are skipped on a re-run.
2. **Accuracy and diversity analysis** (reads `outputs/`, writes to `results/`):
   ```
   python analysis/analyze_ensembles.py
   ```
3. **Inference timing** (run on one fixed GPU, following [`docs/timing_protocol.md`](docs/timing_protocol.md)):
   ```
   python benchmark/benchmark_latency.py --checkpoint-dir outputs
   python benchmark/make_rq3_tables.py results/latency_trained_cuda_bs256.json --gain A=1.13 --gain B=0.59
   ```

**Setup used for the reported numbers:**
- **Training:** Google Colab, NVIDIA Tesla T4, PyTorch 2.14.1.
- **Timing:** a local NVIDIA GeForce RTX 4060, PyTorch 2.11, batch size 256, 5 warm-up and 20 timed runs.
- **Seeds:** fixed in `config.py`. A1–A3 use seeds 0, 1, 2; B1–B3 use seed 0 with bootstrap seeds 100, 101, 102.

## Dataset

Fashion-MNIST: H. Xiao, K. Rasul and R. Vollgraf, *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*, 2017 ([arXiv:1708.07747](https://arxiv.org/abs/1708.07747), [GitHub](https://github.com/zalandoresearch/fashion-mnist)). It is downloaded automatically by torchvision on first use. The full reference list is at the end of the report.
