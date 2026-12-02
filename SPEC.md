# Project Spec: Does Model Diversity Make Ensembles Better?

> **This file defines the project's scope.** If a task, experiment, metric or figure is not listed here, it is out of scope.
> To change the scope, all three members must agree, and the change goes in the Change Log (Section 10) before any work starts.

**Course:** Introduction to Deep Learning
**Team:** Member 1: Abdulvahap Akdağ · Member 2: Akif Şenyiğit · Member 3: Kerem Can Baş
**Spec version:** 1.0 (draft, to be frozen at kickoff)

---

## 1. Goal

Find out whether combining three small CNNs trained with **different random seeds** or on **different bootstrap samples** classifies Fashion-MNIST better than the individual models. Also find out whether diverse errors explain any gain, and whether the extra inference cost is worth it.

## 2. Research Questions

| ID | Question | Expected outcome |
|---|---|---|
| **RQ1** | Does the probability-averaged ensemble beat each of its individual CNNs in test accuracy? | Generalization and accuracy gains |
| **RQ2** | Do the models disagree and make different errors, and does this diversity explain the ensemble's improvement? Do seed diversity and bootstrap diversity behave differently? | Error and disagreement characterization |
| **RQ3** | Is the ensemble's accuracy gain worth its extra inference latency compared with one model? | Cost-to-benefit evaluation |

## 3. Dataset

- **Fashion-MNIST:** 70,000 grayscale images, 28×28 pixels, 10 clothing classes.
- **Split:** the official 60,000 training / 10,000 test split. No other datasets.
- **The test set is used only for the final evaluation.** Do not tune anything on it.
- Preprocessing: the same simple normalization for every model, set in the shared config.

## 4. Model

- **One** lightweight CNN architecture: convolutional layers → pooling → fully connected classification head, ending in a softmax over the 10 classes.
- All six models use the **same architecture and the same training recipe**: optimizer, learning rate, batch size, number of epochs and preprocessing. The recipe is fixed at kickoff (Section 9) and not changed after that.

## 5. Experimental Design

| | **Ensemble A: Seed diversity** | **Ensemble B: Bootstrap diversity** |
|---|---|---|
| Models | A1, A2, A3 | B1, B2, B3 |
| Training data | Full 60k training set, the same for all three | Three different bootstrap samples, each 60k images drawn with replacement from the training set |
| What varies | Random seed (weight initialization and data shuffle order) | The training data sample |
| What stays fixed | Data, architecture, recipe | Architecture, recipe, init seed (see Decision D3) |

**Combining predictions (both ensembles):** for every test image, average the three models' softmax probability vectors and predict the class with the highest averaged probability.

## 6. Metrics, with exact definitions

### 6.1 Accuracy (RQ1)
- Test accuracy of each of the 6 models.
- Mean ± standard deviation of member accuracy within each ensemble.
- Test accuracy of Ensemble A and Ensemble B.
- **Gain over the best member** = ensemble accuracy − best member's accuracy.
- **Gain over the average member** = ensemble accuracy − mean member accuracy.

### 6.2 Disagreement and error diversity (RQ2)
Compute each of these separately for Ensemble A and Ensemble B.
- **Pairwise disagreement rate:** the share of test images on which two models predict different classes. Report all 3 pairs and their mean.
- **Agreement breakdown:** the share of test images on which all 3 models agree, exactly 2 agree, or all 3 differ.
- **Error overlap:**
  - The share of test images that all 3 models get wrong. The ensemble cannot fix these.
  - The share of test images that at least one model gets right.
- **Corrected cases:** the ensemble is correct and at least one member is wrong.
- **Broken cases:** the ensemble is wrong and at least one member is correct.
- **Net effect** = corrected − broken, related to the ensemble's gain.
- **Diversity vs. gain:** compare the two ensembles' mean disagreement with their accuracy gains.
- *(Optional)* A confusion matrix for one member and for the ensemble, to show which classes benefit.

### 6.3 Inference cost (RQ3)
- **Single-model latency:** time for one model to classify the full test set, also reported per image.
- **Ensemble latency:** time for the **sequential** pipeline (3 forward passes plus averaging), measured on the full test set and per image.
- **Protocol:**
  - Same machine and same batch size for all measurements.
  - Warm-up runs are excluded from timing.
  - At least 10 timed repetitions; report mean ± std.
  - State the hardware (CPU or GPU model) in the report.
- **Cost-to-benefit summary:**
  - Latency multiplier (ensemble ÷ single model).
  - Accuracy gain in percentage points.
  - A written verdict on whether the cost is justified.

## 7. Out of Scope

Do **not** do these. They are reasonable ideas, but they are not part of this project.

- Other datasets, or other train/test splits.
- Other or larger architectures, pretrained models, or transfer learning.
- Hyperparameter search, or different hyperparameters per model.
- Other ways to combine predictions: majority voting, weighted averaging, stacking, learned combiners.
- Ensembles with more or fewer than 3 models, or studies of ensemble size.
- A third, mixed ensemble (seed + bootstrap), or other sources of diversity (dropout, augmentation, different architectures).
- Data augmentation, unless it is in the shared recipe and applied identically to all 6 models.
- Speeding up the ensemble (parallel or batched multi-model inference, pruning, quantization, distillation).
- Calibration metrics, robustness or adversarial tests, explainability methods.
- Training-cost analysis. Training time may be logged, but it is not analyzed or reported.

## 8. Deliverables

1. **Code**: training, evaluation and benchmark scripts that run from the shared config.
2. **Artifacts**: 6 trained checkpoints plus each model's saved test-set softmax outputs (format in Section 8.1).
3. **Results**: tables and figures for RQ1–RQ3.
4. **Report** with these sections:
   1. Introduction and RQs
   2. Dataset and Method
   3. Results RQ1
   4. Results RQ2
   5. Results RQ3
   6. Discussion
   7. Conclusion
5. **Presentation slides**, if required by the course.

### 8.1 Interface contract (agreed at kickoff, then fixed)
- For each model, save the softmax probabilities on the test set: **10,000 rows × 10 columns**, in the **original test-set order**.
- Save the test labels once, in the same order.
- File names follow the model IDs: `A1`, `A2`, `A3`, `B1`, `B2`, `B3`:
  - Softmax outputs: `probs_A1.npy` … `probs_B3.npy` (float32, shape 10000 × 10)
  - Test labels: `test_labels.npy` (shape 10000)
  - Checkpoints: `A1.pt` … `B3.pt` (PyTorch `state_dict`)
  - All stored in the shared Google Drive folder (D8)
- The CNN class lives in one shared `model.py`, used both for training and for the benchmark.
- Members 2 and 3 build their work against this format, so they don't depend on how Member 1 trains.

## 9. Decisions to lock at kickoff

| ID | Decision | Suggested default | Final |
|---|---|---|---|
| D1 | Framework | PyTorch | ☑ PyTorch |
| D2 | Seeds for A1–A3 | 0, 1, 2 | ☑ 0, 1, 2 |
| D3 | Do B1–B3 share one init seed, so only the data varies? | Yes, shared seed 0. Bootstrap sample seeds 100, 101, 102 | ☑ Yes: init seed 0; bootstrap seeds 100, 101, 102 |
| D4 | CNN layers (exact) | 2 conv blocks (conv → ReLU → max-pool) + 1 hidden FC + output | ☑ Conv(1→32, 3×3, pad 1) → ReLU → MaxPool(2) → Conv(32→64, 3×3, pad 1) → ReLU → MaxPool(2) → Flatten → Linear(3136→128) → ReLU → Linear(128→10) |
| D5 | Training recipe | Adam, lr 1e-3, batch size 128, fixed number of epochs (e.g. 10) | ☑ Adam, lr 1e-3, batch size 128, 10 epochs; normalization mean 0.2860, std 0.3530; no tuning |
| D6 | Hardware used for timing | Training on Google Colab; **all timing on Member 3's laptop (NVIDIA RTX 4060)**, in one session | ☑ (proposed by Member 3) |
| D7 | Timing batch size | 256 (also report batch size 1 per image if time allows) | ☑ 256 |
| D8 | Shared repo / storage for code and outputs | GitHub repo + **shared Google Drive folder** for checkpoints and softmax outputs (Colab saves there directly) | ☑ (proposed by Member 3) |

## 10. Change Log

| Date | Change | Agreed by |
|---|---|---|
| 2026-11-29 | D6/D8 proposed: train on Colab with a shared Drive folder; time on Member 3's RTX 4060 laptop | M1 ☑ M2 ☑ M3 ☑ |
| 2026-11-30 | D1–D5 and D7 set to the suggested defaults (exact values in the Final column) | M1 ☑ M2 ☑ M3 ☑ |
| 2026-11-30 | v1.0 frozen | M1 ☑ M2 ☑ M3 ☑ |
