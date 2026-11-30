# Does Model Diversity Make Ensembles Better? An Empirical Study on Fashion-MNIST

**Team:** Member 1 · Member 2 · Member 3
**Course:** Introduction to Deep Learning

> Report skeleton (ROADMAP T3.4). Each section names its owner. Replace `[TODO]` and `[x.x]` placeholders.
> Section order follows SPEC 8. Draft in this file; the final layout (Word/LaTeX/course template) is chosen by the group.

---

## 1. Introduction  *(owner: Member 3, draft)*

Deep neural networks trained on the same task can reach similar accuracy and still make different mistakes. Ensemble learning uses this: several models are trained and their predictions combined. The hope is that one model's errors get outvoted by models that got those examples right. The approach only helps if the models are actually *diverse*. If all of them make the same mistakes, combining them adds computation without adding accuracy. And because an ensemble of *k* models runs about *k* times as much computation at test time, any accuracy gain comes with a real cost.

This project asks whether model diversity makes ensembles better, and whether the improvement is worth its cost. We study it on Fashion-MNIST, a 10-class dataset of 28×28 grayscale clothing images. Several of its classes, such as shirts, T-shirts and pullovers, are visually similar, which leaves room for models to disagree. We train three instances of the same lightweight CNN and introduce diversity in two ways: **(A)** different random seeds on the full training set, and **(B)** different bootstrap samples of the training set. Each ensemble combines its members by averaging their softmax probabilities.

We answer three research questions:

- **RQ1. Accuracy:** Does each ensemble beat its individual members in test accuracy?
- **RQ2. Diversity:** How often do the members disagree, how much do their errors overlap, and does this explain the ensemble's improvement? Do seed and bootstrap diversity differ?
- **RQ3. Cost:** How much does sequential ensemble inference increase latency compared with one model, and is the accuracy gain worth it?

The rest of the report describes the dataset and method (Section 2), presents results for each research question (Sections 3–5), and discusses what they mean in practice (Sections 6–7).

---

## 2. Dataset and Method  *(owner: Member 1)*

### 2.1 Dataset
We evaluate on **Fashion-MNIST**, which consists of 70,000 grayscale images of size 28×28 pixels across 10 clothing classes (T-shirt/top, trouser, pullover, dress, coat, sandal, shirt, sneaker, bag, and ankle boot). We use the official split of **60,000 training images** and **10,000 test images**, with no additional datasets and no data augmentation. All images are converted to tensors in $[0, 1]$ and normalized with the same dataset-level mean (`0.2860`) and standard deviation (`0.3530`) for every model. The test set is held out strictly for final evaluation and is loaded without shuffling (`shuffle=False`) so that all saved predictions preserve the original 10,000-image order.

### 2.2 CNN architecture
All six models share a single lightweight convolutional neural network defined in `model.py` (`CNN`, 421,642 trainable parameters; Decision D4):

1. `Conv2d(1 → 32, kernel 3×3, padding 1)` → `ReLU` → `MaxPool2d(2)` (output: `32 × 14 × 14`)
2. `Conv2d(32 → 64, kernel 3×3, padding 1)` → `ReLU` → `MaxPool2d(2)` (output: `64 × 7 × 7`)
3. `Flatten` → `Linear(3,136 → 128)` → `ReLU` → `Linear(128 → 10)`

At evaluation time, a softmax layer over the 10 output logits produces class probabilities.

### 2.3 Training recipe
Every model is trained with the exact same fixed recipe in **PyTorch `[TODO: PyTorch version]`** on **Google Colab (`[TODO: Colab GPU type]`)** (Decisions D1, D5, D6):
- **Loss function:** Cross-entropy loss
- **Optimizer:** Adam with learning rate `1e-3`
- **Batch size:** `128`
- **Epochs:** `10`

No hyperparameter search, learning-rate scheduling, or validation-based model selection is performed. Per-epoch training loss and accuracy are logged for all six models (`[TODO: final epoch-10 training accuracy range across A1–A3 and B1–B3]`), and test accuracy is measured once after epoch 10 (`[TODO: summarize individual test accuracy range or reference Table 1]`).

### 2.4 Diversity strategies
Keeping the architecture and training recipe identical, we compare two three-model ensembles that isolate two distinct sources of diversity:
- **Ensemble A — Seed diversity (`A1`, `A2`, `A3`):** Each model is trained on the full 60,000-image training set using a different random seed (`0`, `1`, and `2`; Decision D2). The seed controls all training randomness: initial network weights and mini-batch shuffle order.
- **Ensemble B — Bootstrap diversity (`B1`, `B2`, `B3`):** All three models share the same initialization and shuffle seed (`0`) so that only the training data varies (Decision D3). Each model is trained on a separate 60,000-image bootstrap sample drawn with replacement from the official training set using bootstrap seeds `100`, `101`, and `102` (each sample contains ~63.2% unique training images). The sampled index arrays (`bootstrap_idx_B1.npy`–`bootstrap_idx_B3.npy`) are saved for exact reproducibility.

### 2.5 Ensemble combination
For each test image $x_i$ ($i = 1, \dots, 10{,}000$), each ensemble member $m \in \{1, 2, 3\}$ outputs a 10-class softmax probability vector $p^{(m)}(x_i)$. Both Ensemble A and Ensemble B combine their members by unweighted probability averaging and select the highest-probability class:

$$\bar{p}(x_i) = \frac{1}{3} \sum_{m=1}^{3} p^{(m)}(x_i), \qquad \hat{y}_i = \arg\max_{c \in \{0,\dots,9\}} \bar{p}_c(x_i).$$

To decouple training from downstream analysis (SPEC Section 8.1), each model's trained `state_dict` checkpoint (`A1.pt`–`B3.pt`), its `10,000 × 10` `float32` test-set softmax matrix (`probs_A1.npy`–`probs_B3.npy`), and the ground-truth labels (`test_labels.npy`) are saved directly to the shared Google Drive folder for Member 2 (RQ1/RQ2) and Member 3 (RQ3).

---

## 3. Results: Accuracy (RQ1)  *(owner: Member 2)*

**Table 1. Test accuracy (%)**

| Model | Ensemble A (seeds) | Ensemble B (bootstrap) |
|---|---|---|
| Model 1 (A1 / B1) | [x.x] | [x.x] |
| Model 2 (A2 / B2) | [x.x] | [x.x] |
| Model 3 (A3 / B3) | [x.x] | [x.x] |
| Model mean ± std | [x.x ± x.x] | [x.x ± x.x] |
| **Ensemble** | **[x.x]** | **[x.x]** |
| Gain over best member (pp) | [x.x] | [x.x] |
| Gain over mean member (pp) | [x.x] | [x.x] |

[TODO: interpretation]

---

## 4. Results: Disagreement and Error Diversity (RQ2)  *(owner: Member 2)*

**Table 2. Diversity metrics (% of test set)**

| Metric | Ensemble A | Ensemble B |
|---|---|---|
| Mean pairwise disagreement | [x.x] | [x.x] |
| All 3 agree / exactly 2 agree / all differ | [x / x / x] | [x / x / x] |
| All 3 wrong | [x.x] | [x.x] |
| At least one right | [x.x] | [x.x] |
| Corrected by ensemble | [x.x] | [x.x] |
| Broken by ensemble | [x.x] | [x.x] |
| Net effect (corrected − broken) | [x.x] | [x.x] |

[TODO: figures (disagreement vs. gain, corrected vs. broken), interpretation]

---

## 5. Results: Inference Cost (RQ3)  *(owner: Member 3)*

Timing follows the protocol in `docs/timing_protocol.md`: NVIDIA RTX 4060 (laptop), PyTorch 2.11 (CUDA 12.8), batch size 256, 5 warm-up runs, 20 timed repetitions, test set preloaded on the device.

> *Final run on the trained checkpoints, 2026-11-30 (`results/latency_trained_cuda_bs256.json`). Generated with `benchmark/make_rq3_tables.py`.*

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
| Accuracy gain over best member (pp), from Table 1 | [x.x] | [x.x] |
| Latency multiplier, from Table 3 | 2.98× | 2.96× |
| Extra latency per image (ms) | 0.0089 | 0.0089 |

[TODO: verdict, written after the results are in]

---

## 6. Discussion  *(owner: Member 3; written after Sections 3–5 are filled)*

Questions this section must answer, using only results from Sections 3–5:
- Did diversity explain the gains? Did the ensemble with higher disagreement and more corrected cases gain more?
- Seed vs. bootstrap: which gave more diversity, and at what cost to individual member accuracy?
- How large is the share of errors no ensemble can fix (all 3 wrong), and what does it say about the limit of this approach?
- Is a gain of [x.x] pp worth [x.xx×] latency? When would it be (accuracy-critical, offline use) and when not (latency-critical use)?
- Limitations: one architecture, one dataset, 3 models, sequential inference only, one machine.

---

## 7. Conclusion  *(owner: Member 3; written last)*

[TODO: one short paragraph per RQ, with the key number from each]
