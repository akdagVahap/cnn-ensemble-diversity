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

> *Computed from saved test-set softmax outputs (`results/rq1_rq2_metrics.json`, generated with `analysis/analyze_ensembles.py`). Member standard deviations use the sample standard deviation ($n - 1$).*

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

Both probability-averaged ensembles outperform every one of their individual members as well as their respective member averages, answering **RQ1** affirmatively. For **Ensemble A (seed diversity)**, individual CNNs trained on the full 60,000-image training set achieve tight test accuracies between 91.46% and 91.97% (mean 91.76 ± 0.27%). Averaging their softmax probabilities raises test accuracy to **93.10%**, yielding a gain of **+1.13 percentage points (pp)** over the strongest single model (A1, 91.97%) and **+1.34 pp** over the member average.

For **Ensemble B (bootstrap diversity)**, combining the three models likewise produces a clear improvement, lifting accuracy to **92.11%**—a gain of **+0.59 pp** over its best member (B3, 91.52%) and **+1.15 pp** over its member average (90.96 ± 0.50%). However, two differences stand out between the two strategies. First, training each bootstrap model on a resampled dataset (~63.2% unique training images, with duplicates) reduces individual accuracy by 0.80 pp on average relative to full-data training (90.96% vs. 91.76%) and nearly doubles accuracy spread across members (std 0.50 vs. 0.27). Second, although ensembling recovers more than a full percentage point over the bootstrap member mean, Ensemble B still trails Ensemble A by 0.99 pp overall (92.11% vs. 93.10%) and surpasses Ensemble A's best individual model (A1, 91.97%) by only 0.14 pp.

---

## 4. Results: Disagreement and Error Diversity (RQ2)  *(owner: Member 2)*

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

![Mean pairwise disagreement vs. ensemble accuracy gain](../results/rq2_disagreement_vs_gain.png)

![Corrected vs. broken test examples](../results/rq2_corrected_vs_broken.png)

**Disagreement and diversity.** Both ensembles exhibit meaningful prediction diversity despite sharing the exact same CNN architecture and training recipe, with **Ensemble B (bootstrap)** being slightly more diverse than **Ensemble A (seeds)**. Mean pairwise disagreement is **7.36%** in Ensemble B (7.83% for B1–B2, 7.47% for B1–B3, and 6.78% for B2–B3) compared with **6.94%** in Ensemble A (6.74% for A1–A2, 6.86% for A1–A3, and 7.22% for A2–A3). The agreement breakdown reflects the same pattern: all three models agree on 89.27% of test images in Ensemble B versus 89.91% in Ensemble A, while 2-versus-1 splits occur on 10.11% versus 9.45% of images. Complete three-way disagreement is rare in both ensembles (0.62% and 0.64%).

**Error overlap.** Shared errors set a practical ceiling on ensemble performance. In Ensemble A, **4.05%** of test images (405 examples) are misclassified by all three members, whereas at least one member is correct on **95.95%** (9,595 examples). In Ensemble B, shared errors increase to **4.54%** (454 examples), lowering the share with at least one correct member to **95.46%** (9,546 examples). Nearly all all-wrong cases remain unrecovered after averaging (0 of 405 rescued in Ensemble A; 2 of 454 rescued in Ensemble B when the true class was a strong runner-up across members).

**Do corrected and broken cases explain the accuracy gains?** Yes—and they explain why Ensemble B's higher disagreement does not translate into a larger accuracy gain than Ensemble A (see the two figures above). Both ensembles correct nearly the same share of test images: **6.40% (640)** for Ensemble A and **6.46% (646)** for Ensemble B. The decisive difference lies in **broken cases**—examples where at least one member was right but the averaged prediction is wrong—which rise from **2.85% (285)** in Ensemble A to **3.37% (337)** in Ensemble B (+52 images). Consequently, Ensemble A delivers a stronger net correction effect of **+3.55 pp (+355 images, 2.25:1 corrected-to-broken ratio)** compared with **+3.09 pp (+309 images, 1.92:1 ratio)** for Ensemble B. This mirrors the accuracy gains in Table 1: because bootstrap members are individually less accurate (90.96% vs. 91.76%), extra disagreement in Ensemble B more frequently results in two erring members overriding a single correct member rather than correcting an isolated mistake. Thus, diversity explains the ensemble improvement, but higher disagreement only increases the net gain when individual member accuracy is preserved.

**Per-class impact (optional confusion matrices).** To see which Fashion-MNIST classes benefit most from probability averaging, the figure below compares the confusion matrix of the strongest single model (A1, 91.97%) with Ensemble A (93.10%).

![Confusion matrices for A1 vs. Ensemble A](../results/rq2_confusion_matrices.png)

The largest improvements occur on visually confusable upper-body and full-body garments: **Pullover** (+4.30 pp, from 85.4% to 89.7%), **Dress** (+4.10 pp, from 90.1% to 94.2%), and **T-shirt/top** (+3.20 pp, from 86.7% to 89.9%). In each case, probability averaging sharply reduces A1's off-diagonal errors into `Shirt` and `Coat` (for instance, `T-shirt/top` misclassified as `Shirt` drops from 92 to 62, and `Pullover` misclassified as `Coat` drops from 65 to 37). By contrast, **Shirt** remains the most difficult class (75.6% for Ensemble A vs. 76.2% for A1), with persistent confusion against `T-shirt/top`, `Coat`, and `Pullover`, while already high-accuracy classes (`Trouser`, `Sandal`, `Bag`, `Sneaker`, `Ankle boot`) change by less than 1 pp.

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
