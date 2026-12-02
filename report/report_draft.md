# Does Model Diversity Make Ensembles Better? An Empirical Study on Fashion-MNIST

**Team:** Abdulvahap Akdağ · Akif Şenyiğit · Kerem Can Baş
**Course:** Introduction to Deep Learning

## Abstract

Ensembles of neural networks often outperform their individual members, but only when the members make different mistakes, and every additional member adds inference cost. We study this trade-off on Fashion-MNIST with a small convolutional neural network trained six times under an identical recipe. Ensemble A varies only the random seed on the full training set; Ensemble B varies only the training data through bootstrap sampling. Both ensembles combine their three members by averaging softmax probabilities. Both beat every one of their members: Ensemble A reaches 93.10% test accuracy (+1.13 percentage points over its best member) and Ensemble B 92.11% (+0.59). The bootstrap members disagree more often (7.36% vs. 6.94% mean pairwise disagreement), yet their ensemble gains less, because the weaker members cause more correct predictions to be overturned (337 vs. 285 test images). Sequential ensemble inference is about three times as slow as a single model (2.98× and 2.96×). We conclude that diversity improves accuracy only when each member stays accurate, and that the seed ensemble justifies its cost when accuracy matters more than latency.

**Keywords:** ensemble learning · model diversity · bootstrap aggregating · convolutional neural networks · Fashion-MNIST · inference latency

---

## 1. Introduction

Deep neural networks trained on the same task can reach similar accuracy and still make different mistakes. Ensemble learning uses this: several models are trained and their predictions combined [1]. The hope is that one model's errors get outvoted by models that got those examples right. The approach only helps if the models are actually *diverse* [2]. If all of them make the same mistakes, combining them adds computation without adding accuracy. And because an ensemble of *k* models runs about *k* times as much computation at test time, any accuracy gain comes with a real cost.

This project asks whether model diversity makes ensembles better, and whether the improvement is worth its cost. We study it on Fashion-MNIST [3], a 10-class dataset of 28×28 grayscale clothing images. Several of its classes, such as shirts, T-shirts and pullovers, are visually similar, which leaves room for models to disagree. We train three instances of the same lightweight CNN and introduce diversity in two ways: **(A)** different random seeds on the full training set, as in deep ensembles [4], and **(B)** different bootstrap samples of the training set [5], as in bagging [6]. Each ensemble combines its members by averaging their softmax probabilities.

We answer three research questions:

- **RQ1. Accuracy:** Does each ensemble beat its individual members in test accuracy?
- **RQ2. Diversity:** How often do the members disagree, how much do their errors overlap, and does this explain the ensemble's improvement? Do seed and bootstrap diversity differ?
- **RQ3. Cost:** How much does sequential ensemble inference increase latency compared with one model, and is the accuracy gain worth it?

The rest of the report describes the dataset and method (Section 2), presents results for each research question (Sections 3–5), and discusses what they mean in practice (Sections 6–7).

---

## 2. Dataset and Method

### 2.1 Dataset
We evaluate on **Fashion-MNIST**, which consists of 70,000 grayscale images of size 28×28 pixels across 10 clothing classes (T-shirt/top, trouser, pullover, dress, coat, sandal, shirt, sneaker, bag, and ankle boot). We use the official split of **60,000 training images** and **10,000 test images**, with no additional datasets and no data augmentation. All images are converted to tensors in $[0, 1]$ and normalized with the same dataset-level mean (`0.2860`) and standard deviation (`0.3530`) for every model. The test set is held out strictly for final evaluation and is loaded without shuffling (`shuffle=False`) so that all saved predictions preserve the original 10,000-image order.

### 2.2 CNN architecture
All six models share a single lightweight convolutional neural network defined in `model.py` (`CNN`, 421,642 trainable parameters):

1. `Conv2d(1 → 32, kernel 3×3, padding 1)` → `ReLU` → `MaxPool2d(2)` (output: `32 × 14 × 14`)
2. `Conv2d(32 → 64, kernel 3×3, padding 1)` → `ReLU` → `MaxPool2d(2)` (output: `64 × 7 × 7`)
3. `Flatten` → `Linear(3,136 → 128)` → `ReLU` → `Linear(128 → 10)`

At evaluation time, a softmax layer over the 10 output logits produces class probabilities.

### 2.3 Training recipe
Every model is trained with the exact same fixed recipe in **PyTorch 2.14.1 (CUDA 13.0)** [7] on **Google Colab (NVIDIA Tesla T4)**:
- **Loss function:** Cross-entropy loss
- **Optimizer:** Adam [8] with learning rate `1e-3`
- **Batch size:** `128`
- **Epochs:** `10`

No hyperparameter search, learning-rate scheduling, or validation-based model selection is performed. Per-epoch training loss and accuracy are logged for all six models (final epoch-10 training accuracy: 96.2–96.4% for A1–A3 and 98.1–98.2% for B1–B3), and test accuracy is measured once after epoch 10 (individual test accuracies range from 90.6% to 92.0%; see Table 1).

### 2.4 Diversity strategies
Keeping the architecture and training recipe identical, we compare two three-model ensembles that isolate two distinct sources of diversity:
- **Ensemble A — Seed diversity (`A1`, `A2`, `A3`):** Each model is trained on the full 60,000-image training set using a different random seed (`0`, `1`, and `2`). The seed controls all training randomness: initial network weights and mini-batch shuffle order.
- **Ensemble B — Bootstrap diversity (`B1`, `B2`, `B3`):** All three models share the same initialization and shuffle seed (`0`) so that only the training data varies. Each model is trained on a separate 60,000-image bootstrap sample drawn with replacement [5] from the official training set using bootstrap seeds `100`, `101`, and `102` (each sample contains ~63.2% unique training images). The sampled index arrays (`bootstrap_idx_B1.npy`–`bootstrap_idx_B3.npy`) are saved for exact reproducibility.

### 2.5 Ensemble combination
For each test image $x_i$ ($i = 1, \dots, 10{,}000$), each ensemble member $m \in \{1, 2, 3\}$ outputs a 10-class softmax probability vector $p^{(m)}(x_i)$. Both Ensemble A and Ensemble B combine their members by unweighted probability averaging and select the highest-probability class:

$$\bar{p}(x_i) = \frac{1}{3} \sum_{m=1}^{3} p^{(m)}(x_i), \qquad \hat{y}_i = \arg\max_{c \in \{0,\dots,9\}} \bar{p}_c(x_i).$$

To decouple training from the analysis, each model's trained `state_dict` checkpoint (`A1.pt`–`B3.pt`), its `10,000 × 10` `float32` test-set softmax matrix (`probs_A1.npy`–`probs_B3.npy`), and the ground-truth labels (`test_labels.npy`) are saved once and reused, so the accuracy, diversity and latency analyses all work from exactly the same models and predictions.

---

## 3. Results: Accuracy (RQ1)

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

## 4. Results: Disagreement and Error Diversity (RQ2)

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

**Disagreement and diversity.** Both ensembles exhibit meaningful prediction diversity despite sharing the exact same CNN architecture and training recipe, with **Ensemble B (bootstrap)** being slightly more diverse than **Ensemble A (seeds)**. Mean pairwise disagreement (the disagreement measure of [2]) is **7.36%** in Ensemble B (7.83% for B1–B2, 7.47% for B1–B3, and 6.78% for B2–B3) compared with **6.94%** in Ensemble A (6.74% for A1–A2, 6.86% for A1–A3, and 7.22% for A2–A3). The agreement breakdown reflects the same pattern: all three models agree on 89.27% of test images in Ensemble B versus 89.91% in Ensemble A, while 2-versus-1 splits occur on 10.11% versus 9.45% of images. Complete three-way disagreement is rare in both ensembles (0.62% and 0.64%).

**Error overlap.** Shared errors set a practical ceiling on ensemble performance. In Ensemble A, **4.05%** of test images (405 examples) are misclassified by all three members, whereas at least one member is correct on **95.95%** (9,595 examples). In Ensemble B, shared errors increase to **4.54%** (454 examples), lowering the share with at least one correct member to **95.46%** (9,546 examples). Nearly all all-wrong cases remain unrecovered after averaging (0 of 405 rescued in Ensemble A; 2 of 454 rescued in Ensemble B when the true class was a strong runner-up across members).

**Do corrected and broken cases explain the accuracy gains?** Yes—and they explain why Ensemble B's higher disagreement does not translate into a larger accuracy gain than Ensemble A (see Figures 1 and 2). Both ensembles correct nearly the same share of test images: **6.40% (640)** for Ensemble A and **6.46% (646)** for Ensemble B. The decisive difference lies in **broken cases**—examples where at least one member was right but the averaged prediction is wrong—which rise from **2.85% (285)** in Ensemble A to **3.37% (337)** in Ensemble B (+52 images). Consequently, Ensemble A delivers a stronger net correction effect of **+3.55 pp (+355 images, 2.25:1 corrected-to-broken ratio)** compared with **+3.09 pp (+309 images, 1.92:1 ratio)** for Ensemble B. This mirrors the accuracy gains in Table 1: because bootstrap members are individually less accurate (90.96% vs. 91.76%), extra disagreement in Ensemble B more frequently results in two erring members overriding a single correct member rather than correcting an isolated mistake. Thus, diversity explains the ensemble improvement, but higher disagreement only increases the net gain when individual member accuracy is preserved.

**Per-class impact.** To see which Fashion-MNIST classes benefit most from probability averaging, Figure 3 compares the confusion matrix of the strongest single model (A1, 91.97%) with Ensemble A (93.10%).

![Confusion matrices for A1 vs. Ensemble A](../results/rq2_confusion_matrices.png)

The largest improvements occur on visually confusable upper-body and full-body garments: **Pullover** (+4.30 pp, from 85.4% to 89.7%), **Dress** (+4.10 pp, from 90.1% to 94.2%), and **T-shirt/top** (+3.20 pp, from 86.7% to 89.9%). In each case, probability averaging sharply reduces A1's off-diagonal errors into `Shirt` and `Coat` (for instance, `T-shirt/top` misclassified as `Shirt` drops from 92 to 62, and `Pullover` misclassified as `Coat` drops from 65 to 37). By contrast, **Shirt** remains the most difficult class (75.6% for Ensemble A vs. 76.2% for A1), with persistent confusion against `T-shirt/top`, `Coat`, and `Pullover`, while already high-accuracy classes (`Trouser`, `Sandal`, `Bag`, `Sneaker`, `Ankle boot`) change by less than 1 pp.

---

## 5. Results: Inference Cost (RQ3)

All latencies are measured on one local machine with an NVIDIA GeForce RTX 4060 GPU (PyTorch 2.11, CUDA 12.8), in a single session. Each measurement covers the full 10,000-image test set at batch size 256, preloaded on the GPU, with 5 untimed warm-up runs followed by 20 timed repetitions; the GPU is synchronized before and after each timed run. The single-model and ensemble pipelines share the same code, so they differ only in the number of models.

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
| Accuracy gain over best member (pp), from Table 1 | +1.13 | +0.59 |
| Share of the best member's test errors removed | 14.1% | 7.0% |
| Latency multiplier, from Table 3 | 2.98× | 2.96× |
| Extra latency per image (ms) | 0.0089 | 0.0089 |

The best member's error rate is 8.03% for A1 and 8.48% for B3, so the gains in the first row remove 1.13 / 8.03 = 14.1% and 0.59 / 8.48 = 7.0% of those errors.

**Verdict.** Running the ensemble sequentially costs almost exactly what one would expect: three forward passes instead of one, giving a latency multiplier of 2.98× for Ensemble A and 2.96× for Ensemble B. Averaging the three probability vectors adds no measurable overhead. The two ensembles cost the same, because they use the same architecture, so the value of each depends only on its accuracy gain:

- **Ensemble A (seeds) is worth its cost when accuracy matters more than throughput.** It gains +1.13 pp over its best member, removing about one in seven of that model's errors. In absolute terms the extra cost is small on our hardware: about 0.009 ms per image, or 89 ms for the whole 10,000-image test set.
- **Ensemble B (bootstrap) is hard to justify.** It pays the same 3× cost for about half the gain (+0.59 pp over its best member). It is also only 0.14 pp more accurate than A1, a single model trained on the full data at one third of the inference cost.
- **The cost scales with the number of models.** In settings where every millisecond or every unit of compute counts, such as high-throughput serving or limited devices, a 3× increase in inference cost is a real price, and a single full-data model is the better choice.

---

## 6. Discussion

**Does diversity explain the gains?** Partly. Diversity is necessary: the ensembles can only improve on images where the members disagree, and both ensembles correct about the same share of images (6.40% for A, 6.46% for B). But more diversity did not mean a larger gain. Ensemble B disagrees more often (7.36% mean pairwise disagreement vs. 6.94% for A) and still gains less (+0.59 pp vs. +1.13 pp over the best member). The difference comes from the broken cases, where at least one member was right but the averaged prediction is wrong: 3.37% for B against 2.85% for A. A useful ensemble needs members whose errors differ *and* who are each accurate enough that a correct member is rarely outvoted.

**Seed vs. bootstrap diversity.** Bootstrap sampling produced more diversity, but it paid for it with weaker members. Each bootstrap sample contains only about 63% unique training images, and the bootstrap models reach a higher training accuracy (98.1–98.2% vs. 96.2–96.4%) but a lower test accuracy (90.96% vs. 91.76% on average). This points to more overfitting on the repeated images. Seed diversity keeps every member on the full training set, so it gives up a little diversity but keeps member accuracy high, and this trade-off produced the better ensemble.

**The limit of averaging.** About 4% of the test set is misclassified by all three members (4.05% for A, 4.54% for B), and averaging almost never rescues these images (0 of 405 for A, 2 of 454 for B). These shared errors are concentrated in visually similar upper-body garments: *Shirt*, *T-shirt/top*, *Pullover* and *Coat* account for about 80% of them, and *Shirt* alone for 153 of the 405 images in Ensemble A (166 of 454 in B). They set a ceiling on what any averaging ensemble of these models can reach: Ensemble A could at most reach about 95.95% (the share of images that at least one member gets right) and reaches 93.10%.

**Is the gain worth the cost?** The ensemble triples inference cost in exchange for +1.13 pp (A) or +0.59 pp (B). For offline or accuracy-critical use, where a 3× slower classifier is still fast enough, Ensemble A's gain is worthwhile; with our small CNN the whole test set still takes only 135 ms. For latency-critical or high-volume use, the same 3× factor matters more than a one-point accuracy gain, and Ensemble B in particular offers too little in return.

**Limitations.** The conclusions rest on one CNN architecture, one dataset, ensembles of exactly three models, a single training run per model, sequential inference only, and latency measured on one machine. The differences between A and B (for example 0.52 percentage points in broken cases) come from single runs and are not tested for statistical significance. Other architectures, datasets, ensemble sizes, or parallel inference could change both the gains and the costs.

---

## 7. Conclusion

**RQ1: Accuracy.** Both probability-averaged ensembles beat every one of their members on the Fashion-MNIST test set. Ensemble A (seed diversity) reaches 93.10%, +1.13 pp over its best member; Ensemble B (bootstrap diversity) reaches 92.11%, +0.59 pp over its best member.

**RQ2: Diversity.** The members disagree on about 7% of test images, and averaging corrects far more images than it breaks (net +3.55 pp for A, +3.09 pp for B). Diversity drives the improvement, but more of it does not automatically help: the bootstrap ensemble was more diverse yet gained less, because its weaker members caused more broken predictions. About 4% of images are wrong for all three members and cannot be fixed by averaging.

**RQ3: Cost.** Sequential ensemble inference is 2.98× (A) and 2.96× (B) as slow as a single model. The seed-diversity ensemble's +1.13 pp justifies this cost when accuracy matters and some extra latency is acceptable; the bootstrap ensemble's +0.59 pp does not, since a single full-data model comes within 0.14 pp of it at one third of the cost.


## Use of AI Tools and Author Contributions

**AI tools.** As required by the course, we disclose that AI assistants were used throughout this project: **Claude** (Anthropic), used through the Claude Code assistant, and **Gemini** (Google). They were used to:
- draft the project plan, the experimental specification and the task breakdown;
- write and review code: the training pipeline, the analysis and benchmark scripts, and the project notebook;
- draft and edit the text of this report, the presentation slides and the team's preparation guides;
- check reference details and links.

The complete dialogues with these tools are submitted together with the project.

**Our own contributions.** The team made the decisions and carried out the work that the results depend on:
- **All members:** chose the research questions and the scope, agreed on every fixed design decision before training (architecture, seeds, recipe, metrics, file formats), reviewed the results and the written material, and present the project.
- **Abdulvahap Akdağ:** set up the training pipeline and trained all six models on Google Colab.
- **Akif Şenyiğit:** carried out and checked the accuracy and diversity analysis and its tables and figures.
- **Kerem Can Baş:** coordinated the project and its task division, ran the inference-time benchmark on his own GPU, and assembled the report and presentation.

Every number in this report was produced by code that we ran, and was checked against the saved output files.

---

## References

[1] T. G. Dietterich, "Ensemble methods in machine learning," in *Multiple Classifier Systems (MCS 2000)*, Lecture Notes in Computer Science, vol. 1857. Berlin, Heidelberg: Springer, 2000, pp. 1–15. [doi:10.1007/3-540-45014-9_1](https://doi.org/10.1007/3-540-45014-9_1)

[2] L. I. Kuncheva and C. J. Whitaker, "Measures of diversity in classifier ensembles and their relationship with the ensemble accuracy," *Machine Learning*, vol. 51, no. 2, pp. 181–207, 2003. [doi:10.1023/A:1022859003006](https://doi.org/10.1023/A:1022859003006)

[3] H. Xiao, K. Rasul, and R. Vollgraf, "Fashion-MNIST: A novel image dataset for benchmarking machine learning algorithms," arXiv preprint arXiv:1708.07747, 2017. [arxiv.org/abs/1708.07747](https://arxiv.org/abs/1708.07747). Dataset: [github.com/zalandoresearch/fashion-mnist](https://github.com/zalandoresearch/fashion-mnist)

[4] B. Lakshminarayanan, A. Pritzel, and C. Blundell, "Simple and scalable predictive uncertainty estimation using deep ensembles," in *Advances in Neural Information Processing Systems 30 (NIPS 2017)*, 2017. [arxiv.org/abs/1612.01474](https://arxiv.org/abs/1612.01474)

[5] B. Efron, "Bootstrap methods: Another look at the jackknife," *The Annals of Statistics*, vol. 7, no. 1, pp. 1–26, 1979. [doi:10.1214/aos/1176344552](https://doi.org/10.1214/aos/1176344552)

[6] L. Breiman, "Bagging predictors," *Machine Learning*, vol. 24, no. 2, pp. 123–140, 1996. [doi:10.1007/BF00058655](https://doi.org/10.1007/BF00058655)

[7] A. Paszke et al., "PyTorch: An imperative style, high-performance deep learning library," in *Advances in Neural Information Processing Systems 32 (NeurIPS 2019)*, 2019. [arxiv.org/abs/1912.01703](https://arxiv.org/abs/1912.01703)

[8] D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization," in *3rd International Conference on Learning Representations (ICLR 2015)*, San Diego, 2015. [arxiv.org/abs/1412.6980](https://arxiv.org/abs/1412.6980)
