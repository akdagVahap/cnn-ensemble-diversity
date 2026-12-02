# Project Guide: What Every Member Needs to Know

> Preparation guide for the presentation and the questions afterwards.
> **Part A** is for everyone. **Parts B–D** go deeper into each member's own part. **Part E** is the presentation plan.
> Every number here comes from the report (`report/report_draft.md`) and the results files in `results/`.

**Team:** Member 1: Abdulvahap Akdağ (models and training) · Member 2: Akif Şenyiğit (accuracy and diversity) · Member 3: Kerem Can Baş (inference cost, report and slides)

---

## Part A: Everyone should know

### A1. The project in one minute

**The question:** if we train three copies of the same small CNN so that they make *different* mistakes and average their predictions, is the result more accurate than any one of them? And is that worth running three models instead of one?

**What we did:**
- Trained one small CNN architecture six times on Fashion-MNIST.
- **Ensemble A (seeds):** three models on the same full training set, each with a different random seed.
- **Ensemble B (bootstrap):** three models, each on a different random resample of the training set.
- Combined each ensemble by averaging the three models' predicted probabilities.
- Measured accuracy, how often the models disagree, which errors the ensemble fixes or causes, and how long inference takes.

**The headline numbers:**

| | Ensemble A (seeds) | Ensemble B (bootstrap) |
|---|---|---|
| Ensemble accuracy | **93.10%** | **92.11%** |
| Gain over its best member | **+1.13** points | **+0.59** points |
| Mean disagreement between members | 6.94% | 7.36% |
| Inference time vs. one model | ×2.98 | ×2.96 |

**The answers, one sentence each:**
- **RQ1 (Accuracy):** yes, both ensembles beat every one of their members.
- **RQ2 (Diversity):** diversity is what makes averaging work, but more diversity is not automatically better. The bootstrap ensemble disagreed more yet gained less, because its members were individually weaker.
- **RQ3 (Cost):** the ensemble takes about 3× as long. That's worth it for the seed ensemble when accuracy matters, but not for the bootstrap ensemble.

### A2. Background concepts

**CNN (convolutional neural network).** A neural network made for images.
- **Convolution layer:** slides small filters (here 3×3 pixels) over the image. Each filter learns to detect a pattern such as an edge or a texture. 32 filters produce 32 "feature maps".
- **ReLU:** sets negative values to zero. This non-linearity lets the network learn complex shapes.
- **Max-pooling (2×2):** keeps the largest value in each 2×2 block, so the image size halves (28→14→7). It makes the network cheaper and less sensitive to small shifts.
- **Fully connected (dense) layer:** connects every input to every output. It turns the feature maps into a decision.
- **Softmax:** turns the final 10 scores (logits) into 10 probabilities that sum to 1, one per class.

**Training.**
- **Loss (cross-entropy):** measures how wrong the predicted probabilities are. It is low when the model gives high probability to the true class.
- **Optimizer (Adam):** updates the weights a little after each batch to reduce the loss.
- **Learning rate (0.001):** how big each update step is.
- **Batch (128 images):** the number of images used for one update.
- **Epoch:** one full pass over the training set. We used 10.

**Training set vs. test set.** The model learns only from the training images (60,000). The test images (10,000) are never seen during training and are used once, at the end, to measure accuracy. If we tuned anything on the test set, our accuracy numbers would be too optimistic.

**Ensemble.** Several models whose predictions are combined. It helps only when the models make *different* mistakes: then, on a given image, the wrong model is outvoted by the right ones. If all models make the same mistakes, combining them changes nothing.

**Random seed.** A starting number for the random number generator. In our training it decides:
- the initial weights of the network;
- the order in which training images are shuffled into batches.

Same seed, same data and same code give the same model. A different seed gives a slightly different model.

**Bootstrap sampling.** Drawing 60,000 images *with replacement* from the 60,000 training images. Some images are picked several times and others not at all. On average about 63.2% of images are unique; the rest are repeats. (Mathematically, 1 − 1/e ≈ 0.632.) Each bootstrap sample is a slightly different dataset, so each model learns something slightly different.

**Overfitting.** When a model memorizes its training data instead of learning general patterns. Signs: high training accuracy but lower test accuracy. Our bootstrap models show this: 98.1% training accuracy but only 90.96% test accuracy, against 96.3% and 91.76% for the seed models. Seeing the same images repeatedly makes memorizing easier.

### A3. The dataset

- **Fashion-MNIST:** 70,000 grayscale images of clothing, each 28×28 pixels.
- **Official split:** 60,000 for training, 10,000 for testing; 1,000 test images per class.
- **The 10 classes:** T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot.
- **Hard classes:** Shirt, T-shirt/top, Pullover and Coat look very similar at 28×28 pixels. Most errors happen between them; Shirt is the hardest class.
- **Normalization:** pixel values are scaled to 0–1, then standardized with mean 0.2860 and standard deviation 0.3530 (the dataset's own statistics). Every model uses exactly the same normalization.

### A4. The experiment, end to end

1. **Train** six models on Google Colab (Tesla T4 GPU) with the same architecture and recipe.
2. **Save**, for each model:
   - its weights (`A1.pt` … `B3.pt`);
   - its predicted probabilities for all 10,000 test images (`probs_A1.npy` …, a 10,000 × 10 table);
   - the true labels (`test_labels.npy`).
3. **Analyze accuracy and diversity** from the saved probabilities only, so no model has to be re-run.
4. **Measure inference time** on a separate, fixed machine (an RTX 4060 GPU).
5. **Write** the report and slides.

**Ensemble A vs. B:**

| | Ensemble A | Ensemble B |
|---|---|---|
| Training data | Same full 60,000 images for all three | A different bootstrap sample for each |
| What varies | Seed (0, 1, 2): initial weights and shuffle order | Only the data (bootstrap seeds 100, 101, 102) |
| What is fixed | Data, architecture, recipe | Seed (0), architecture, recipe |

Keeping B's seed fixed means that any difference between the B models comes from the data alone.

**How the ensemble decides (probability averaging).** For each test image:
1. Each of the three models outputs 10 probabilities.
2. We average them class by class.
3. The class with the highest average wins (argmax).

*Worked example from the slides:* the true class is T-shirt.
- Model 1 says Shirt 0.55, T-shirt 0.40, which is wrong.
- Model 2 says T-shirt 0.60, Shirt 0.30.
- Model 3 says T-shirt 0.50, Shirt 0.45.
- Average: T-shirt 0.50, Shirt 0.43, so the ensemble is right.

**Why decisions were fixed in advance.** Before any training, the group wrote down every choice in `SPEC.md`: architecture, seeds, recipe, metrics, file formats. This prevents adjusting the experiment after seeing results, and it let all three of us work in parallel. Deliberately **out of scope:**
- other combining methods (voting, weighting);
- more or fewer than three models;
- hyperparameter tuning;
- other datasets or architectures;
- training-time analysis.

### A5. The results, and how to explain them

**Table 1: Accuracy (test set, %)**

| Model | A (seeds) | B (bootstrap) |
|---|---|---|
| Model 1 | 91.97 | 90.59 |
| Model 2 | 91.85 | 90.76 |
| Model 3 | 91.46 | 91.52 |
| Mean ± std | 91.76 ± 0.27 | 90.96 ± 0.50 |
| **Ensemble** | **93.10** | **92.11** |
| Gain over best member | +1.13 | +0.59 |
| Gain over mean member | +1.34 | +1.15 |

- "Points" or "pp" means *percentage points*: 93.10% − 91.97% = 1.13 points. That is 113 more correct images out of 10,000.
- We report both gains:
  - **over the best member,** because that is the fair comparison: could we just pick the best single model instead?
  - **over the mean member,** because that shows the typical improvement.

**Table 2: Diversity (% of the 10,000 test images)**

| Metric | A | B |
|---|---|---|
| Mean pairwise disagreement | 6.94 | 7.36 |
| All 3 agree / 2 vs. 1 / all differ | 89.91 / 9.45 / 0.64 | 89.27 / 10.11 / 0.62 |
| All 3 wrong | 4.05 | 4.54 |
| Corrected by the ensemble | 6.40 (640 images) | 6.46 (646) |
| Broken by the ensemble | 2.85 (285) | 3.37 (337) |
| Net effect | +3.55 (+355) | +3.09 (+309) |

- **Pairwise disagreement:** for two models, the share of images where they predict different classes. There are 3 pairs per ensemble; we report their average.
- **Corrected:** the ensemble is right, but at least one member was wrong.
- **Broken:** the ensemble is wrong, but at least one member was right.
- **Net effect** = corrected − broken.

**The key explanation (A vs. B).**
- Both ensembles correct almost the same number of images: 640 vs. 646.
- B *breaks* 52 more (337 vs. 285).
- The bootstrap members are weaker, so it happens more often that two wrong members outvote the one correct member.
- So B's extra disagreement is partly "bad" disagreement: it comes from weaker models, not from usefully different ones.
- Conclusion: **diversity helps only if each member stays accurate.**

**The ceiling.**
- 405 test images in A (454 in B) are wrong for all three members. Averaging can almost never fix these: it rescued 0 in A and 2 in B.
- Shirt, T-shirt/top, Pullover and Coat make up about 80% of them; Shirt alone accounts for 153 of the 405.
- The most Ensemble A could reach is therefore about 95.95% (the images at least one member gets right); it reaches 93.10%.

**Per class (best single model A1 → Ensemble A):**
- **Biggest gains:** Pullover +4.3, Dress +4.1, T-shirt/top +3.2.
- **Shirt** stays hardest: it went from 76.2% to 75.6%.

**Tables 3–4: Cost (RTX 4060, full test set, batch 256)**

| | A | B |
|---|---|---|
| One model | 45.3 ms | 45.5 ms |
| Ensemble (3 models, one after another) | 134.7 ms | 134.9 ms |
| Multiplier | ×2.98 | ×2.96 |
| Extra time per image | 0.0089 ms | 0.0089 ms |
| Share of best member's errors removed | 14.1% (about 1 in 7) | 7.0% |

**The verdict.**
- **Ensemble A:** worth it when accuracy matters more than speed. It removes one in seven of the best model's errors, and the extra time is tiny in absolute terms on our hardware.
- **Ensemble B:** hard to justify. It pays the same 3× cost for half the gain, and it is only 0.14 points better than the single best seed model (A1).
- **When speed matters** (high-volume serving, small devices), the 3× cost counts and one model is the better choice.

### A6. Limitations, and questions to prepare for

**Limitations:**
- one architecture;
- one dataset;
- exactly three models;
- one training run per model, so no significance test;
- models run one after another (sequential inference);
- latency measured on one machine.

**Likely questions, with short answers:**

- **Why three models, not more?**
  Three is the smallest number where a majority can outvote one wrong model, and it kept the cost comparison simple. Ensemble size was deliberately left out of scope.
- **Why average probabilities instead of majority voting?**
  Averaging uses each model's confidence, not just its top choice. A confident correct model can win against two unsure wrong ones. It also resolves the 0.6% of cases where all three models disagree, which voting can't.
- **Is a 1.13-point gain meaningful?**
  It is 113 more correct test images, and the corrected/broken counts explain it consistently. But each model was trained once, so we did not test statistical significance. The small difference between A and B in particular should be read with care.
- **Why is the multiplier slightly below 3×?**
  Some work happens once per run regardless of the number of models: looping over batches, the final argmax, collecting results. The averaging step itself costs almost nothing.
- **Why measure time on a different machine than training?**
  Colab gives different, shared GPUs from session to session, so timings would be noisy. Inference time depends only on the architecture, not on the trained weights, so a fixed local GPU gives stable, fair numbers.
- **Why did B's models have higher training accuracy but lower test accuracy?**
  They saw repeated images and fewer unique ones (about 63%), so they memorized more (overfitting).
- **Why not tune hyperparameters?**
  To keep the comparison fair and simple: every model uses the identical recipe, so differences come only from the seed or the data.
- **Could the ensemble run faster?**
  Yes: the three models could run in parallel, or be batched together. That was out of scope; we measured the simple sequential case.

---

## Part B: Member 1, Abdulvahap Akdağ (models and training)

### B1. The CNN architecture (`model.py`)

| Layer | Output shape | Parameters |
|---|---|---|
| Input image | 1 × 28 × 28 | — |
| Conv 3×3, 32 filters, padding 1 + ReLU | 32 × 28 × 28 | 1·32·9 + 32 = **320** |
| Max-pool 2×2 | 32 × 14 × 14 | 0 |
| Conv 3×3, 64 filters, padding 1 + ReLU | 64 × 14 × 14 | 32·64·9 + 64 = **18,496** |
| Max-pool 2×2 | 64 × 7 × 7 | 0 |
| Flatten | 3,136 | 0 |
| Dense 128 + ReLU | 128 | 3,136·128 + 128 = **401,536** |
| Dense 10 (logits) | 10 | 128·10 + 10 = **1,290** |
| **Total** | | **421,642** |

- **Padding 1** keeps the image size the same after each convolution.
- **Most parameters are in the first dense layer,** because it connects all 3,136 features to 128 units.
- **Softmax** is applied after the last layer, when predicting, to get probabilities.
- **There is one shared `CNN` class.** Training and the latency benchmark both import it, so saved weights always fit the model.

### B2. Data pipeline and bootstrap sampling (`data.py`)

- Loads Fashion-MNIST through torchvision, using the official 60k/10k split.
- **Transform:** converts each image to a tensor in [0, 1], then normalizes it with mean 0.2860 and std 0.3530.
- **Test loader** uses `shuffle=False`, so the saved predictions keep the original order of the 10,000 test images. Member 2 relies on this, because the rows must match the labels.
- **Bootstrap:** `make_bootstrap_indices` draws 60,000 indices with replacement using its own random generator, seeded with 100, 101 or 102. The indices are saved (`bootstrap_idx_B1.npy` …), so anyone can rebuild exactly the same training sets.
- **Training loader** gets its own seeded generator, so the shuffle order is reproducible.

### B3. Training and reproducibility (`train.py`, `config.py`, `train_colab.ipynb`)

- **`config.py`** holds every fixed setting in one place: normalization, Adam, learning rate 0.001, batch size 128, 10 epochs, and the seeds for each model.
- **`set_seed`** seeds Python's `random`, NumPy and PyTorch (CPU and GPU), so a model's seed controls all of its randomness.
- **Training loop:** for each batch, compute the cross-entropy loss, backpropagate, and take an Adam step. Loss and accuracy are logged after each epoch.
- **After training:** the model is put in evaluation mode, and softmax probabilities are computed on the test set without gradients. The test set is used only here.
- **`skip_existing`:** if a model's output files already exist, it is skipped. On Colab this means a disconnection only costs the model that was in progress.
- **The Colab notebook:** mounts Google Drive, clones the repo, prints the GPU and PyTorch version, trains all six models straight to Drive, plots the training curves, and checks that every expected file exists with the right shape.
- **`smoke_test.py`:** a quick one-epoch local run that checks file names, shapes, that probabilities sum to 1, and that a saved model loads back.

### B4. Outputs handed to the others

| File | Contents | Used by |
|---|---|---|
| `A1.pt` … `B3.pt` | Trained weights (`state_dict`) | Member 3 (timing) |
| `probs_A1.npy` … `probs_B3.npy` | 10,000 × 10 float32 probabilities, test order | Member 2 (analysis) |
| `test_labels.npy` | 10,000 true labels | Member 2 |
| `bootstrap_idx_B1.npy` … | 60,000 indices per bootstrap sample | Reproducibility |
| `training_history.json`, `training_curves.png` | Per-epoch loss and accuracy, environment | Report (Method section) |

**Why agree on formats first:** Members 2 and 3 could build their code before training finished, using these exact names and shapes.

**Numbers to remember:**
- training took about 2 minutes per model on the T4;
- final training accuracy: 96.2–96.4% (A) and 98.1–98.2% (B);
- test accuracy: 90.59–91.97%.

---

## Part C: Member 2, Akif Şenyiğit (accuracy and diversity, RQ1–RQ2)

All of this is computed in `analysis/analyze_ensembles.py` from the saved probability files. No model has to be run.

### C1. Accuracy metrics

- **Member accuracy:** the share of test images where the member's argmax equals the true label.
- **Ensemble accuracy:** the same, using the averaged probabilities.
- **Mean ± std of members:** uses the *sample* standard deviation (dividing by n − 1), because 3 models are a sample of all the models we could have trained.
- **Gain over the best member:** the honest comparison, which asks whether the ensemble beats simply choosing the best model.
- **Gain over the mean member:** the typical improvement over a randomly picked member.

Numbers: A 93.10% (+1.13 / +1.34); B 92.11% (+0.59 / +1.15).

### C2. Disagreement metrics

- **Pairwise disagreement:** for models 1–2, 1–3 and 2–3, the share of images with different predicted classes.
  - A: 6.74 / 6.86 / 7.22, mean **6.94%**.
  - B: 7.83 / 7.47 / 6.78, mean **7.36%**.
- **Agreement breakdown:** on each image, either all 3 agree, exactly 2 agree, or all 3 differ.
  - A: 89.91 / 9.45 / 0.64.
  - B: 89.27 / 10.11 / 0.62.
- **How to read it:** about 90% of images are "easy" (everyone agrees). The ensemble can only change the outcome on the remaining ~10%.

### C3. Error analysis, with example scenarios

For one test image, write ✓/✗ for each member and for the ensemble:

| Members | Ensemble | Counted as |
|---|---|---|
| ✓ ✓ ✓ | ✓ | (nothing: all right) |
| ✓ ✗ ✓ | ✓ | **Corrected** (a member was wrong, the ensemble is right) |
| ✓ ✗ ✗ | ✗ | **Broken** (a member was right, the ensemble is wrong) |
| ✗ ✗ ✗ | ✗ | **All wrong** (no averaging can help) |

- A: 640 corrected, 285 broken, **net +355**; 405 all wrong.
- B: 646 corrected, 337 broken, **net +309**; 454 all wrong.
- Corrected-to-broken ratio: 2.25 : 1 (A) vs. 1.92 : 1 (B).
- **Rare exception:** averaging rescued an "all wrong" image twice in B. Each member's top guess was wrong, but the true class was a strong second choice for all three, so it won after averaging.

### C4. Figures and per-class results

- **`rq2_disagreement_vs_gain.png`:** each ensemble's mean disagreement next to its accuracy gain. It shows that B is more diverse yet gains less.
- **`rq2_corrected_vs_broken.png`:** corrected and broken counts for A and B. It shows the gap is in the broken cases.
- **`rq2_confusion_matrices.png`:** confusion matrices for A1 and for Ensemble A.
  - In a confusion matrix, each row is a true class and each column a predicted class; the diagonal holds the correct predictions.
  - The ensemble reduces A1's confusions, for example T-shirt→Shirt drops from 92 to 62 and Pullover→Coat from 65 to 37.
  - Class gains: Pullover +4.3, Dress +4.1, T-shirt/top +3.2. Shirt stays hardest (76.2% → 75.6%).

---

## Part D: Member 3, Kerem Can Baş (inference cost, RQ3, report)

### D1. Measuring latency correctly (`benchmark/benchmark_latency.py`, `docs/timing_protocol.md`)

- **What is timed:** classifying the full 10,000-image test set with one model, and with the three-model ensemble (three forward passes plus averaging). Both use the *same code*; a single model is just an "ensemble of one", so the comparison is fair.
- **Not timed:** loading the models, and moving the test images to the GPU. They are loaded before timing starts, because these costs are the same for both and are not part of inference.
- **Warm-up (5 runs, not timed):** the first runs are slower, because the GPU initializes, picks algorithms and fills caches.
- **20 timed repetitions:** we report mean ± std. The std is tiny (under 1 ms), so the measurement is stable.
- **GPU synchronization:** GPU work runs asynchronously. Without waiting for the GPU to finish before stopping the timer, we would measure only how long it took to *queue* the work.
- **Evaluation mode without gradients:** that is how a model is used for inference.
- **Same machine, same session, batch size 256** for every measurement.
- **Untrained weights time the same as trained ones:** a CNN does the same amount of arithmetic whatever its weights are. That is why the benchmark could be built before training finished; the final run used the trained models.

### D2. Latency results

| | A | B |
|---|---|---|
| One model | 45.25 ± 0.50 ms | 45.53 ± 0.58 ms |
| Ensemble | 134.67 ± 0.99 ms | 134.92 ± 0.38 ms |
| Multiplier | 2.98× | 2.96× |
| Per image: one model / ensemble | 0.0045 / 0.0135 ms | 0.0046 / 0.0135 ms |

- **About 3×,** as expected: three forward passes instead of one.
- **Slightly below 3×,** because some fixed per-run work (looping, the final argmax) happens once, not three times.
- **A and B cost the same,** because they share the architecture.

### D3. Cost-to-benefit reasoning

- **Share of errors removed:**
  - A1 is wrong on 100 − 91.97 = 8.03% of images, and Ensemble A removes 1.13 of those points: 1.13 / 8.03 = **14.1%**, about 1 in 7.
  - For B: 0.59 / 8.48 = **7.0%**.
- **Extra time per image:** 0.0135 − 0.0045 ≈ **0.009 ms**, or about 89 ms for the whole test set.
- **Verdict:**
  - A is worth it when accuracy matters and some extra latency is fine.
  - B is not: same cost, half the gain, and only 0.14 points above the single best seed model.
  - When speed counts, one model is the better choice.
- **Absolute vs. relative cost:** 3× is the *relative* price. In absolute terms it is tiny for this small CNN, but it would matter for large models or high request volumes.

### D4. Report structure

| Section | Content | Numbers come from |
|---|---|---|
| 1 Introduction | Motivation, the three RQs | — |
| 2 Dataset and Method | Data, CNN, recipe, diversity strategies, averaging | `config.py`, `training_history.json` |
| 3 Results RQ1 | Table 1 | `results/rq1_rq2_metrics.json` |
| 4 Results RQ2 | Table 2, figures, per-class | `results/rq1_rq2_metrics.json`, `results/rq2_*.png` |
| 5 Results RQ3 | Tables 3–4, verdict | `results/latency_trained_cuda_bs256.json` |
| 6 Discussion | Why diversity helped and where it stopped helping | Sections 3–5 |
| 7 Conclusion | One answer per RQ | Sections 3–5 |

---

## Part E: Presentation plan

The course requires three sections (Introduction, Methodology, Results), each presented by a different member, and the talk must fit in **10 minutes** (timing is 20% of the grade). Slide numbers match the deck (`slides/ensemble-diversity.html`). The full script is in `docs/presenter_notes.md`.

| Slides | Section | Content | Presenter | Time |
|---|---|---|---|---|
| 1–6 | 01 Introduction | Title, the question, data, model and libraries, who did what | **Kerem Can Baş** | about 2.5 min |
| 7–10 | 02 Methodology | Flowchart of the pipeline, the two diversity strategies and the training recipe, averaging | **Abdulvahap Akdağ** | about 3 min |
| 11–17 | 03 Results | Metrics, accuracy chart, diversity table, corrected vs. broken, cost table, conclusion | **Akif Şenyiğit** | about 4 min |
| 18 | Questions | Each member answers questions about their own part; Part A6 has the likely ones | **Everyone** | after the talk |

**Handovers:**
- Kerem closes slide 6 with "Abdulvahap will now explain our method."
- Abdulvahap closes slide 10 with "Akif will now show the results."

**Rehearse together with a timer** and stay at or just under 10 minutes. Open the deck in a browser and press F11 for full screen; use the arrow keys or Space to move between slides.

**The code** is in the notebook `ensemble_diversity.ipynb`, which walks through every step with explanations and shows all results; the course requires the code in notebook form.
