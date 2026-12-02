# Project Guide: What Every Member Needs to Know

> Outline for the group's preparation before the presentation. Each section lists the topics to cover and the questions a member should be able to answer without notes.
> Status: **structure only.** Content is filled in after the report is final, and the HTML slides are built from it.

---

## Part A: Everyone should know

### A1. The project in one minute
- The research question, in one sentence.
- The setup: one CNN architecture, two ensembles of three models, Fashion-MNIST.
- The three headline numbers: ensemble accuracies (93.10% / 92.11%), gains over the best member (+1.13 / +0.59 pp), latency multiplier (about 3×).
- The one-sentence answer to each research question (RQ1, RQ2, RQ3).

### A2. Background concepts
- What a CNN is: convolution, ReLU, max-pooling, fully connected layers, softmax.
- What training means: loss (cross-entropy), optimizer (Adam), learning rate, batch, epoch.
- Training set vs. test set; why the test set is used only once.
- What an ensemble is, and why averaging several models can beat each of them.
- Random seeds: what they control (initial weights, shuffle order) and why they make models differ.
- Bootstrap sampling: drawing with replacement, and why about 63% of images are unique.
- Overfitting: why the bootstrap models have higher training accuracy but lower test accuracy.

### A3. The dataset
- Fashion-MNIST: 70,000 grayscale 28×28 images, 10 classes, 60k/10k split.
- The 10 classes, and which ones are easy to confuse (shirt, T-shirt/top, pullover, coat).
- Normalization (mean 0.2860, std 0.3530) and why it is applied the same way to every model.

### A4. The experiment, end to end
- Data → 6 trained models → saved softmax probabilities → ensemble analysis → latency benchmark → report.
- Ensemble A vs. Ensemble B: what varies and what stays fixed in each.
- Probability averaging and argmax, with a small worked example.
- Why decisions were fixed in advance (SPEC) and what was deliberately left out of scope.

### A5. Results and how to explain them
- Table 1 (accuracy), Table 2 (diversity), Tables 3–4 (cost): what each row means.
- Corrected vs. broken cases, and why they explain the difference between A and B.
- Why more disagreement did not give a bigger gain.
- The "all 3 wrong" ceiling and which classes cause it.
- The verdict: when the 3× cost is worth it, and when it is not.

### A6. Limitations and likely questions
- Single runs, one architecture, one dataset, three models, sequential inference, one machine.
- Questions to prepare for:
  - Why three models and not more?
  - Why probability averaging and not majority voting?
  - Is a 1.13 pp difference meaningful?
  - Why is the latency multiplier slightly below 3×?
  - Why were the timing runs done on a different machine than training?

---

## Part B: Member 1 (models and training)

### B1. The CNN architecture
- Each layer in `model.py`, the shape of the data after each layer (28×28 → 14×14 → 7×7), and where the 421,642 parameters come from.

### B2. Data pipeline and bootstrap sampling
- How `data.py` loads Fashion-MNIST, applies normalization and keeps the test order fixed.
- How bootstrap indices are drawn and saved, and why the B models share one init seed.

### B3. Training and reproducibility
- The training loop in `train.py`, the fixed recipe in `config.py`, and what the seeds control.
- How the Colab notebook works: Drive, skipping finished models, the final file check.

### B4. Outputs handed to the others
- What each output file contains (checkpoints, softmax probabilities, labels, bootstrap indices) and why the formats were agreed in advance.

---

## Part C: Member 2 (accuracy and diversity, RQ1–RQ2)

### C1. Accuracy metrics
- Individual, ensemble, gain over the best member, gain over the mean member; why both gains are reported.

### C2. Disagreement metrics
- Pairwise disagreement, the agreement breakdown, and how to read them.

### C3. Error analysis
- Error overlap, corrected, broken and net effect, each with a concrete example image scenario.

### C4. Figures and per-class results
- How to read the disagreement-vs-gain figure, the corrected-vs-broken figure and the confusion matrices.

---

## Part D: Member 3 (inference cost, RQ3, report)

### D1. Measuring latency correctly
- The timing protocol: warm-up runs, repetitions, GPU synchronization, data preloaded on the device, and why each matters.

### D2. Latency results
- Single vs. ensemble latency, per-image latency, and why the multiplier is about 3×.

### D3. Cost-to-benefit reasoning
- Share of errors removed, extra latency per image, and how the verdict follows from them.

### D4. Report structure
- How the sections fit together, and where each number in the report comes from.

---

## Part E: Presentation plan (filled in later)
- Slide order, who presents which part, and timing.
