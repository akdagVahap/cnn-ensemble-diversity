# Presenter Notes

> Slide-by-slide notes for the 10-minute talk (`slides/ensemble-diversity.html`).
> The course requires three sections (**Introduction**, **Methodology**, **Results**), each presented by a different member.
> For each slide:
> - **On screen:** what the audience sees;
> - **Say:** a suggested script in plain spoken English. Don't read it word for word; know the points.
> - **Point at:** the one thing to direct attention to;
> - **If asked:** short answers to likely questions.
>
> Background for every concept is in `docs/project_guide.md` (Turkish: `docs/project_guide_tr.md`).

| Section | Slides | Presenter | Time |
|---|---|---|---|
| 01 Introduction | 1–6 | **Kerem Can Baş** | about 2.5 min |
| 02 Methodology | 7–10 | **Abdulvahap Akdağ** | about 3 min |
| 03 Results | 11–17 | **Akif Şenyiğit** | about 4 min |
| Questions | 18 | Everyone | after the 10 minutes |

**The time limit is part of the grade (20%).** Rehearse with a timer and stay at or just under 10 minutes.

**Running the deck:**
- Open the file in a browser and press **F11** for full screen.
- **→ / Space:** next slide. **←:** previous slide.
- **Don't press `E`** during the talk: it switches on text editing.

---

## 01 Introduction: Kerem Can Baş (slides 1–6, about 2.5 min)

### Slide 1: Title
- **Say:** "Hello, we are Abdulvahap, Akif and Kerem. Our project asks whether combining several neural networks that make different mistakes gives a better classifier, and whether it's worth the extra cost."

### Slide 2: Section 01, Introduction
- **Say:** "I'll introduce the data, the model, the libraries and who did what." (Move on quickly.)

### Slide 3: The question
- **On screen:** "Can three models that make different mistakes beat each one?" with three questions: Accuracy, Diversity, Cost.
- **Say:** "If three models make different mistakes, the one wrong model on an image can be outvoted by the two right ones. We ask three questions. Does each ensemble beat every one of its members? Do the models really make different mistakes, and does that explain the gain? And since three models take three times as long to run, is the gain worth it?"

### Slide 4: Data
- **On screen:** 70,000 images, 28×28, 10 classes, 60k/10k split; the class names with four in red.
- **Say:** "We used Fashion-MNIST: 70,000 small grayscale clothing images in 10 classes, with the official split of 60,000 for training and 10,000 for testing. The four red classes look alike at this size, and that's where most mistakes happen."
- **Point at:** the red classes.

### Slide 5: Model and libraries
- **On screen:** the CNN as blocks (421,642 parameters); five library tiles.
- **Say:** "All six models are the same small CNN: two convolution blocks with ReLU and max-pooling, a dense layer of 128 units, and a softmax over the 10 classes. We built it in PyTorch, loaded the data with torchvision, did the ensembling and metrics with NumPy, the figures with Matplotlib, and trained in a Jupyter notebook on Google Colab's T4 GPU."
- **If asked:**
  - *Why so small?* Six models had to train quickly, and a small model keeps the comparison simple.

### Slide 6: Who did what
- **On screen:** three cards, one per member.
- **Say:** "Abdulvahap built the data pipeline and the model and trained all six models. Akif did the accuracy and diversity analysis. I planned the project, measured the inference time, and put together the report and presentation. Abdulvahap will now explain our method."
- **Handover** to Abdulvahap.

---

## 02 Methodology: Abdulvahap Akdağ (slides 7–10, about 3 min)

### Slide 7: Section 02, Methodology
- **Say:** "I'll walk through our method step by step."

### Slide 8: The pipeline (flowchart)
- **On screen:** eight steps in two rows, connected by arrows.
- **Say:** "Here is the whole process.
  - First we load Fashion-MNIST and normalize it.
  - Second, we create diversity in two ways, which I'll explain next.
  - Third, we train six CNNs on a Colab T4 GPU.
  - Fourth, we save each model's weights and its predicted probabilities for all 10,000 test images.
  - Everything after that works only from those saved files: we average the probabilities for each ensemble, measure accuracy, measure diversity, and finally time one model against the ensemble on a fixed GPU."
- **Point at:** follow the arrows from step 1 to step 8.

### Slide 9: Two ways to make the models differ
- **On screen:** black panel "Different seeds" (A); red panel "Different data" (B); the training recipe below.
- **Say:** "Ensemble A: all three models see exactly the same 60,000 images, but each starts from a different random seed, which sets the starting weights and the shuffle order. Ensemble B: we fix the seed and change the data. Each model trains on a bootstrap sample, 60,000 images drawn with replacement, so only about 63% are unique. Every model uses the same recipe: cross-entropy loss, Adam with learning rate 0.001, batches of 128, 10 epochs, and no tuning."
- **If asked:**
  - *Why 63%?* Drawing n times with replacement from n items leaves about 1 − 1/e ≈ 63.2% unique.

### Slide 10: Combining by averaging
- **On screen:** three models' probabilities for Shirt vs. T-shirt, and their average.
- **Say:** "Each model outputs a probability for every class, and the ensemble averages them. Here the true class is T-shirt. Model 1 wrongly says shirt, but after averaging T-shirt wins, 0.50 to 0.43. Akif will now show the results."
- **Point at:** "Says: Shirt ✗", then the average column.
- **Handover** to Akif.

---

## 03 Results: Akif Şenyiğit (slides 11–17, about 4 min)

### Slide 11: Section 03, Results
- **Say:** "Here are our results, with the metrics, tables and graphs."

### Slide 12: The metrics we used
- **On screen:** four metric definitions.
- **Say:** "We used four metrics. Accuracy, and the ensemble's gain over its best member. Pairwise disagreement: how often two members predict different classes. Corrected versus broken: images the ensemble fixes, versus images it gets wrong although a member was right. And the latency multiplier: how much slower the ensemble is than one model."

### Slide 13: Both ensembles beat every member
- **On screen:** bar chart of all six models and both ensembles; +1.13 and +0.59.
- **Say:** "Both ensembles beat every one of their members. The seed ensemble reaches 93.10%, 1.13 points above its best member. The bootstrap ensemble reaches 92.11%, 0.59 points above its best member."
- **Point at:** the two solid ensemble bars.
- **Note:** the axis starts at 89% to make the differences visible.

### Slide 14: B disagrees more, but gains less
- **On screen:** the diversity table; red callout "Why? Weaker members."
- **Say:** "The bootstrap models disagree more, 7.36% against 6.94%, and both ensembles correct about the same share of images. But B breaks more: 3.37% against 2.85%. The reason is on the right: the bootstrap models overfit the repeated images, so they're weaker on the test set, and a weak majority outvotes the correct member more often."

### Slide 15: Averaging fixes far more than it breaks
- **On screen:** corrected, broken and net bars for A and B.
- **Say:** "In image counts: A fixes 640 and breaks 285, for a net gain of 355. B fixes 646 but breaks 337, so its net gain is only 309."

### Slide 16: Three models, three times the time
- **On screen:** the cost table; callout "Worth it for A, not B".
- **Say:** "On a fixed RTX 4060, one model needs about 45 milliseconds for the whole test set, and the ensemble about 135: almost exactly three times as long. For A, that buys 1.13 points, removing one in seven of the best model's errors, for only 0.009 milliseconds extra per image. B pays the same cost for half the gain."
- **If asked:**
  - *Why slightly below 3×?* Some fixed work happens once, not three times.

### Slide 17: Conclusion
- **Say:** "To sum up: both ensembles beat every member. Averaging fixes far more than it breaks, but more disagreement didn't mean more gain, because the bootstrap members were weaker. The ensemble costs about three times the inference time: worth it for the seed ensemble when accuracy matters, not for the bootstrap one. Diversity helps, if the members stay strong. Thank you."

---

## Everyone: questions (slide 18)

| Question is about | Answers |
|---|---|
| Data, the CNN, training, seeds, bootstrap, Colab | Abdulvahap |
| Accuracy, disagreement, corrected/broken, classes, figures | Akif |
| Timing, cost, the verdict, the report, the project plan | Kerem |

- The most likely questions and their short answers are in `docs/project_guide.md`, Part A6.
- **If you don't know an answer,** say so and hand over to the member who did that part.

---

## Before the talk: checklist

- ☐ One full rehearsal together **with a timer**: 10 minutes at most.
- ☐ The deck opens on the presentation computer. It works offline: the fonts are built into the file.
- ☐ Each presenter knows their first sentence and their handover line.
- ☐ Each presenter can explain without notes:
  - Kerem: what the project asks and who did what;
  - Abdulvahap: the pipeline and what a bootstrap sample is;
  - Akif: why B disagrees more but gains less.
