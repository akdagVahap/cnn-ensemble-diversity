# Presenter Notes

> Slide-by-slide notes for the talk (`slides/ensemble-diversity.html`).
> For each slide:
> - **Presenter** and rough time;
> - **On screen:** what the audience sees;
> - **Say:** a suggested script in plain spoken English. Don't read it word for word; know the points.
> - **Point at:** the one thing to direct attention to;
> - **If asked:** short answers to likely questions.
>
> Background for every concept is in `docs/project_guide.md` (Turkish: `docs/project_guide_tr.md`).

**Total:** 20 slides, about 15 minutes, plus questions.

**Running the deck:**
- Open the file in a browser and press **F11** for full screen.
- **→ / Space:** next slide. **←:** previous slide.
- **Don't press `E`** during the talk: it switches on text editing.

---

## Kerem Can Baş: opening (slides 1–2, about 1.5 min)

### Slide 1: Title
- **On screen:** "Does model diversity make ensembles better?", the team names, a red panel with 93.10%.
- **Say:** "Hello, we are Abdulvahap, Akif and Kerem. Our project asks a simple question: if we combine several neural networks that make different mistakes, do we get a better classifier, and is it worth the extra cost? The number on the right, 93.10%, is our best ensemble's accuracy. By the end you'll see where it comes from and what it costs."
- **Point at:** the 93.10%.

### Slide 2: The idea
- **On screen:** "Three models that make different mistakes can outvote each other's errors."
- **Say:** "Here's the intuition. If three models make *different* mistakes, then on any given image the one wrong model can be outvoted by the two right ones. But there's a catch: three models take three times as long to run. So we look at both sides: how much accuracy do we gain, and what does it cost? Abdulvahap will explain how we set up the experiment."
- **Handover** to Abdulvahap.

---

## Abdulvahap Akdağ: setup (slides 3–7, about 4 min)

### Slide 3: Fashion-MNIST
- **On screen:** 70,000 images; 28×28; 10 classes; 60k/10k split; the class names, with four in red.
- **Say:** "We used Fashion-MNIST: 70,000 small grayscale images of clothing, 28 by 28 pixels, in 10 classes. We kept the official split: 60,000 images for training and 10,000 for testing. The test images are never seen during training. The four classes in red, T-shirt, pullover, coat and shirt, look very similar at this resolution, and that's where most mistakes happen."
- **Point at:** the red classes.
- **If asked:**
  - *Why this dataset?* It's small enough to train many models quickly, and its similar classes give the models room to disagree.

### Slide 4: The model
- **On screen:** the CNN as a row of blocks; 421,642 parameters; Adam, learning rate 0.001, batch 128, 10 epochs, T4 GPU.
- **Say:** "All six models use the same small CNN. The image goes through two convolution blocks, each with ReLU and max-pooling, which shrink it from 28 to 14 to 7 pixels. Then a dense layer of 128 units and a final layer gives one probability per class. That's about 420 thousand parameters. Every model was trained the same way: Adam optimizer, learning rate 0.001, batches of 128, 10 epochs, on a T4 GPU in Google Colab. We didn't tune anything; only the source of randomness changes."
- **Point at:** the block diagram, left to right.
- **If asked:**
  - *Why so small?* Six models had to train quickly, and a small model keeps the comparison simple.
  - *Most parameters?* The first dense layer: 3,136 × 128.

### Slide 5: Two ways to make the models differ
- **On screen:** black panel "Different seeds" (Ensemble A); red panel "Different data" (Ensemble B).
- **Say:** "We built two ensembles of three models each.
  - In Ensemble A, all three models see exactly the same 60,000 images, but each starts from a different random seed. The seed sets the starting weights and the order the images are shuffled in.
  - In Ensemble B, we fix the seed and change the data instead. Each model gets a bootstrap sample: 60,000 images drawn *with replacement*. That means only about 63% of the images are unique, and the rest are repeats.

  So A varies the randomness, and B varies the data."
- **Point at:** the two panel titles.
- **If asked:**
  - *Why 63%?* When you draw n times with replacement from n items, the expected unique share is 1 − 1/e ≈ 63.2%.

### Slide 6: Averaging the probabilities
- **On screen:** three small bar charts (Model 1, 2, 3) and their average, for Shirt vs. T-shirt.
- **Say:** "How do three models make one decision? Each model outputs a probability for every class, and we simply average them. In this example the true class is T-shirt. Model 1 is wrong: it says shirt, at 0.55. Models 2 and 3 are right. After averaging, T-shirt has 0.50 and shirt 0.43, so the ensemble gets it right. Model 1's mistake is outvoted."
- **Point at:** "Says: Shirt ✗" under Model 1, then the average column.
- **If asked:**
  - *Why not majority vote?* Averaging also uses how confident each model is, and it handles cases where all three disagree.

### Slide 7: Three questions
- **On screen:** 01 Accuracy, 02 Diversity, 03 Cost.
- **Say:** "So we ask three questions. First, accuracy: does each ensemble beat every one of its members? Second, diversity: do the models really make different mistakes, and does that explain the gain? Third, cost: is the gain worth the extra time? Akif will present the first two."
- **Handover** to Akif.

---

## Akif Şenyiğit: accuracy and diversity (slides 8–14, about 5 min)

### Slide 8: Section "01 Accuracy"
- **Say:** "Let's start with accuracy." (Move on quickly.)

### Slide 9: Both ensembles beat every member
- **On screen:** a bar chart of all six models and both ensembles; +1.13 and +0.59 on the right.
- **Say:** "Here are all six models and the two ensembles, on the 10,000 test images. The light bars are the single models; the solid bars are the ensembles. Both ensembles beat every one of their members. The seed ensemble reaches 93.10%, 1.13 points above its best member. The bootstrap ensemble reaches 92.11%, 0.59 points above its best member. Notice also that the bootstrap models, the red ones, are individually weaker than the seed models."
- **Point at:** the two solid ensemble bars, then +1.13 / +0.59.
- **Note:** the axis starts at 89% to make the differences visible. Say so if anyone asks about the scale.
- **If asked:**
  - *Is 1.13 points a lot?* It's 113 more correct images out of 10,000, about one in seven of the best model's errors. Each model was trained once, so we didn't run a significance test.

### Slide 10: Section "02 Diversity"
- **Say:** "So the ensembles help. But why, and why does A help more than B?"

### Slide 11: They disagree on ~7% of images
- **On screen:** 6.94% (A) and 7.36% (B), with tables of agreement.
- **Say:** "We first measured how often two models disagree. On average, two seed models predict different classes on 6.94% of test images; two bootstrap models on 7.36%. So the bootstrap models disagree *more*. In both cases, all three agree on about 90% of images: those are the easy ones, where averaging can't change anything. The ensemble only makes a difference on the other 10%."
- **Point at:** the two big percentages.

### Slide 12: More disagreement, but less gain
- **On screen:** bars for corrected, broken and net, for A and B.
- **Say:** "If B disagrees more, why does it gain less? We split the images into two kinds:
  - *Corrected:* the ensemble is right even though at least one member was wrong.
  - *Broken:* the ensemble is wrong even though at least one member was right.

  Both ensembles correct almost the same number of images: 640 and 646. But B breaks 337 images against A's 285. So B's net gain is smaller: 309 against 355."
- **Point at:** the two "Broken" bars.

### Slide 13: Why? The bootstrap models are weaker
- **On screen:** seed models 96.3% training / 91.76% test; bootstrap models 98.1% / 90.96%.
- **Say:** "The reason is the members' own quality. Because the bootstrap models see repeated images, they memorize more: higher training accuracy, but lower test accuracy. That's overfitting. When the members are weaker, it happens more often that two wrong models outvote the one correct model. So the lesson is: diversity only helps if each member stays accurate."
- **Point at:** 98.1% vs. 90.96% in the red panel.

### Slide 14: 4% of images no average can fix
- **On screen:** 405 images wrong for all three members (A), with a class breakdown bar; per-class gains on the right.
- **Say:** "There's also a limit. 405 test images, about 4%, are wrong for all three seed models, and averaging can't fix them. Most are shirts, T-shirts, pullovers and coats; shirts alone are 153 of them. On the right you can see where the ensemble did help: pullover, dress and T-shirt gained between 3 and 4.3 points each, but shirt stayed the hardest class. So averaging helps, but what does it cost? Kerem will answer that."
- **Point at:** the red Shirt segment, then the Shirt row (−0.6).
- **Handover** to Kerem.

---

## Kerem Can Baş: cost and conclusion (slides 15–19, about 4 min)

### Slide 15: Section "03 Cost"
- **Say:** "Now the price of these gains."

### Slide 16: Three models, three times the time
- **On screen:** latency bars: single 45.3 / 45.5 ms, ensemble 134.7 / 134.9 ms; ×2.98 / ×2.96; +0.009 ms per image.
- **Say:** "We measured how long it takes to classify all 10,000 test images on one fixed GPU, an RTX 4060. We ran 5 warm-up runs first, then averaged 20 timed runs. One model takes about 45 milliseconds; the three-model ensemble, running one model after another, about 135. That's almost exactly three times as long. The averaging step itself costs practically nothing. Per image, that's only 0.009 milliseconds extra."
- **Point at:** the ×2.98 / ×2.96.
- **If asked:**
  - *Why slightly below 3?* Some fixed work, like the loop and the final decision, happens once, not three times.
  - *Why not on Colab?* Colab GPUs vary between sessions; a fixed local GPU gives stable numbers. Timing doesn't depend on the trained weights, only on the architecture.

### Slide 17: Is the extra cost worth it?
- **On screen:** black panel "Yes, when accuracy matters" (A); red panel "Hard to justify" (B).
- **Say:** "So, is it worth it?
  - For the seed ensemble, yes, when accuracy matters: for 3× the time, it removes about one in seven of the best model's errors, and in absolute terms the extra time is tiny.
  - The bootstrap ensemble is hard to justify. It pays the same 3× cost for half the gain, and it's only 0.14 points better than our single best seed model.
  - And if every millisecond counts, for example when serving many requests or running on a small device, one well-trained model is the better choice."
- **Point at:** the two panel titles.

### Slide 18: Limitations
- **On screen:** six tiles: one architecture, one dataset, three models, one run each, sequential only, one machine.
- **Say:** "Some limits. We tested one architecture on one dataset, with exactly three models, each trained once, so we didn't test statistical significance. We ran the models one after another, and measured time on one machine. Different choices could change both the gains and the costs."

### Slide 19: Conclusion
- **On screen:** 01 Accuracy, 02 Diversity, 03 Cost, each with its answer.
- **Say:** "To sum up:
  - Both ensembles beat every member: 93.10% and 92.11%.
  - Averaging fixes far more than it breaks, but more disagreement didn't mean more gain, because the bootstrap models were weaker.
  - And the ensemble costs about three times the inference time: worth it for the seed ensemble when accuracy matters, not for the bootstrap one.

  In one line: diversity helps, if the members stay strong."
- **Point at:** the slide title.

---

## Everyone: questions (slide 20)

- **On screen:** "Thank you. Questions?"
- **Kerem says:** "Thank you for listening. We're happy to take questions."
- **Who answers what:**

| Question is about | Answers |
|---|---|
| Data, the CNN, training, seeds, bootstrap, Colab | Abdulvahap |
| Accuracy, disagreement, corrected/broken, classes, figures | Akif |
| Timing, cost, the verdict, the report | Kerem |

- The most likely questions and their short answers are in `docs/project_guide.md`, Part A6. Everyone should read that section before the talk.
- **If you don't know an answer,** say so and hand over: "Abdulvahap trained the models, he can answer that best." It's better than guessing.

---

## Before the talk: checklist

- [ ] Everyone has read Part A of the project guide, and their own Part B, C or D.
- [ ] One full rehearsal together, with a timer. Target: about 15 minutes.
- [ ] The deck opens on the presentation computer. It works offline: the fonts are built into the file.
- [ ] Each presenter knows the first sentence of their first slide and their handover line.
- [ ] Each presenter can explain, without notes:
  - why B disagrees more but gains less (Akif);
  - what a bootstrap sample is (Abdulvahap);
  - why the cost is about 3× (Kerem).
