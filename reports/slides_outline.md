# Presentation Plan: Low-Cost Human Activity Recognition

<!-- Planning file for the slides and recorded video. Not part of the report. -->

## Requirements (from the course instructions)

- Recorded video, **20 to 30 minutes**. Aim for about **25 minutes**.
- **Every member presents an equal share**, about 8 minutes each.
- Cover the problem and approach, the results and what they mean, what we
  accomplished, and next steps.
- The **video link goes on the title slide**. Submit the slides and the link
  together.

## Speaker Plan

These assignments are a suggestion based on who built each part. [CONFIRM]

| Part | Slides | Speaker | Time |
|---|---|---|---|
| 1. Problem, data, approach | 1–6 | Renee | 4 min |
| 2. RQ1: Classifiers and errors | 7–10 | Renee | 4.5 min |
| 3. RQ2: Features and sensors | 11–14 | Alejandro | 5 min |
| 4. CNN on raw signals | 15–16 | Alejandro | 3 min |
| 5. RQ3: Clustering and generalization | 17–20 | Lilian | 5.5 min |
| 6. Comparison, conclusion, next steps | 21–24 | Lilian | 3 min |
| | | **Total** | **about 25 min** |

## How to Read Each Slide Below

- **On the slide:** the exact text to put on the slide. Keep it this short.
- **Visual:** the figure or table to show. All figures are in `figures/`.
- **Script:** what to say. About 1 minute of speaking per slide; read it
  through once and put it in your own words.

---

## Part 1: Problem, Data, Approach (Renee)

### Slide 1: Title

**On the slide:**

> **Low-Cost Human Activity Recognition**
> How Few Features, Sensors, and Assumptions Does a Smartphone Need?
>
> Renee Jenette Dhanaraj · Lilian Kim · Alejandro Agustin
> AAI-501: Introduction to Artificial Intelligence · University of San Diego
> [Date]
>
> Video: [YouTube link] · Code: github.com/renjen/AAI501FinalTeamProject

**Visual:** None, or a small phone or walking-person icon.

**Script:** "Hi, we're Team 2: I'm Renee, and with me are Lilian and
Alejandro. Our project is about recognizing what a person is doing from
their smartphone's motion sensors, and, more importantly, how cheaply and
reliably that can be done."

### Slide 2: The Problem

**On the slide:**

> **Why activity recognition?**
> - Fitness apps: count active minutes
> - Elder care: notice someone lying down too long
>
> **The catch:** the benchmark is already ~96% accurate.
> A real app must also be:
> - **Cheap:** every feature and sensor costs battery
> - **Reliable for new people:** users are not the people it was trained on

**Visual:** Two icons side by side (fitness, elder care), or none.

**Script:** "Phones carry an accelerometer and a gyroscope, so they can tell
whether you're walking, climbing stairs, sitting, standing, or lying down.
On the dataset we used, models already reach about 96% accuracy, so
accuracy alone isn't the interesting question. An app that runs all day has
to be cheap, because every feature it computes and every sensor it leaves
on costs battery. And it has to work for people it has never seen. So we
asked: what does accuracy cost?"

### Slide 3: Research Questions

**On the slide:**

> **Three questions**
> 1. Which classifiers work best, and where do they fail?
> 2. How few features and sensors are needed?
> 3. What structure exists without labels, and how well do models work for
>    new people?

**Visual:** None. Optionally color-code the three questions and reuse the
colors on each part's slides.

**Script:** "We split the project into three questions. First, which
classifiers work best and what mistakes do they make; I'll cover that.
Second, how many features and which sensors we actually need; Alejandro
will cover that, along with a deep learning model on the raw signals.
Third, what the data looks like without labels and how well models
generalize to new people; Lilian will cover that."

### Slide 4: The Dataset

**On the slide:**

> **UCI HAR (Anguita et al., 2013)**
> - 30 volunteers, aged 19–48, phone at the waist
> - Accelerometer + gyroscope, 50 Hz
> - 10,299 windows of 2.56 s · 561 engineered features
> - 6 activities: walking, upstairs, downstairs, sitting, standing, lying
> - Official split: **21 training people / 9 test people**

**Visual:** `A_eda_class_balance.png`

**Script:** "We used the UCI Human Activity Recognition dataset. Thirty
people wore a phone on their waist and did six activities. The signals were
cut into windows of 2.56 seconds, and each window comes with 561
pre-computed features, such as means, energies, and frequency measures. As
the chart shows, the six classes are roughly balanced. The dataset comes
with an official split: 21 people for training and 9 different people for
testing."

### Slide 5: What the Data Looks Like

**On the slide:**

> **Moving vs. still is easy. Sitting vs. standing is not.**

**Visual:** `A_eda_pca.png` (large). Backup: `B_raw_signal_examples.png`.

**Script:** "Here is the data projected onto its first two principal
components. The moving activities and the still activities form two clearly
separate groups. But inside the still group, sitting and standing sit almost
on top of each other. Keep this in mind, because this overlap shows up in
every result we'll present."

### Slide 6: How We Evaluated

**On the slide:**

> **Our key design choice: always test on new people**
> - Cross-validation: 5 folds, **grouped by person**
> - Metric: **macro F1** (every activity counts equally)
> - Feature selection repeated **inside each fold**
> - Test set (9 people) used **once**, at the end

**Visual:** A simple diagram: 21 training people split into 5 colored
groups, plus a separate box of 9 test people.

**Script:** "Our main contribution is the experimental design, not a new
algorithm. Every comparison holds out whole people, so a model is never
tested on someone it trained on. We report macro F1 so the harder classes
count as much as the easy ones. When we select features, we redo the
selection inside every fold so it never peeks at the validation people. And
we only touched the 9 test people once, at the very end."

## Part 2: RQ1, Classifiers (Renee)

### Slide 7: Eight Classifiers Compared

**On the slide:**

> **RQ1: Which classifiers work best?**
> - Top 4 nearly tied in cross-validation (~0.93 macro F1)
> - Differences < fold-to-fold variation (~0.04)
> - Naive Bayes worst (0.672): features are highly correlated

**Visual:** `A_baseline_cv.png`

**Script:** "We started with eight classifiers at default settings: logistic
regression, k-nearest neighbors, a decision tree, a random forest, linear and
RBF SVMs, gradient boosting, and naive Bayes. Four of them were essentially
tied at about 0.93 macro F1. Their differences were smaller than the
variation between folds, which comes from which people end up in each fold.
Naive Bayes did worst because it assumes features are independent, and
many of ours are near-copies of each other."

### Slide 8: Tuning and Final Result

**On the slide:**

> **Winner: linear SVM (C = 0.1)**
> ## Test accuracy 96.2% · macro F1 0.963
>
> | Model | CV F1 (default → tuned) | Test F1 |
> |---|---|---|
> | Linear SVM | 0.930 → 0.936 | **0.963** |
> | Logistic regression | 0.933 → 0.934 | 0.950 |
> | RBF SVM | 0.922 → 0.932 | 0.956 |
> | Gradient boosting | 0.933 → 0.935 | 0.938 |

**Visual:** The table above, or `A_final_comparison.png`.

**Script:** "We tuned the top four with grid search. Tuning added less than
one point. The linear SVM had the best cross-validation score, so we chose
it, and on the nine test people it reached 96.2% accuracy and a macro F1 of
0.963. Simple linear models beat the tree ensembles, which tells us the
engineered features already make the classes nearly linearly separable."

### Slide 9: Where It Fails

**On the slide:**

> **68% of errors: sitting ↔ standing**
> - 76 of 112 test errors
> - Same pattern in every model, so it's the data, not the algorithm

**Visual:** `A_confusion_matrix.png` (large; circle the sitting/standing
cells).

**Script:** "Here's the confusion matrix. Walking, stairs, and lying are
almost perfect. Of the 112 errors, 76 are sitting and standing confused with
each other, mostly sitting predicted as standing. Every classifier we tried
made the same mistake, so this is a property of the data, not of one
algorithm."

### Slide 10: Why Sitting vs. Standing Is Hard

**On the slide:**

> - Only **6 of 561** features separate them strongly (hip tilt)
> - **2 test people** caused 45 of the 76 errors
> - A specialist sit/stand model barely helped (96.2% → 96.4%)

**Visual:** `A_sit_stand_by_subject.png`. Backup:
`A_sit_stand_distributions.png`.

**Script:** "When you sit or stand, a waist-mounted phone is almost still in
both cases. The only real clue is the slight tilt of the hips, which shows up
in a handful of gravity features. And the problem is concentrated: two test
people caused most of these errors. We even built a separate model just for
sitting versus standing, and it barely helped. So the model is accurate
overall. Alejandro will now look at how much of it we actually need."

## Part 3: RQ2, Features and Sensors (Alejandro)

### Slide 11: Three Ways to Rank Features

**On the slide:**

> **RQ2: How few features do we need?**
> - Mutual information (filter)
> - Random forest importance (embedded)
> - L1 logistic regression (embedded)
> - RFECV (wrapper)
>
> Only **2 features** appear in all three top-20 lists.

**Visual:** `B_top20_overlap.png`

**Script:** "Computing 561 features on a phone is expensive, so we ranked
them with three methods. Mutual information scores each feature on its own.
Random forest importance and L1 regularization select features through a
model. We also used recursive feature elimination. The methods agreed on the
kind of feature that matters, gravity and body motion, but not on the exact
list: only two features made all three top-20 lists."

### Slide 12: Accuracy vs. Number of Features

**On the slide:**

> **50 features (9%) ≈ all 561**
> - L1, 20 features: 0.919 (RF 0.870, MI 0.819)
> - L1, 50 features: **0.930** vs 0.936 for all 561
> - RFECV: 121 features, 0.944 (best overall)

**Visual:** `B_accuracy_vs_features.png` (large)

**Script:** "This curve shows cross-validated macro F1 as we add features in
each method's order. L1 is clearly best at small budgets. With just 20
features it reaches 0.919, while the other two are far behind, because they
pick near-duplicates of the same feature. With 50 L1 features we are within
one point of using all 561. RFECV found a 121-feature set that is slightly
better than using everything, but it took minutes instead of seconds."

### Slide 13: Selection Beats PCA

**On the slide:**

> **PCA: worse, and saves no work**
> - Lower F1 than feature selection at every small budget
> - Still needs all 561 features computed on the phone

**Visual:** `B_pca_vs_selection.png`

**Script:** "A common alternative is PCA, which compresses features instead
of picking them. It did worse than L1 selection at every small budget. And
there's a practical problem: to compute principal components, the phone
still has to compute all 561 features first, so it saves no battery at all."

### Slide 14: Which Sensor Do We Need?

**On the slide:**

> **Test macro F1**
> | Setup | F1 |
> |---|---|
> | Both sensors, 561 features | 0.963 |
> | Top 50 features | 0.942 |
> | **Accelerometer only** | **0.912** |
> | Accelerometer, top 30 | 0.889 |
> | Gyroscope only | 0.831 |
>
> 50 features: **98% of the score, ~28× faster to train**

**Visual:** `B_sensor_comparison.png` or `B_final_comparison.png`.

**Script:** "On the test set, the 50-feature model kept 98% of the full
score and trained about 28 times faster. We also asked which sensor to keep.
The gyroscope uses more power, and dropping it costs only about five points:
the accelerometer alone reaches 0.912. The gyroscope alone is much worse, at
0.831. So if you have to turn a sensor off, turn off the gyroscope."

## Part 4: CNN on Raw Signals (Alejandro)

### Slide 15: Can a CNN Skip Feature Engineering?

**On the slide:**

> **1D CNN on raw signals**
> - Input: 9 signal channels × 128 time steps
> - Conv(32) → Pool → Conv(64) → Global pool → Dropout → 6 classes
> - 12,166 parameters
> - Early stopping on 5 held-out people · 3 random seeds

**Visual:** `C_cnn_training_curves.png`, or a simple box diagram of the
layers.

**Script:** "All of this relies on 561 hand-designed features. A deep
network can learn its own features from the raw signals, so we trained a
small one-dimensional CNN on the nine raw sensor channels. It has two
convolution layers and about 12,000 parameters. We stopped training early
based on five held-out training people, and averaged over three random
seeds."

### Slide 16: CNN Results

**On the slide:**

> **CNN: 0.902 macro F1, 6 points below the linear SVM**
> - Accelerometer only: 0.903 (no loss)
> - Same sitting ↔ standing weakness

**Visual:** `C_cnn_vs_features.png`. Backup: `C_cnn_confusion_matrix.png`.

**Script:** "The CNN reached 0.902, six points below the linear SVM on the
engineered features. Interestingly, it did just as well with only the
accelerometer. With only 21 training people and a small, untuned network,
it didn't learn what the engineered features capture, like separating
gravity from body motion. And it made the same sitting and standing
mistakes. So engineered features win here. But how well do any of these
models work for someone new? Lilian will cover that."

## Part 5: RQ3, Clustering and Generalization (Lilian)

### Slide 17: Clustering Without Labels

**On the slide:**

> **RQ3: What structure exists without labels?**
> - K-means, Gaussian mixture, Ward agglomerative
> - Moving vs. still: **ARI 0.9995** (almost perfect)
> - Six activities: **ARI 0.474** (partial)

**Visual:** `C_cluster_vs_activity.png`. Backup: `C_cluster_pca_scatter.png`
or `C_elbow_silhouette.png`.

**Script:** "We first asked what the data looks like with no labels at all.
We tried k-means, Gaussian mixtures, and agglomerative clustering. The
clusters split moving from still activities almost perfectly, with an
adjusted Rand index of 0.9995. But they only partly recover the six
activities, with an index of 0.474, because sitting and standing, and the
three walking types, blend together. So labels are still needed for the
fine-grained activities."

### Slide 18: Accuracy Varies a Lot by Person

**On the slide:**

> **Who matters more than which model**
> - Test people: 85.4% to 99.7%
> - Leave-one-person-out: mean 94.0%
> - Worst: subject 14 at **68.7%**, subject 16 at 76.8%

**Visual:** `C_loso.png`. Backup: `C_per_subject_test.png`.

**Script:** "Next, we trained on everyone except one person, tested on that
person, and repeated this for all 30. The average was 94%, but look at the
spread: most people are above 95%, while subject 14 is under 70%. The best
classifiers differed by about one point; people differ by up to 30. Who the
model is used on matters more than which model you pick."

### Slide 19: The Leakage Experiment

**On the slide:**

> **Random split vs. split by person (5 seeds)**
> | Model | Random | By person | Inflation |
> |---|---|---|---|
> | Linear SVM | 0.985 | 0.937 | **+4.8 pts** |
> | 5-NN | 0.961 | 0.864 | **+9.7 pts** |

**Visual:** `C_leakage.png`

**Script:** "Many projects split windows at random. We tested what that
does. With a random split, windows from the same person end up in both
training and test. The linear SVM scored almost five points higher than
with a person-based split, and k-nearest neighbors almost ten points
higher."

### Slide 20: Why Leakage Matters

**On the slide:**

> - Random splits let the model **recognize the person**, not the activity
> - kNN is hurt most: it relies on near-identical examples
> - Results from random splits **can't be compared** with person-based ones

**Visual:** A simple diagram: the same person's windows on both sides of the
train/test line, marked with a warning.

**Script:** "Why? Consecutive windows from the same person are nearly
identical, so with a random split the model can partly recognize the person
instead of the activity. kNN suffers most because it works by finding the
closest example. The lesson is that a random-split score overstates how well
an app will work for a new user, and it can't be compared with person-based
results."

## Part 6: Comparison, Conclusion, Next Steps (Lilian)

### Slide 21: How We Compare With Published Work

**On the slide:**

> | Study | Input | Split | Result |
> |---|---|---|---|
> | Anguita et al. (2013), SVM | 561 features | Official | Accuracy 96% |
> | Kholifah et al. (2026), L1 logistic | ~170 features | By person | F1 0.951 |
> | Yin et al. (2026), LightHARNet | Raw signals | Official | F1 0.954 |
> | Wu et al. (2026), DMSCNet | Raw signals | Official | F1 0.977 |
> | Kang et al. (2024), ResNet | Raw signals | **Random** | Accuracy 96.7% |
> | **Ours: linear SVM** | 561 features | Official | **F1 0.963** |
> | **Ours: 50 features** | 50 features | Official | **F1 0.942** |

**Visual:** The table above.

**Script:** "Here's how we compare with published work. Our linear SVM
matches the original benchmark. Kholifah and colleagues also found L1
selection works well, but kept about 170 features; we got close with 50.
Purpose-built deep networks do better on raw signals, so our CNN gap is a
limit of our small architecture. And Kang and colleagues used a random
split, which our experiment shows adds about five points. Our goal was not a
new best score, but a fair comparison of what accuracy costs."

### Slide 22: Conclusions

**On the slide:**

> 1. A **linear SVM** on engineered features: accurate (0.963) and cheap
> 2. **50 features** or the **accelerometer alone** are practical low-power
>    options
> 3. **Always test on new people**: random splits inflate scores 5–10 points
> 4. **Sitting vs. standing** is the main unsolved problem

**Visual:** None, or one small icon per point.

**Script:** "To sum up. A simple linear SVM is accurate and cheap. For a
low-power app, 50 features or the accelerometer alone keep most of the
accuracy. Evaluation must hold out whole people, or scores are inflated by
five to ten points. And sitting versus standing remains the main problem,
for every method we tried."

### Slide 23: Limitations and Next Steps

**On the slide:**

> **Limitations**
> - 30 adults aged 19–48, phone at the waist only
> - No direct battery measurements
> - Coarse tuning; CNN not tuned
>
> **Next steps**
> - Measure battery use on a real phone
> - Test with older adults and other phone positions
> - Try attention or multi-scale deep models
> - Add a sensor or features to separate sitting from standing

**Visual:** None.

**Script:** "Our study has limits. The data come from 30 young and
middle-aged adults with the phone at the waist, which isn't how most
elder-care users carry a phone. We measured cost as features, sensors, and
training time, not actual battery use. Next, we'd measure battery on a real
phone, test with older adults and other phone positions, try stronger deep
models, and look for extra information to finally separate sitting from
standing."

### Slide 24: Thank You

**On the slide:**

> **Thank you! Questions?**
> Renee Jenette Dhanaraj · Lilian Kim · Alejandro Agustin
> github.com/renjen/AAI501FinalTeamProject

**Visual:** None.

**Script:** "Thank you for watching. All of our code and notebooks are in
the GitHub repository linked here."

---

## Tips

- One idea per slide. The figure is the main content; the detail goes in
  what you say.
- Make the key number on each slide big and bold.
- Use the same three colors for the three research questions throughout.
- If you run over time, drop slides 5, 13, and 20 first. If you're short,
  show the backup figures.
- Rehearse the handoff lines at the end of slides 10 and 16 so the video
  flows between speakers.
