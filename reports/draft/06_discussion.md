# Discussion

## What the Results Say Together

The three research questions point to one conclusion: **on this dataset,
who the model is used on matters more than which model is used.** The four
best classifiers differed by about one point of macro F1, but accuracy
differed by up to 30 points between people. The same weak spot, sitting
versus standing, appeared in every classifier, in the reduced feature sets,
in the clusters, and in the CNN. It is a limit of what a waist-mounted phone
can sense for some people, not a weakness of any one algorithm.

For a product, the results support a cheap design. A linear SVM on 50
selected features keeps 98% of the full model's macro F1 and trains about
28 times faster. If the gyroscope must be turned off to save power, the
accelerometer alone keeps about 95% of the full score with all of its
features, or about 92% with only 30.

## Comparison With Published Results

Table 3 places our results next to published results on the same dataset.
Numbers from different papers are not a controlled comparison: they differ
in inputs, model selection, and especially in how the data were split.
Table 3 therefore lists the split for each study.

**Table 3**

*Published Results on the UCI HAR Dataset Compared With This Project*

| Study | Model | Input | Data split | Reported result |
|---|---|---|---|---|
| Anguita et al. (2013) | RBF SVM | 561 features | Released 70/30 split (2,947 test windows) | Accuracy 96% |
| Kholifah et al. (2026) | L1 (LASSO) multinomial logistic regression, about 170 features | 561 features | 30 repeated splits, 21 training and 9 test people | Accuracy 0.951, macro F1 0.951 |
| Yin et al. (2026), LightHARNet | Lightweight CNN with attention | Raw signals | Official person-based split | Accuracy 95.35%, macro F1 95.42% |
| Wu et al. (2026), DMSCNet | Multi-scale CNN with attention | Raw signals | Official person-based split | Macro F1 97.65% |
| Kang et al. (2024) | Residual network with attention | Raw signals | Random 70/30 split of windows | Accuracy 96.72% |
| **This project** | Tuned linear SVM | 561 features | Official person-based split | Accuracy 96.2%, macro F1 0.963 |
| **This project** | Linear SVM, 50 L1-selected features | 50 features | Official person-based split | Macro F1 0.942 |
| **This project** | Small 1D CNN | Raw signals | Official person-based split | Macro F1 0.902 |

Four points stand out. First, our tuned linear SVM matches the original
benchmark of Anguita et al. (2013), who also used an SVM (with a more
complex kernel) and also found sitting to be the weakest class, with a
recall of 88%. Second, Kholifah et al. (2026) independently found that L1
regularization selects useful features on this dataset, reaching a macro
F1 of 0.951 with about 170 features. Our results suggest that far fewer
are enough: 50 features reached 0.942. Third, purpose-built deep networks
on the raw signals, evaluated on the same person-based split, reach 0.954
(LightHARNet) and 0.977 (DMSCNet). DMSCNet exceeds our best model by about
1.4 points, and both far exceed our small, untuned CNN. The gap between our
CNN and the engineered features is therefore a limit of our architecture,
not of raw signals in general. Fourth, Kang et al. (2024) split windows at
random and note that this lets windows from the same person appear in both
the training and test sets. Our leakage experiment showed that, for the
same model, such a split adds about 5 points of macro F1, so results
obtained this way cannot be compared directly with person-based results.

In short, our contribution is not a new best score. It is a controlled
comparison, on a single person-based protocol, of what accuracy costs in
features, sensors, and evaluation assumptions.

## Critique of the Algorithms

- **Linear SVM and logistic regression** performed best and were the
  simplest and fastest. Their success shows that the engineered features
  already do most of the work. Their weakness is that they depend entirely
  on those features: without them, as in the raw-signal experiment, a
  linear model would not work.
- **RBF SVM and gradient boosting** were as good in cross-validation but
  slightly worse on the test set. Their extra flexibility did not help,
  and the RBF SVM was the slowest to make predictions.
- **Random forest, decision tree, kNN, and naive Bayes** were weaker.
  kNN in particular depends on finding similar examples, which works for
  people it has seen but poorly for new people, as the leakage experiment
  showed (a 9.7-point drop). Naive Bayes was hurt by the strong correlations
  between features.
- **Feature selection.** L1 regularization was the best ranking because it
  avoids redundant features. Mutual information and random forest
  importance rank correlated features highly together, so their small
  feature sets repeat the same information. RFECV found the best subset but
  needed about two and a half minutes of computation, compared with a few
  seconds for one L1 ranking.
- **PCA** was worse than feature selection at every small budget, and it
  still requires computing all 561 features, so it saves no work on the
  phone.
- **Clustering** confirmed the main structure in the data (moving vs. still)
  but cannot replace labels: the six activities are not natural clusters.
  Agglomerative clustering was the best method, but it scales poorly to
  larger datasets.
- **The CNN** avoided feature engineering but scored 6 points lower. With
  only 21 training people and a small, untuned architecture, it did not
  learn what the engineered features encode, such as gravity separation,
  frequency content, and angles to gravity.

## Limitations

- **Small and narrow sample.** The data come from 30 adults aged 19 to 48
  with the phone at the waist. Only 9 people are in the test set, so
  per-person results are noisy, and results may not hold for older adults,
  the main users of an elder-care app, or for other phone positions.
- **No power measurements.** We measured cost as the number of features,
  the sensors used, and training time. We did not measure battery use
  directly, so the savings from dropping the gyroscope are not quantified.
- **Gap between cross-validation and test.** Small feature sets lost about
  2 points more on the test set than cross-validation predicted. We kept the
  choices made by cross-validation rather than tuning on the test set, but
  this shows that results based on 21 people are uncertain.
- **Limited tuning.** Hyperparameter grids were coarse, and the CNN
  architecture was not tuned at all.
- **Timing.** Training and prediction times come from a single laptop run
  and are only comparable within this project.
