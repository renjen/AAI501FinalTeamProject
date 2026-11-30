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
