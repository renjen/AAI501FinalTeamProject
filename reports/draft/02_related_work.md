# Related Work

**Activity recognition with body-worn sensors.** Bulling et al. (2014)
describe the standard HAR pipeline: segment the sensor stream into short
windows, compute features from each window, and classify them. They also
note that activities with similar body postures, such as sitting and
standing, are hard to tell apart from a single sensor. The dataset we use
was introduced by Anguita et al. (2013), who recorded 30 volunteers with a
waist-mounted smartphone and classified the 561 engineered features with a
multiclass SVM. SVMs (Cortes & Vapnik, 1995) remain a strong baseline for
this kind of high-dimensional, engineered feature set.

**Deep learning for HAR.** Instead of hand-designed features, deep networks
can learn features directly from the raw signals. Wang et al. (2019) survey
these methods, and Hammerla et al. (2016) compare convolutional and
recurrent networks on several wearable datasets. Ignatov (2018) applied a
one-dimensional CNN to accelerometer data, including this dataset, and
combined the learned features with a small set of statistical features.
More recent networks designed for this dataset add attention mechanisms,
either to keep the model small enough for a phone (Yin et al., 2026) or to
capture patterns at several time scales (Wu et al., 2026). We test the
simplest version of this idea: a small CNN on the raw signals,
compared directly with a linear model on the engineered features.

**Feature selection.** Guyon and Elisseeff (2003) distinguish *filter*
methods, which score each feature on its own, from *wrapper* and
*embedded* methods, which select features through a model. We use one of
each type. Mutual information (Kraskov et al., 2004) is a filter. L1
regularization, as in the lasso (Tibshirani, 1996), is embedded: it sets
most weights to zero. Random forest importance (Breiman, 2001) is also
embedded. Recursive feature elimination (RFE), introduced with SVMs by
Guyon et al. (2002), is a wrapper. Guyon and Elisseeff (2003) also warn that
selecting features on the full dataset before cross-validation leaks
information and overstates accuracy, which is why we repeat selection inside
each fold. PCA (Jolliffe & Cadima, 2016) is the usual alternative that
compresses features rather than selecting them. On this dataset, Kholifah
et al. (2026) used L1-regularized logistic regression to select
interpretable feature subsets, evaluating on repeated person-based splits.

**Clustering and its evaluation.** We use k-means, Gaussian mixture models,
and agglomerative clustering with Ward's (1963) linkage. Silhouette scores
(Rousseeuw, 1987) measure how well separated the clusters are without using
labels, and the adjusted Rand index (Hubert & Arabie, 1985) measures how
well the clusters match the true activities.

**Data leakage and person-based evaluation.** Kaufman et al. (2012) define
leakage as information in the training data that would not be available
when the model is used. In sensor data, a common form is putting windows
from the same person in both the training and test sets. Saeb et al. (2017)
show that this "record-wise" splitting can greatly overstate the accuracy of
models that must work for new people, and recommend "subject-wise"
splitting. Published results on our dataset use both kinds of split; for
example, Kang et al. (2024) split windows at random. We measure this effect directly on our dataset.
