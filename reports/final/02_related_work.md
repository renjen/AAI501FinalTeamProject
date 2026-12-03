# Related Work

Bulling et al. (2014) describe the standard HAR pipeline: segment the sensor
stream into short windows, compute features from each window, and classify
them. They note that postures such as sitting and standing are hard to tell
apart from a single sensor. Our dataset was introduced by Anguita et al.
(2013), who classified its 561 engineered features with a multiclass SVM
(Cortes & Vapnik, 1995). Deep networks can instead learn features from the
raw signals (Hammerla et al., 2016; Wang et al., 2019). Ignatov (2018)
applied a one-dimensional CNN to accelerometer data, and recent networks for
this dataset add attention mechanisms, either to stay small enough for a
phone (Yin et al., 2026) or to capture several time scales (Wu et al., 2026).

Guyon and Elisseeff (2003) distinguish *filter* feature-selection methods,
which score each feature on its own, from *embedded* and *wrapper* methods,
which select through a model. We use one of each: mutual information
(Kraskov et al., 2004), L1 regularization (Tibshirani, 1996) and random
forest importance (Breiman, 2001), and recursive feature elimination (Guyon
et al., 2002). Guyon and Elisseeff also warn that selecting features before
cross-validation leaks information, which is why we repeat selection inside
each fold. On this dataset, Kholifah et al. (2026) used L1-regularized
logistic regression to select interpretable feature subsets. For clustering,
we use Ward's (1963) linkage, silhouette scores (Rousseeuw, 1987), and the
adjusted Rand index (Hubert & Arabie, 1985).

Kaufman et al. (2012) define leakage as information in the training data
that would not be available when the model is used. Saeb et al. (2017) show
that putting windows from the same person in both training and test sets
("record-wise" splitting) greatly overstates accuracy for new people.
Published results on our dataset use both kinds of split; for example, Kang
et al. (2024) split windows at random. We measure this effect directly.
