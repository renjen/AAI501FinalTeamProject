# Methods

## Evaluation Protocol

The same rules applied to every experiment:

- **Person-based validation.** All model choices (algorithms,
  hyperparameters, number of features) were made with five-fold
  cross-validation on the training set using `GroupKFold`, grouped by
  person, so that no person appeared in both the training and validation
  folds.
- **The test set was used only for final results.** The nine test people
  were never used to choose a model or a setting.
- **Metrics.** The main metric is **macro F1**, the unweighted average of
  the F1 scores of the six classes, so that every activity counts equally.
  We also report accuracy, and training and prediction time.
- **Reproducibility.** `random_state = 42` everywhere. Scaling, PCA, and
  feature selection were fit on training data only.

## Classification and Tuning

We compared eight classifiers with default settings: Gaussian naive Bayes,
logistic regression, k-nearest neighbors (kNN), a decision tree, a random
forest (Breiman, 2001), a linear SVM, an SVM with a radial basis function
(RBF) kernel, and histogram-based gradient boosting (Ke et al., 2017).
Scale-sensitive models (logistic regression, the SVMs, and kNN) were
wrapped in a pipeline with standardization. The four best models were then
tuned with `GridSearchCV` using the same grouped folds, for example the
regularization strength `C` for the linear models, and `C` and `gamma` for
the RBF SVM. The model with the best cross-validation score was selected and
then analyzed in detail, focusing on its most frequent error.

## Feature Selection and Sensor Comparison

All feature-selection experiments retrained the selected model from the
previous step (the tuned linear SVM), so that only the input features
changed. We ranked the 561 features in three ways:

- **Random forest importance**: mean decrease in impurity over 300 trees.
- **Mutual information**: how much each feature on its own reduces
  uncertainty about the activity (Kraskov et al., 2004).
- **L1-regularized logistic regression** (one-vs-rest): features were
  ranked by how early they received a non-zero weight as the penalty was
  relaxed (`C` = 0.01, 0.05, 0.2, 1).

For each method we kept the top *k* features (*k* from 5 to 561) and
measured cross-validated macro F1. **The ranking was recomputed inside
every training fold**, because ranking once on all training data and then
cross-validating would let the validation people influence which features
are chosen (Guyon & Elisseeff, 2003). We chose the smallest *k* whose score
was within 1 point of macro F1 of the full feature set. As a fourth method,
we ran recursive feature elimination with cross-validation (RFECV),
removing 10 features at a time (Guyon et al., 2002). We also compared the
top *k* selected features with the top *k* principal components.

To compare sensors, we split the features by source: 348 come from the
accelerometer (including the gravity-angle features) and 213 from the
gyroscope. We evaluated each sensor alone and both together, and repeated
the feature-selection curve using accelerometer features only.

## Clustering

For clustering, the standardized training features were reduced with PCA to
the 102 components that keep 95% of the variance. We ran k-means, a
Gaussian mixture model, and agglomerative clustering with Ward linkage. We
chose the number of clusters with the elbow method and silhouette scores
(Rousseeuw, 1987), and compared the clusters with the true labels using the
adjusted Rand index (ARI; Hubert & Arabie, 1985). We tested *k* = 2, against
both the six activities and a "moving vs. still" grouping, and *k* = 6, the
number of activities.

## Generalization to New People

Using the selected linear SVM, we measured accuracy separately for each of
the nine test people, and ran leave-one-person-out cross-validation on the
21 training people: train on 20, test on the one left out, and repeat.

**Leakage experiment.** To measure how much a random split overstates
performance, we pooled all 10,299 windows and held out 30% in two ways: by
window, at random and stratified by activity, and by person, using
`GroupShuffleSplit`. Each split was repeated with five seeds for two models:
the linear SVM and a 5-nearest-neighbors classifier, which classifies by
finding the most similar stored examples and so should be most affected by
near-duplicate windows.

## Convolutional Neural Network

We implemented the one-dimensional CNN proposed earlier in the project:
two convolutional layers (32 and 64 filters, kernel size 5) with max
pooling, global average pooling, dropout of 0.3, and a six-way output layer,
12,166 parameters in total. The input is the raw 128 × 9 signal window,
standardized per channel using training statistics. The network was trained
with the Adam optimizer (Kingma & Ba, 2015) and cross-entropy loss. For
early stopping, five training people were held out as a validation set, and
training stopped after eight epochs without improvement. Because neural
networks depend on their random starting weights, each configuration was
trained with three seeds. We trained the CNN on all nine channels and on the
six accelerometer channels only.
