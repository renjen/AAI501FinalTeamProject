# Methods

**Evaluation protocol.** All model choices (algorithms, hyperparameters,
number of features) were made with five-fold cross-validation (CV) on the
training set, grouped by person (`GroupKFold`), so no person appeared in
both training and validation folds. The nine test people were used only for
final results. The main metric is macro F1, the unweighted mean of the six
per-class F1 scores, so every activity counts equally. Scaling, PCA, and
feature selection were fit on training data only, with `random_state = 42`.

**Classification.** We compared eight classifiers with default settings:
Gaussian naive Bayes, logistic regression, k-nearest neighbors (kNN), a
decision tree, a random forest, a linear SVM, an SVM with a radial basis
function (RBF) kernel, and histogram-based gradient boosting (Ke et al.,
2017). Scale-sensitive models were standardized in a pipeline. The four best
were tuned with `GridSearchCV` on the same grouped folds, and the best
cross-validated model was analyzed in detail.

**Feature selection and sensors.** All feature-selection experiments
retrained the tuned linear SVM so that only the inputs changed. We ranked
the 561 features by random forest importance (300 trees), mutual
information, and L1-regularized logistic regression (the order in which
features receive a non-zero weight as the penalty is relaxed). For each
ranking we kept the top *k* features (*k* = 5 to 561), **recomputing the
ranking inside every training fold**, and chose the smallest *k* within 1
point of the full feature set. We also ran recursive feature elimination
with CV (RFECV, 10 features per step) and compared selected features with
principal components (Jolliffe & Cadima, 2016). To compare sensors, we split the features into the
348 from the accelerometer and the 213 from the gyroscope.

**Clustering.** Standardized training features were reduced with PCA to 102
components (95% of the variance) and clustered with k-means, a Gaussian
mixture model, and Ward agglomerative clustering. We chose *k* with the
elbow method and silhouette scores, and compared clusters with the labels
using the adjusted Rand index (ARI), for *k* = 2 (moving vs. still) and
*k* = 6.

**Generalization.** We measured the linear SVM's accuracy for each test
person and ran leave-one-person-out (LOSO) CV on the 21 training people. To
measure leakage, we pooled all windows and held out 30% either at random
(stratified by activity) or by person (`GroupShuffleSplit`), five seeds
each, for the linear SVM and a 5-nearest-neighbors classifier.

**Convolutional neural network.** A one-dimensional CNN (two convolutional
layers with 32 and 64 filters of size 5, max pooling, global average
pooling, dropout 0.3, and a six-way output; 12,166 parameters) was trained
on the standardized raw 128 × 9 windows with Adam (Kingma & Ba, 2015).
Training stopped early based on five held-out training people, and each
configuration was trained with three seeds, on all nine channels and on the
six accelerometer channels.
