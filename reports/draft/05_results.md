# Results

<!-- Figure paths are relative to this file. -->

## Research Question 1: Classifier Comparison

With default settings, four models were nearly tied in cross-validation:
gradient boosting (macro F1 0.933), logistic regression (0.933), the linear
SVM (0.930), and the RBF SVM (0.922). Their differences were much smaller
than the fold-to-fold standard deviation of about 0.04, which comes from
*which people* land in each fold. Gaussian naive Bayes performed worst
(0.672), because many of the 561 features are strongly correlated (for
example, the mean, minimum, and maximum of the same signal), which violates
its independence assumption.

Tuning gave only small gains (Table 1). The tuned linear SVM had the best
cross-validation score and was selected. On the nine test people it reached
**96.2% accuracy and a macro F1 of 0.963** (Figure 1). The linear models and
the RBF SVM outperformed the tree ensembles, which suggests that the
engineered features make the classes close to linearly separable.

**Table 1**

*Tuned Models: Cross-Validation and Test Results*

| Model | Best parameters | CV macro F1 (default → tuned) | Test macro F1 | Training time (s) |
|---|---|---|---|---|
| Linear SVM | `C` = 0.1 | 0.930 → 0.936 | 0.963 | 3.0 |
| Gradient boosting | learning rate 0.2, 300 iterations | 0.933 → 0.935 | 0.938 | 5.8 |
| Logistic regression | `C` = 0.1 | 0.933 → 0.934 | 0.950 | 0.6 |
| RBF SVM | `C` = 100, `gamma` = 0.0001 | 0.922 → 0.932 | 0.956 | 0.6 |

*Note.* CV = five-fold cross-validation grouped by person, on the 21
training people. Test = the nine held-out people. Times are from a single
laptop run.

**Figure 1**

*Test Macro F1 and Training Time of the Eight Classifiers*

![Figure 1](../../figures/A_final_comparison.png)

*Note.* Orange bars are tuned models; blue bars use default settings.

**Error analysis.** Of the selected model's 112 test errors, **76 (68%)
were sitting confused with standing**, mostly sitting predicted as standing
(Figure 2). Only 20 errors were confusions among the three walking
activities. Every model showed the same pattern, so it is a property of the
data, not of one algorithm. The features that best separate sitting from
standing are the gravity components on the phone's Y axis (Cohen's *d* ≈ 2),
which reflect the tilt of the hips, but only 6 of the 561 features have a
large effect (|*d*| > 1). The confusion was concentrated in a few people:
test subjects 9 and 10 caused 45 of the 76 sitting/standing errors. A
separate specialist model for sitting versus standing barely helped (overall
accuracy from 96.2% to 96.4%), which suggests the features themselves lack
the information to separate these postures for some people.

**Figure 2**

*Confusion Matrix of the Tuned Linear SVM on the Test Set*

![Figure 2](../../figures/A_confusion_matrix.png)

## Research Question 2: Feature Selection and Sensor Cost

The three rankings agreed on the *kind* of feature that matters but not on
the exact list: only two features appeared in all three top-20 lists.
Random forest importance favored gravity features, which describe the
phone's orientation. Mutual information favored body-motion intensity
features, many of them near-duplicates. L1 regularization mixed both kinds
and avoided redundant copies.

**L1 regularization was clearly the best ranking for small feature
budgets** (Figure 3). With 20 features it reached a cross-validated macro F1
of 0.919, compared with 0.870 for random forest importance and 0.819 for
mutual information. **With 50 L1-selected features (9% of the total), the
score was 0.930, within 1 point of all 561 features (0.936).** The random
forest ranking needed about 350 features and mutual information all 561 to
come within 1 point. RFECV found the best score of any method, 0.944 with
121 features, slightly better than using all features, because removing
noisy features helps the linear model. Selected features also beat PCA: at
20 dimensions, the top 20 L1 features scored 0.919 against 0.868 for the
top 20 principal components. PCA keeps the directions of greatest
*variance*, and much of the variance in this dataset is between people
rather than between activities.

**Figure 3**

*Cross-Validated Macro F1 Against the Number of Features Kept*

![Figure 3](../../figures/B_accuracy_vs_features.png)

*Note.* Error bars show the standard deviation across the five folds. The
grey band marks scores within 1 point of the full feature set.

**The accelerometer carries most of the information** (Figure 4). On its
own it reached a test macro F1 of 0.912, compared with 0.963 for both
sensors and only 0.831 for the gyroscope alone. The gyroscope cannot
measure gravity, so it cannot tell how the phone is oriented, which is what
separates the three still postures. With accelerometer features only, the
selection curve was flat from about 20 features onward.

**Figure 4**

*Macro F1 by Sensor, and Feature Budget With and Without the Gyroscope*

![Figure 4](../../figures/B_sensor_comparison.png)

Table 2 shows the trade-off between cost and accuracy on the test set for
the candidate configurations, all chosen by cross-validation.

**Table 2**

*Cost and Accuracy of Candidate Feature Sets on the Test Set*

| Feature set | Features | Test macro F1 | Share of full score | Training time (s) |
|---|---|---|---|---|
| Both sensors, all features | 561 | 0.963 | 100% | 3.14 |
| Both sensors, top 50 (L1) | 50 | 0.942 | 97.8% | 0.11 |
| Accelerometer only, all features | 348 | 0.912 | 94.7% | 2.03 |
| Accelerometer only, top 30 (L1) | 30 | 0.889 | 92.3% | 0.08 |
| Gyroscope only, all features | 213 | 0.831 | 86.3% | 2.69 |

*Note.* All rows use the tuned linear SVM.

The small feature sets lost more on the test set than cross-validation had
predicted. For example, the 30 accelerometer features scored slightly above
all 348 accelerometer features in cross-validation (0.916 vs. 0.907) but
about 2 points below them on the test set. This gap is within the
person-to-person spread seen in cross-validation (standard deviation about
0.04). For the 30-feature accelerometer model, lying down remained perfect
(F1 1.000), and almost all of the loss was again sitting versus standing
(F1 0.785 and 0.822).

## Research Question 3: Structure Without Labels and New People

**Clustering.** The silhouette score was highest at *k* = 2 (0.418),
followed by *k* = 3 (0.347), and fell below 0.18 for larger *k*. With two
clusters, all three methods recovered the moving/still division almost
perfectly: the ARI was 0.9995 for agglomerative clustering, 0.989 for
k-means, and 0.937 for the Gaussian mixture. With six clusters, they
recovered the six activities only partly; the best ARI was 0.474
(agglomerative clustering). The cluster table (Figure 5) shows why: sitting
and standing fall into the same cluster (1,009 sitting and 1,268 standing
windows), and the three walking activities are mixed across two clusters.
Lying down, where the phone is horizontal, forms its own cluster.

**Figure 5**

*True Activity Against Agglomerative Cluster (k = 6), Training Set*

![Figure 5](../../figures/C_cluster_vs_activity.png)

**Generalization to new people.** Accuracy on the nine test people ranged
from 85.4% (subject 10) to 99.7% (subject 24). For six of the nine, the
most common error was sitting predicted as standing. Leave-one-person-out
cross-validation showed an even wider spread (Figure 6): the mean accuracy
was 94.0% with a standard deviation of 8.1 points, but subject 14 scored
only 68.7% and subject 16 only 76.8%. Their errors differed: subject 14's
walking and walking downstairs were mostly predicted as walking upstairs,
while subject 16's errors were mostly standing predicted as sitting.

**Figure 6**

*Leave-One-Person-Out Accuracy for the 21 Training People*

![Figure 6](../../figures/C_loso.png)

**Leakage.** Splitting windows at random overstated performance for both
models (Figure 7). For the linear SVM, macro F1 was 0.985 with a random
split but 0.937 (standard deviation 0.031) with a person-based split, an
inflation of 4.8 points. For 5-nearest neighbors the inflation was 9.7
points (0.961 vs. 0.864). With a random split, all 30 people appeared on
both sides, and because neighboring windows overlap by 50%, the model could
match test windows to near-copies in the training data. The random split
also hid the variation between people: its standard deviation across seeds
was about 0.1 to 0.3 points, against 2 to 3 points for the person-based
split.

**Figure 7**

*Macro F1 With a Random Split and a Person-Based Split*

![Figure 7](../../figures/C_leakage.png)

*Note.* Each bar is the mean of five random seeds; error bars show the
standard deviation.

**Raw signals versus engineered features.** The CNN reached a test macro F1
of 0.902 (standard deviation 0.004 over three seeds) with all nine channels,
about 6 points below the linear SVM on the engineered features (Figure 8).
With accelerometer channels only, it scored 0.903, the same as with all
channels and about 1 point below the SVM on all accelerometer features. Its
errors followed the familiar pattern: lying down was nearly perfect (F1
0.999), and sitting (0.798) and standing (0.827) were the weakest classes.
Validation accuracy during training (97.1% to 97.6%) was much higher than
test accuracy, because the five validation people happened to be easy ones:
all scored 96% to 99% in the leave-one-person-out results.

**Figure 8**

*Linear SVM on Engineered Features Against a 1D CNN on Raw Signals*

![Figure 8](../../figures/C_cnn_vs_features.png)

*Note.* CNN bars show the mean of three seeds; error bars show the standard
deviation.
