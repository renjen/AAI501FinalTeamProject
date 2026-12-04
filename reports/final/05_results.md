# Results

## Research Question 1: Classifier Comparison

With default settings, four models were nearly tied in CV: gradient boosting
and logistic regression (macro F1 0.933), the linear SVM (0.930), and the RBF
SVM (0.922). These differences were smaller than the fold-to-fold standard
deviation of about 0.04, which comes from *which people* land in each fold.
Gaussian naive Bayes was worst (0.672), because many features are strongly
correlated, violating its independence assumption. Tuning added less than
one point (Table 1). The tuned linear SVM had the best CV score and was
selected; on the nine test people it reached **96.2% accuracy and a macro F1
of 0.963** (Figure 1). Linear models matched or beat the tree ensembles,
suggesting that the engineered features make the classes nearly linearly
separable.

**Table 1**

*Tuned Models: Cross-Validation and Test Results*

| Model | Best parameters | CV macro F1 (default → tuned) | Test macro F1 | Training time (s) |
|---|---|---|---|---|
| Linear SVM | `C` = 0.1 | 0.930 → 0.936 | 0.963 | 3.0 |
| Gradient boosting | learning rate 0.2, 300 iterations | 0.933 → 0.935 | 0.938 | 5.8 |
| Logistic regression | `C` = 0.1 | 0.933 → 0.934 | 0.950 | 0.6 |
| RBF SVM | `C` = 100, `gamma` = 0.0001 | 0.922 → 0.932 | 0.956 | 0.6 |

*Note.* CV = five-fold cross-validation grouped by person on the 21
training people. Times are from a single laptop run.

**Figure 1**

*Test Macro F1 and Training Time of the Eight Classifiers*

![Figure 1](../../figures/A_final_comparison.png)

*Note.* Orange bars are tuned models; blue bars use default settings.

Of the selected model's 112 test errors, **76 (68%) confused sitting with
standing**, mostly sitting predicted as standing (Figure 2). Every model
showed the same pattern. Only 6 of the 561 features separate the two
postures strongly (Cohen's |*d*| > 1), mainly gravity components that reflect
the tilt of the hips, and two test people caused 45 of the 76 errors. A
separate specialist model for sitting versus standing barely helped (96.2%
to 96.4% accuracy), which suggests the features themselves lack the
information for some people.

**Figure 2**

*Confusion Matrix of the Tuned Linear SVM on the Test Set*

![Figure 2](../../figures/A_confusion_matrix.png)

## Research Question 2: Feature Selection and Sensor Cost

The three rankings agreed on the *kind* of feature that matters but shared
only two features across their top-20 lists. **L1 regularization was best
for small budgets** (Figure 3): with 20 features it reached a CV macro F1 of
0.919, against 0.870 for random forest importance and 0.819 for mutual
information, which ranked near-duplicate features together. With 50 L1
features (9% of the total) the score was 0.930, within 1 point of all 561
(0.936). RFECV found the best CV score of any method, 0.944 with 121
features, but took minutes rather than seconds. Selected features also beat
PCA (0.919 vs. 0.868 at 20 dimensions), and PCA still requires computing all
561 features on the phone.

**Figure 3**

*Cross-Validated Macro F1 Against the Number of Features Kept*

![Figure 3](../../figures/B_accuracy_vs_features.png)

*Note.* Error bars show the standard deviation across the five folds.

**The accelerometer carries most of the information** (Table 2). Alone, it
reached a test macro F1 of 0.912, against 0.831 for the gyroscope, which
cannot measure gravity and so cannot tell how the phone is oriented. The
small feature sets lost about 2 points more on the test set than CV
predicted, a gap within the person-to-person spread seen in CV.

**Table 2**

*Cost and Accuracy of Candidate Inputs on the Test Set*

| Input | Features | Test macro F1 | Share of full score | Training time (s) |
|---|---|---|---|---|
| Both sensors, all features | 561 | 0.963 | 100% | 3.14 |
| Both sensors, top 50 (L1) | 50 | 0.942 | 97.8% | 0.11 |
| Accelerometer only, all features | 348 | 0.912 | 94.7% | 2.03 |
| Accelerometer only, top 30 (L1) | 30 | 0.889 | 92.3% | 0.08 |
| Gyroscope only, all features | 213 | 0.831 | 86.3% | 2.69 |
| 1D CNN, raw signals (9 channels) | — | 0.902 | 93.7% | — |
| 1D CNN, raw accelerometer (6 channels) | — | 0.903 | 93.8% | — |

*Note.* Feature rows use the tuned linear SVM; training times come from a
separate run from Table 1, so they differ slightly. CNN rows are the mean of
three seeds (standard deviation 0.004 for nine channels).

## Research Question 3: Structure Without Labels and New People

**Clustering.** Silhouette scores were highest at *k* = 2 (0.418). With two
clusters, all three methods recovered the moving/still division almost
perfectly (ARI 0.9995 for agglomerative clustering, 0.989 for k-means, 0.937
for the Gaussian mixture). With six clusters, the best ARI was only 0.474:
sitting and standing fell into the same cluster, and the three walking
activities were mixed across two clusters, while lying down formed its own.

**Generalization to new people.** Test accuracy ranged from 85.4% to 99.7%
across the nine test people. LOSO CV showed an even wider spread (Figure 4):
mean accuracy 94.0% (standard deviation 8.1 points), but subject 14 scored
only 68.7% and subject 16 only 76.8%.

**Figure 4**

*Leave-One-Person-Out Accuracy for the 21 Training People*

![Figure 4](../../figures/C_loso.png)

**Leakage.** Splitting windows at random overstated performance (Figure 5).
For the linear SVM, macro F1 was 0.985 with a random split but 0.937 with a
person-based split (+4.8 points); for 5-nearest neighbors, 0.961 vs. 0.864
(+9.7 points). Because neighboring windows overlap by 50%, a random split
lets the model match test windows to near-copies from the same person. It
also hid the variation between people: its standard deviation across seeds
was 0.1 to 0.3 points, against 2 to 3 points for the person-based split.

**Figure 5**

*Macro F1 With a Random Split and a Person-Based Split*

![Figure 5](../../figures/C_leakage.png)

*Note.* Bars are the mean of five seeds; error bars show the standard
deviation.

**Raw signals.** The CNN reached a test macro F1 of 0.902, about 6 points
below the linear SVM, and the same with accelerometer channels only (Table
2). Sitting (F1 0.798) and standing (0.827) were again its weakest classes.
