# Low-Cost Human Activity Recognition: How Few Features, Sensors, and Assumptions Does a Smartphone Need?

Renee Jenette Dhanaraj, Lilian Kim, and Alejandro Agustin

Shiley-Marcos School of Engineering, University of San Diego

AAI-501: Introduction to Artificial Intelligence

GitHub repository: https://github.com/renjen/AAI501FinalTeamProject

## Abstract

Activity tracking in fitness and elder-care apps must run all day on a
phone, so a recognizer must be accurate, cheap to compute, and reliable for
people it was not trained on. Using the UCI Human Activity Recognition Using
Smartphones dataset (10,299 windows, 30 people, six activities, 561
engineered features), we asked three questions. First, which classifiers
work best? A tuned linear support vector machine (SVM) reached a macro F1 of
0.963 (accuracy 96.2%) on nine unseen people, matching the original
benchmark; most of its errors confused sitting with standing. Second, how
few features and sensors are needed? Fifty features chosen with
L1-regularized logistic regression kept 98% of the full score (0.942) and
trained about 28 times faster; the accelerometer alone reached 0.912 and the
gyroscope alone 0.831. Third, what structure exists without labels, and how
well do models generalize? Clustering separated moving from still activities
almost perfectly (adjusted Rand index 0.9995) but recovered the six
activities only partly (0.474). Accuracy ranged from 68.7% to 99.7% across
people, and splitting windows at random instead of by person inflated macro
F1 by 4.8 to 9.7 points. A one-dimensional convolutional neural network on
the raw signals scored 0.902. A small, accelerometer-based feature set with a
linear model is a practical design, but person-based evaluation is essential,
and sitting versus standing remains the main unsolved problem.

*Keywords:* human activity recognition, feature selection, clustering,
support vector machines, convolutional neural networks, data leakage

# Introduction

Smartphones carry an accelerometer and a gyroscope, which makes them an
inexpensive way to monitor physical activity. A fitness app can count active
minutes, and an elder-care app can notice when someone has been lying down
for an unusually long time. Both need human activity recognition (HAR):
predicting what a person is doing from short windows of sensor data
(Bulling et al., 2014).

On the benchmark used here, standard classifiers already reach about 96%
accuracy (Anguita et al., 2013), so accuracy alone is not the most useful
question for a real product. An app that runs all day must also be *cheap*,
because every feature it computes and every sensor it keeps on costs
battery, and *reliable for new users*, because the people who install it are
not the people it was trained on. We therefore asked three research
questions:

1. Which classification algorithms work best, and where do they fail?
2. How few features and sensors are needed?
3. What structure exists without labels, and how well do models work for
   new people?

The project covers several course topics: supervised classification,
hyperparameter tuning with cross-validation, feature selection and
dimensionality reduction, clustering, and deep learning. We did not devise
new algorithms; all models are published methods, used through scikit-learn
(Pedregosa et al., 2011) and PyTorch (Paszke et al., 2019). Our contribution
is the experimental design: every comparison holds out whole people, feature
selection is repeated inside each cross-validation fold, and results are
reported in terms of cost (features, sensors, training time) as well as
accuracy. We do not aim to beat the best published accuracy; instead, we
measure the trade-off between accuracy and practical deployment, and compare
our results with published work in the Discussion.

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

# Data

We used the UCI Human Activity Recognition Using Smartphones dataset
(Reyes-Ortiz et al., 2013). Thirty volunteers aged 19 to 48 performed six
activities (walking, walking upstairs, walking downstairs, sitting,
standing, and lying down) with a smartphone on the waist (Anguita et al.,
2013). The accelerometer and gyroscope were sampled at 50 Hz, separated into
body motion and gravity, and cut into 10,299 windows of 2.56 seconds with
50% overlap. Each window comes as 561 engineered time- and frequency-domain
features (for example means, energies, entropies, and angles to gravity) and
as raw signals of 128 time steps by 9 channels, which we used only for the
CNN. We used the official split, which divides *people*: 21 people (7,352
windows) for training and 9 (2,947 windows) for testing.

The classes are reasonably balanced (13.7% to 18.9% of windows), every
person performed all six activities, and there are no missing values. In a
principal component analysis (PCA) of the training data, the first
component explains 62.6% of the variance and separates moving from still
activities, while sitting and standing overlap heavily, which foreshadows
the main error in every later experiment.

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

![Figure 1](../figures/A_final_comparison.png)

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

![Figure 2](../figures/A_confusion_matrix.png)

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

![Figure 3](../figures/B_accuracy_vs_features.png)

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

![Figure 4](../figures/C_loso.png)

**Leakage.** Splitting windows at random overstated performance (Figure 5).
For the linear SVM, macro F1 was 0.985 with a random split but 0.937 with a
person-based split (+4.8 points); for 5-nearest neighbors, 0.961 vs. 0.864
(+9.7 points). Because neighboring windows overlap by 50%, a random split
lets the model match test windows to near-copies from the same person. It
also hid the variation between people: its standard deviation across seeds
was 0.1 to 0.3 points, against 2 to 3 points for the person-based split.

**Figure 5**

*Macro F1 With a Random Split and a Person-Based Split*

![Figure 5](../figures/C_leakage.png)

*Note.* Bars are the mean of five seeds; error bars show the standard
deviation.

**Raw signals.** The CNN reached a test macro F1 of 0.902, about 6 points
below the linear SVM, and the same with accelerometer channels only (Table
2). Sitting (F1 0.798) and standing (0.827) were again its weakest classes.

# Discussion

The three research questions point to one conclusion: **on this dataset,
who the model is used on matters more than which model is used.** The best
four classifiers differed by about one point of macro F1, but accuracy
differed by up to 30 points between people. The same weak spot, sitting
versus standing, appeared in every classifier, the reduced feature sets, the
clusters, and the CNN, so it is a limit of what a waist-mounted phone senses
for some people rather than of any algorithm.

## Comparison With Published Results

Table 3 places our results next to published results on the same dataset.
These are not a controlled comparison: the studies differ in inputs, model
selection, and especially in how the data were split.

**Table 3**

*Published Results on the UCI HAR Dataset Compared With This Project*

| Study | Model and input | Data split | Reported result |
|---|---|---|---|
| Anguita et al. (2013) | RBF SVM, 561 features | Official (by person) | Accuracy 96% |
| Kholifah et al. (2026) | L1 logistic regression, about 170 features | 30 repeated splits by person | Macro F1 0.951 |
| Yin et al. (2026) | Lightweight CNN with attention, raw signals | Official | Macro F1 0.954 |
| Wu et al. (2026) | Multi-scale CNN with attention, raw signals | Official | Macro F1 0.977 |
| Kang et al. (2024) | Residual network with attention, raw signals | Random 70/30 by window | Accuracy 96.72% |
| This project | Linear SVM, 561 features | Official | Macro F1 0.963 |
| This project | Linear SVM, 50 L1 features | Official | Macro F1 0.942 |
| This project | Small 1D CNN, raw signals | Official | Macro F1 0.902 |

Our tuned linear SVM matches the original benchmark of Anguita et al.
(2013), who also found sitting to be the weakest class (88% recall).
Kholifah et al. (2026) also found L1 selection effective but kept about 170
features; our results suggest 50 are nearly enough. Purpose-built deep
networks on the same split reach 0.954 and 0.977, so the gap between our CNN
and the engineered features reflects our small, untuned architecture rather
than a limit of raw signals. Finally, our leakage experiment implies that
random-split results such as Kang et al.'s (2024) are inflated by several
points and cannot be compared directly with person-based results. Our
contribution is therefore not a new best score but a controlled comparison
of what accuracy costs.

## Critique of the Algorithms

Linear models were the best, simplest, and fastest, which shows that the
engineered features do most of the work; without them, as with raw
signals, a linear model would fail. The RBF SVM and gradient boosting added
flexibility that did not help on new people. kNN suffered most from new
people because it relies on near-identical examples, and naive Bayes was
hurt by correlated features. Among feature-selection methods, L1 avoided
redundant features, while mutual information and random forest importance
ranked correlated copies together; RFECV found the best subset but was by
far the slowest. PCA saves no computation on the phone. Clustering confirmed
the moving/still structure but cannot replace labels, and the CNN avoided
feature engineering but, with only 21 training people, did not learn what
the engineered features encode, such as the separation of gravity from body
motion.

## Limitations

The data come from 30 adults aged 19 to 48 with the phone at the waist, and
only 9 are in the test set, so per-person results are noisy and may not hold
for older adults or other phone positions. We measured cost as features,
sensors, and training time, not battery use. Hyperparameter grids were
coarse, the CNN was not tuned, and timings come from a single laptop.

# Conclusion and Next Steps

A tuned linear SVM on the 561 engineered features reached a macro F1 of 0.963
on people it had never seen. Fifty L1-selected features kept 98% of that
score and the accelerometer alone kept 95%, so a recognizer can be made much
cheaper with little loss. Without labels, the data split naturally into
moving and still activities, not six activities. Performance varied greatly
between people, and a random split overstated it by 5 to 10 points. We
recommend an accelerometer-only linear model on a small set of selected
features, always evaluated on people outside the training data.

Next steps follow from these results: a short calibration step for new users
(for example, sitting and standing for a few seconds) to address the
sitting/standing confusion; stronger raw-signal models, such as the attention
networks in Table 3; measuring battery use on a real phone; and testing on
older adults and other phone positions before use in elder care.

# References

Anguita, D., Ghio, A., Oneto, L., Parra, X., & Reyes-Ortiz, J. L. (2013). A
public domain dataset for human activity recognition using smartphones. In
*Proceedings of the 21st European Symposium on Artificial Neural Networks,
Computational Intelligence and Machine Learning* (pp. 437–442). i6doc.com.
https://www.esann.org/sites/default/files/proceedings/legacy/es2013-84.pdf

Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32.
https://doi.org/10.1023/A:1010933404324

Bulling, A., Blanke, U., & Schiele, B. (2014). A tutorial on human activity
recognition using body-worn inertial sensors. *ACM Computing Surveys,
46*(3), Article 33. https://doi.org/10.1145/2499621

Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine
Learning, 20*(3), 273–297. https://doi.org/10.1007/BF00994018

Guyon, I., & Elisseeff, A. (2003). An introduction to variable and feature
selection. *Journal of Machine Learning Research, 3*, 1157–1182.
https://jmlr.org/papers/v3/guyon03a.html

Guyon, I., Weston, J., Barnhill, S., & Vapnik, V. (2002). Gene selection
for cancer classification using support vector machines. *Machine Learning,
46*(1–3), 389–422. https://doi.org/10.1023/A:1012487302797

Hammerla, N. Y., Halloran, S., & Plötz, T. (2016). Deep, convolutional, and
recurrent models for human activity recognition using wearables. In
*Proceedings of the Twenty-Fifth International Joint Conference on
Artificial Intelligence* (pp. 1533–1540). AAAI Press.

Hubert, L., & Arabie, P. (1985). Comparing partitions. *Journal of
Classification, 2*(1), 193–218. https://doi.org/10.1007/BF01908075

Ignatov, A. (2018). Real-time human activity recognition from accelerometer
data using convolutional neural networks. *Applied Soft Computing, 62*,
915–922. https://doi.org/10.1016/j.asoc.2017.09.027

Jolliffe, I. T., & Cadima, J. (2016). Principal component analysis: A
review and recent developments. *Philosophical Transactions of the Royal
Society A, 374*(2065), Article 20150202.
https://doi.org/10.1098/rsta.2015.0202

Kang, H., Lv, T., Yang, C., & Wang, W. (2024). Multihead-Res-SE residual
network with attention for human activity recognition. *Electronics,
13*(17), Article 3407. https://doi.org/10.3390/electronics13173407

Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in
data mining: Formulation, detection, and avoidance. *ACM Transactions on
Knowledge Discovery from Data, 6*(4), Article 15.
https://doi.org/10.1145/2382577.2382579

Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu,
T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree.
In *Advances in Neural Information Processing Systems 30* (pp. 3146–3154).
Curran Associates.

Kholifah, N., Ahmed, S. E., Yılmaz, E., & Aydın, D. (2026). Interpretable
feature selection for smartphone-based human activity recognition using
sparse PLS-DA and multinomial logistic regression: A UCI-HAR benchmark
study. *Computers, 15*(10), Article 698.
https://doi.org/10.3390/computers15100698

Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization.
In *Proceedings of the 3rd International Conference on Learning
Representations*. https://arxiv.org/abs/1412.6980

Kraskov, A., Stögbauer, H., & Grassberger, P. (2004). Estimating mutual
information. *Physical Review E, 69*(6), Article 066138.
https://doi.org/10.1103/PhysRevE.69.066138

Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G.,
Killeen, T., Lin, Z., Gimelshein, N., Antiga, L., Desmaison, A., Köpf, A.,
Yang, E., DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, S., Steiner,
B., Fang, L., . . . Chintala, S. (2019). PyTorch: An imperative style,
high-performance deep learning library. In *Advances in Neural Information
Processing Systems 32* (pp. 8024–8035). Curran Associates.

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B.,
Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V.,
Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., &
Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of
Machine Learning Research, 12*, 2825–2830.
https://jmlr.org/papers/v12/pedregosa11a.html

Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., & Parra, X. (2013).
*Human activity recognition using smartphones* [Data set]. UCI Machine
Learning Repository. https://doi.org/10.24432/C54S4K

Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation
and validation of cluster analysis. *Journal of Computational and Applied
Mathematics, 20*, 53–65. https://doi.org/10.1016/0377-0427(87)90125-7

Saeb, S., Lonini, L., Jayaraman, A., Mohr, D. C., & Kording, K. P. (2017).
The need to approximate the use-case in clinical machine learning.
*GigaScience, 6*(5), Article gix019. https://doi.org/10.1093/gigascience/gix019

Tibshirani, R. (1996). Regression shrinkage and selection via the lasso.
*Journal of the Royal Statistical Society: Series B (Methodological),
58*(1), 267–288. https://doi.org/10.1111/j.2517-6161.1996.tb02080.x

Wang, J., Chen, Y., Hao, S., Peng, X., & Hu, L. (2019). Deep learning for
sensor-based activity recognition: A survey. *Pattern Recognition Letters,
119*, 3–11. https://doi.org/10.1016/j.patrec.2018.02.010

Ward, J. H., Jr. (1963). Hierarchical grouping to optimize an objective
function. *Journal of the American Statistical Association, 58*(301),
236–244. https://doi.org/10.1080/01621459.1963.10500845

Wu, Q., Chu, S., Li, K., & Wang, L. (2026). DMSCNet: A dilated multi-scale
contrastive attention network for sensor-based human activity recognition.
*Applied Sciences, 16*(12), Article 6037.
https://doi.org/10.3390/app16126037

Yin, Y., Chen, Z., Hua, L., Xue, R., Weng, R., Zhang, C., Ding, Z., & Li,
W. (2026). LightHARNet for smartphone sensor-based human activity
recognition using lightweight depthwise attention convolution. *PLOS ONE,
21*(11), Article e0358047. https://doi.org/10.1371/journal.pone.0358047

# Appendix A: Team Member Contributions

**Person 1 (Person A): Renee Jenette Dhanaraj, Project Lead**

- Project setup: created the GitHub repository, the shared data loader and
  evaluation helpers used by every experiment (`src/`), the project plan,
  and the README.
- Classifier comparison (Research Question 1): compared eight classifiers,
  tuned the top four, and selected the linear SVM (test accuracy 96.2%, macro
  F1 0.963); traced 68% of its errors to sitting versus standing
  (`notebooks/A_classifiers.ipynb`).
- Co-implemented the feature-selection notebook with Person 2
  (`notebooks/B_feature_selection.ipynb`).
- Completed the clustering and generalization notebook with the multi-seed
  leakage experiment, and implemented the CNN on raw signals
  (`notebooks/C_cnn_raw_signals.ipynb`).
- Wrote the report and the presentation plan, presented slides 1–10, and
  reviewed and merged the team's pull requests.

**Person 2 (Person B): Alejandro Agustin**

- Feature selection (Research Question 2): compared random forest, mutual
  information, and L1 logistic regression rankings, with selection repeated
  inside each person-grouped fold; 50 L1 features reached a test macro F1 of
  0.942 (98% of the full score, about 28 times faster to train).
- Compared recursive feature elimination and PCA with the rankings, and
  accelerometer-only (0.912) vs. gyroscope-only (0.831) features.
- Created the graphs and tables showing the trade-off between fewer
  features, fewer sensors, and performance.
- Explored the raw sensor signals and proposed the initial 1D CNN
  architecture (`notebooks/B_deep_learning_week1.ipynb`).

**Person 3 (Person C): Lilian Kim**

- Performed unsupervised clustering using k-means, Gaussian mixture models,
  and agglomerative clustering, evaluated with silhouette scores and the
  adjusted Rand index.
- Applied PCA to reduce the 561 features to 102 components while retaining
  95.08% of the variance.
- Generalization to new people: evaluated accuracy for each test person and
  leave-one-person-out cross-validation.
- Conducted the first version of the leakage experiment (random split vs.
  person-based split) on the `person-c` branch, reaching 98.28% accuracy with
  a single random split.

**All members**

- Project proposal, weekly check-ins, review of the final report, and the
  recorded presentation.
