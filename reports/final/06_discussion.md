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
| Yin et al. (2026) | Lightweight CNN with attention, raw signals | Official | Macro F1 95.42% |
| Wu et al. (2026) | Multi-scale CNN with attention, raw signals | Official | Macro F1 97.65% |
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
