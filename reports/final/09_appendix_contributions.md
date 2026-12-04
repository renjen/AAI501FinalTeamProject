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
