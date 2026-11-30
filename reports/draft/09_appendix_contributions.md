# Appendix A: Team Member Contributions

<!-- TEAM: this appendix must describe what each person actually did.
The draft below is based on the proposal and the GitHub commit history.
Correct anything that is wrong before submitting. Items marked [CONFIRM]
need the team's agreement. -->

**Renee Jenette Dhanaraj**

- Set up the GitHub repository, the shared data loader
  (`src/har_data.py`), the shared evaluation helpers (`src/evaluation.py`),
  the project plan, and the README.
- Classifier comparison (Research Question 1): exploratory data analysis,
  baseline comparison of eight classifiers, hyperparameter tuning, final test
  comparison, and the sitting versus standing error analysis
  (`notebooks/A_classifiers.ipynb`).
- Feature selection and sensor comparison (Research Question 2,
  `notebooks/B_feature_selection.ipynb`). [CONFIRM: this section was
  assigned to another member in the proposal.]
- Completed the clustering and generalization notebook (run-order fixes,
  saved outputs, the multi-seed leakage experiment) and implemented the CNN
  (`notebooks/C_cnn_raw_signals.ipynb`). [CONFIRM]
- Reviewed and merged pull requests; [CONFIRM: report and presentation
  sections].

**Lilian Kim**

- Clustering (Research Question 3): k-means, Gaussian mixture, and
  agglomerative clustering, elbow and silhouette analysis, adjusted Rand
  index comparison, and cluster interpretation.
- Generalization to new people: accuracy for each test person and
  leave-one-person-out cross-validation.
- First version of the leakage experiment (random split vs. person-based
  split), on the `person-c` branch.
- [CONFIRM: report and presentation sections.]

**Alejandro Agustin**

- [CONFIRM: The week 1 deep learning notebook
  (`notebooks/B_deep_learning_week1.ipynb`) was committed by the GitHub
  account Hando19. It explores the raw signals and proposes the CNN
  architecture that was later implemented.]
- [CONFIRM: other contributions, report and presentation sections.]

**All members**

- Project proposal, weekly check-ins, review of the final report, and the
  recorded presentation.
