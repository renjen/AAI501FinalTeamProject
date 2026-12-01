# Introduction

<!-- In APA 7, the introduction is headed by the paper title, not the word
"Introduction". Use the title when combining. -->

Smartphones carry an accelerometer and a gyroscope, which makes them an
inexpensive way to monitor physical activity. A fitness app can count active
minutes, and an elder-care app can notice when someone has been lying down
for an unusually long time. Both need **human activity recognition (HAR)**:
predicting what a person is doing, such as walking, climbing stairs, sitting,
standing, or lying down, from short windows of sensor data (Bulling et al.,
2014).

On the benchmark used in this project, standard classifiers already reach
about 96% accuracy (Anguita et al., 2013). Accuracy alone is therefore not
the most useful question for a real product. An app that runs all day must
also be **cheap**: every feature it computes and every sensor it keeps on
costs processing time and battery. And it must be **reliable for new
users**: the people who install the app are not the people it was trained
on, and they move differently.

## Purpose and Research Questions

The purpose of this project is to find out how cheaply and reliably a
smartphone can recognize six everyday activities. We address three research
questions:

1. **Which classification algorithms work best, and where do they fail?**
   We compare eight classifiers, tune the strongest four, and analyze their
   errors.
2. **How few features and sensors are needed?** We rank the 561 features
   with three feature-selection methods, measure accuracy as features are
   removed, and compare accelerometer-only, gyroscope-only, and combined
   inputs.
3. **What structure exists without labels, and how well do models work for
   new people?** We cluster the data without labels, measure accuracy for
   each person, test how much a random train/test split overstates
   performance, and compare engineered features with a convolutional neural
   network (CNN) trained on the raw signals.

## Scope and Relation to the Course

The project uses one public dataset and covers several course topics:
supervised **classification** (logistic regression, k-nearest neighbors,
decision trees, random forests, SVMs, gradient boosting, naive Bayes),
**hyperparameter tuning** with cross-validation, **feature selection** and
**dimensionality reduction** (principal component analysis, PCA),
unsupervised **clustering** (k-means, Gaussian mixture models, agglomerative
clustering), and **deep learning** (a one-dimensional CNN).

We did not devise new algorithms. All models are published methods, used
through scikit-learn (Pedregosa et al., 2011) and PyTorch (Paszke et al.,
2019). Our contribution is the **experimental design**: every comparison
holds out whole people, feature selection is repeated inside each
cross-validation fold so it cannot see validation data, and results are
reported in terms of cost (features, sensors, training time) as well as
accuracy. We do not aim to beat the best published accuracy on this
dataset. Instead, we measure the trade-off between accuracy and practical
deployment, and we compare our results with published work in the
Discussion. The dataset comes from adults aged 19 to 48 wearing the phone at
the waist, so our conclusions do not automatically extend to older adults
or to phones carried in a pocket or hand.
