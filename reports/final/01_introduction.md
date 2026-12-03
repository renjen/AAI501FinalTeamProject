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
