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
