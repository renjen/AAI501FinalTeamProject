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
