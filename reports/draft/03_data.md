# Data

We used the UCI Human Activity Recognition Using Smartphones dataset
(Reyes-Ortiz et al., 2013). Thirty volunteers aged 19 to 48 performed six
activities while wearing a smartphone on the waist: walking, walking
upstairs, walking downstairs, sitting, standing, and lying down (Anguita et
al., 2013). The phone's accelerometer and gyroscope were sampled at 50 Hz.
The signals were filtered, separated into body motion and gravity
components, and cut into windows of 2.56 seconds (128 samples) with 50%
overlap, giving **10,299 windows**.

The dataset provides each window in two forms:

- **561 engineered features**, computed by the dataset authors from the
  time and frequency domains. Examples are the mean, standard deviation,
  energy, and entropy of each signal and axis, frequency-band energies from
  a Fourier transform, and angles between the phone's axes and gravity.
- **Raw inertial signals**: 128 time steps by 9 channels (body
  acceleration, angular velocity from the gyroscope, and total acceleration,
  each on the X, Y, and Z axes). We used these only for the CNN.

We used the **official split, which divides people rather than windows**:
21 people (7,352 windows) for training and 9 different people (2,947
windows) for testing. All team members loaded the data through one shared
module (`src/har_data.py`) so that every experiment used the same split and
labels.

## Exploratory Analysis

The six classes are reasonably balanced, from 13.7% to 18.9% of windows
each, and every person performed all six activities (281 to 409 windows per
person). The features are already scaled to the range −1 to 1 and have no
missing values, so little preprocessing was needed beyond standardization
for scale-sensitive models. In a PCA of the training data, the first
principal component alone explains 62.6% of the variance and mainly
separates the moving activities from the still ones. Within the still group,
sitting and standing overlap heavily, which foreshadows the main source of
error in all later experiments.
