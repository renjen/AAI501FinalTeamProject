# Conclusion and Next Steps

We studied how cheaply and reliably a smartphone can recognize six everyday
activities. A tuned linear SVM on the 561 engineered features reached a
macro F1 of 0.963 on people it had never seen. Fifty features chosen by L1
regularization kept 98% of that score, and the accelerometer alone kept
95%, so a recognizer can be made much cheaper with little loss in accuracy.
Without labels, the data split naturally into moving and still activities,
not into six activities. Performance varied greatly between people, and a
random train/test split overstated it by 5 to 10 points. A small CNN on the
raw signals did not match the engineered features. In every experiment, the
main remaining error was sitting versus standing.

Our recommendation for a battery-limited app is an accelerometer-only
linear model on a small set of selected features, evaluated on people who
were not in the training data.

**Next steps** that follow from these results:

1. **Personal calibration.** A short calibration step, for example asking a
   new user to sit and stand for a few seconds, could address the
   person-to-person variation and the sitting/standing confusion that no
   model fixed.
2. **Better use of the raw signals.** A deeper or recurrent network, data
   augmentation (such as small rotations of the signals), or combining
   learned and engineered features may close the gap with the SVM.
3. **Measure real cost.** Measure battery use and running time on an actual
   phone for each configuration, instead of using feature counts as a proxy.
4. **Broader data.** Test on older adults and on other phone positions
   (pocket, hand, bag) before using the model in an elder-care setting.
