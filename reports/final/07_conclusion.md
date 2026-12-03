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
