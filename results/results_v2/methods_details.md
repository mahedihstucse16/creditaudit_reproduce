# Details to state in the methods section (generated from this run)

- Software: Python 3.13.16, scikit-learn 1.6.1, numpy 2.1.3, pandas 2.2.3, scipy 1.16.3. Master seed 42.
- Benchmark: stratified 5-fold cross-validation repeated 3 times (15 folds). LAR-24K classifier panel: fixed stratified subsample of 6000 rows.
- Classifiers (13): LR, LDA, GNB, kNN, SVM-RBF, DT, RF, ExtraTrees, AdaBoost, GBM, HistGB, MLP, Stacking. Library defaults; class_weight='balanced' where the learner supports it (LR, SVM, DT, RF, ExtraTrees, HistGB); MLP max_iter=500.
- Leakage experiment (Table 5): 15 independent stratified 80/20 splits (seeds 0..14); random oversampling of the minority class to exact balance; random forest with default settings.
  A duplicated row is a validation row whose predictors and label are identical to at least one training row.
- Resampling factorial (Table 12): classifiers LR, DT, kNN, GNB, RF, HistGB; strategies RandomOver, RandomUnder, SMOTE, ADASYN, NearMiss, SMOTETomek; 30 folds; baseline is the class-weighted learner, resampled arms use the same learner without class weights.
  SMOTE and ADASYN use k = 5 neighbours; NearMiss is version 1 with 3 neighbours; SMOTE-Tomek removes both members of each Tomek link. Samplers act on the encoded training fold.
  Significance: two-sided Wilcoxon signed-rank on paired fold ROC-AUC, Holm-corrected across all 108 contrasts.
- D5 simulation: tables of 11 rows, validation size 200, classifier sensitivity and specificity drawn uniformly from [0.55, 0.98], scores rounded to two decimals; flag when at least 80% of rows satisfy |kappa - (2*accuracy - 1)| <= 0.025.
- D2b (interpolation check): a validation row is flagged if it lies on the segment between two of its 10 nearest same-class training rows (relative tolerance 1e-6); critical when more than 1% of validation rows are flagged.
- Calibration: Platt and isotonic via CalibratedClassifierCV with internal 3-fold cross-validation inside each training fold; uncalibrated models are fitted without class weights.
- Threshold selection: calibrated HistGB (Platt); threshold grid 0.01..0.99 step 0.01; inner 5-fold out-of-fold predictions; cost matrix bad-accepted = 5, good-rejected = 1.
- Permutation importance: random forest, 30% hold-out, 15 repeats, ROC-AUC scoring, computed on the raw attributes.
