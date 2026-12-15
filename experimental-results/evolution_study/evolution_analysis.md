# Evolution analysis

45 paired cells; 25 improved, 6 degraded, 14 unchanged on held-out data.

Positive delta_quality is better: AUC/accuracy unchanged in sign; RMSE negated. Optimization fitness is minimized and uses inner CV; held-out scores use outer folds.

Dataset | Metric | Cells | Initial mean | Evolved mean | Mean Δ quality | Improved / degraded / unchanged
--- | --- | ---: | ---: | ---: | ---: | ---
cholesterol | rmse | 9 | 51.6362 | 50.8142 | 0.822045 | 5 / 2 / 2
kc2 | roc_auc | 9 | 0.814321 | 0.822633 | 0.0083123 | 6 / 1 / 2
sensory | rmse | 9 | 0.834499 | 0.831647 | 0.00285233 | 3 / 0 / 6
socmob | rmse | 9 | 17.2985 | 17.1701 | 0.128421 | 4 / 2 / 3
vehicle | accuracy | 9 | 0.7829 | 0.78881 | 0.00591017 | 7 / 1 / 1

Cells where inner fitness improved while held-out quality deteriorated:
- kc2, seed 43, fold 2: Δ fitness quality 0.0132363, Δ test quality -0.00664251.
- vehicle, seed 43, fold 0: Δ fitness quality 0.0301418, Δ test quality -0.0106383.
- socmob, seed 42, fold 0: Δ fitness quality 0.987996, Δ test quality -0.862625.
- socmob, seed 44, fold 0: Δ fitness quality 0.106188, Δ test quality -0.0637143.
- cholesterol, seed 42, fold 0: Δ fitness quality 0.8901, Δ test quality -0.103061.
- cholesterol, seed 42, fold 2: Δ fitness quality 0.441639, Δ test quality -0.57493.

Datasets with no observed held-out improvement: none.

Measured composition time: 4708.41 seconds total; 104.63 seconds/cell on average.

Limits: these are descriptive paired results; folds and seeds are dependent. Do not pool metric magnitudes across datasets. There are nine descriptive pairs per dataset, with dependent seeds/folds; no significance test is claimed. Best evolved means best by fitness across recorded generations (including the retained baseline), not best test score or the last population. Time includes population initialization and evolutionary search; API fit and independent refit times are separate in runs.csv. Attempted evaluation counts are unavailable. See ../../README.md for source semantics, fixed inner split seed, and nondeterminism.

## Full-study execution and validation

Completed 45/45 requested pairs (5 datasets × seeds 42, 43, 44 × outer folds 0, 1, 2). Zero failed or skipped cells. The existing runner and configuration were used without modification; FEDOT and GOLEM were not modified. Final tuning was disabled in all cells. Execution ran on 18 November 2026, 04:09:21–05:29:21 (Asia/Ho_Chi_Minh).

Validated exact and unique cell coverage, configuration/budgets, finite scores, quality direction, dataset hashes, reconstructed split hashes, disjoint train/test indices, and convergence records matching the selected initial/evolved fitness. Source hashes before/after match. Details are in execution_manifest.json; console output is preserved in execution.log.

## Optimization fitness and runtime

Raw fitness is minimized: negative ROC AUC, negative accuracy, or positive RMSE. Fitness gain below is initial fitness minus evolved fitness, so positive means improvement. Values are means across nine pairs per dataset, not scores pooled across metrics.

Dataset | Initial fitness | Evolved fitness | Mean fitness gain | Fitness gains / 9 | Composition seconds/cell | Mean generations
--- | ---: | ---: | ---: | ---: | ---: | ---:
kc2 | -0.838329 | -0.844892 | 0.00656324 | 8 | 93.22 | 4.67
vehicle | -0.773444 | -0.787431 | 0.0139874 | 8 | 94.62 | 4.78
sensory | 0.738058 | 0.736411 | 0.00164744 | 3 | 114.73 | 4.67
socmob | 17.9284 | 17.6028 | 0.325598 | 6 | 106.91 | 4.56
cholesterol | 51.8352 | 50.6372 | 1.19801 | 7 | 113.68 | 4.67

Primary fitness improved in 32/45 pairs and was unchanged in 13/45; it did not deteriorate in any pair. Retaining the baseline in the best-so-far comparison makes this unsurprising and does not guarantee improved generalization. Of the 32 fitness improvements, 25 accompanied a test improvement, 6 a test degradation and 1 unchanged test score.

Total composition time (including initial-population evaluation): 4708.41 s (78.47 min). API fitting totaled 4772.53 s; this includes composition, preliminary assumption fits and final API refits and must not be added to composition time. Independent paired refit/evaluation totaled 23.40 s. Process wall time was 1 h 20 min, with 4775.73 s user CPU and 2.97 s system CPU. One CPU worker was configured. Peak resident memory was 502,584 KiB (490.8 MiB); no swaps were recorded. See process_resources.txt.

The histories contain 2098 distinct valid individual UIDs summed across cells; these are not all attempted evaluations.

## Convergence within the budget

Thirty cells recorded five completed evolutionary generations; fifteen recorded four. Stopping-condition messages: Max number of generations reached: 13; Time limit is reached: 32. The two-minute timeout is a soft limit checked around evaluations; some active evaluations overran it.

Among the 32 cells with a primary fitness gain, the median first improvement occurred at generation 3, and the median generation first attaining the final recorded best fitness was 4. Seven improving cells first reached their final recorded best at generation 5; improvements can therefore arrive late in this short budget. Thirteen cells never improved primary fitness. Short flat segments cannot establish asymptotic convergence or show that further evolution would be unproductive.

[Convergence curves](convergence.png) plot each seed/fold separately, with metric-specific axes. They show inner-CV quality, not held-out test trajectories. Legend placement was adjusted after running the unchanged analysis script so curves remain visible; no values or methodology changed.

## Degradation cases in original held-out units

Dataset | Seed | Fold | Metric | Initial test score | Evolved test score | Fitness gain
--- | ---: | ---: | --- | ---: | ---: | ---:
kc2 | 43 | 2 | roc_auc | 0.835849 | 0.829207 | 0.0132363
vehicle | 43 | 0 | accuracy | 0.787234 | 0.776596 | 0.0301418
socmob | 42 | 0 | rmse | 13.8951 | 14.7578 | 0.987996
socmob | 44 | 0 | rmse | 16.2817 | 16.3454 | 0.106188
cholesterol | 42 | 0 | rmse | 57.8251 | 57.9281 | 0.8901
cholesterol | 42 | 2 | rmse | 44.6975 | 45.2724 | 0.441639

All six degradation cases also improved optimization fitness. These observations demonstrate validation/test disagreement under this protocol; they do not identify its causal mechanism. Repeated selection on inner CV, finite-sample variation and refitting on larger training sets are possible contributors, not experimentally isolated explanations.

## Research summary for Stage 3: evolutionary pipeline optimization

Using five local tabular datasets, three seeds and three outer folds per seed, we compared the best evaluated initial-population pipeline with the best pipeline across recorded evolutionary generations and their archives. Candidates were selected solely by inner-CV fitness, then independently restored and refitted on the same outer training data before held-out evaluation. Final hyperparameter tuning was disabled.

Mean held-out performance improved on all five datasets, but only 25 of 45 individual comparisons improved; 14 were unchanged and 6 degraded. Mean gains were 0.008312 ROC AUC on kc2, 0.005910 accuracy on vehicle, and RMSE reductions of 0.002852 on sensory, 0.128421 on socmob and 0.822045 on cholesterol. Sensory showed the most unchanged comparisons (6/9). No dataset failed to improve in every cell, although many individual runs did not improve.

Optimization fitness improved in 32 comparisons, including all six held-out degradations. Thus evolutionary fitness improvement does not ensure improved generalization. Most improving runs first attained their final recorded best around generation 4, with some gains arriving at generation 5. The complete experiment required 80 minutes of wall time and about 491 MiB peak resident memory under a one-worker configuration.

These results describe the sampled datasets, restricted operation set, seeds, folds and short search budget. Folds/seeds reuse observations and are dependent; no statistical significance or universal benefit of evolution is claimed. Best evolved refers to recorded generation populations/archives, not every discarded offspring.
