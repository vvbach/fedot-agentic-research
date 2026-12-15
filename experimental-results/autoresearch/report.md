# Post-experiment analysis of autoresearch-minimal

This report is generated deterministically from existing artifacts. No research/development model, controller campaign, calibration, candidate test, or AMLB training is invoked by the analysis.

## Verified observations

- 8 enrolled campaigns and 40 candidates; 39 scoped validation passes.
- 18 complete screening comparisons out of 39 entered comparisons; 1 candidate(s) never entered benchmarking.
- 3657 successful observations and 555 explicit model-job failures among 4212 planned jobs in entered comparisons. Baseline/candidate roles are retained.
- Decisions: KEEP 0, REJECT 1, INCONCLUSIVE 39.
- 80 charged research/development calls in the recorded campaigns; zero additional calls by this analysis.
- Artifact consistency errors: 0. Warnings and historical-protocol discrepancies appear below.

Campaign identity is checked against the curated registry, frozen configuration hash, strategy/scope/objective, checkpoint completion/counters/history, summary, hypotheses, records, patches, and source-parent trajectory. Labels are ordered by checkpoint timestamps within strategy, not inferred solely from directory names. Calibration, pilot, ZIP copies and administrative entries are excluded from the main sample.

| Campaign | Configuration | Strategy | Experiment | Config verified | Final source |
| --- | --- | --- | --- | --- | --- |
| I01 | Focused | independent | 20261130-021823-b88676ab | True | af30920c620b |
| R01 | Focused | recursive | 20261130-175527-cef108c0 | True | af30920c620b |
| R02 | Focused | recursive | 20261201-221514-a48bb746 | True | af30920c620b |
| I02 | Focused | independent | 20261203-002659-af3e2ce0 | True | af30920c620b |
| I03 | Expanded | independent | 20261203-192520-2c617418 | True | af30920c620b |
| R03 | Expanded | recursive | 20261204-084835-c6d6edf5 | True | af30920c620b |
| I04 | Unrestricted | independent | 20261205-001513-e0efc655 | True | af30920c620b |
| R04 | Unrestricted | recursive | 20261205-115039-fba05d4e | True | af30920c620b |

Full frozen configurations and input hashes are in [configurations.json](tables/configurations.json) and [input_manifest.json](tables/input_manifest.json). The current YAML files are not treated as immutable historical snapshots: in particular, formal-expand.yaml now describes the Unrestricted treatment.

## Configuration-specific comparisons

Focused has two campaigns per strategy; Expanded and Unrestricted each have one. The latter also changes the objective. These groups and the four pairs are not homogeneous replicates. Rates below show both complete/entered comparisons and complete/all allocated slots, so a validation failure cannot improve reported research yield by removing a difficult candidate from the denominator.

| Campaign | Validation | Complete / entered | Complete / slots | Job success | Candidate-arm success | Accepted |
| --- | --- | --- | --- | --- | --- | --- |
| I01 | 5/5 | 0/5 | 0/5 | 462/540 | 0.7111 | 0 |
| R01 | 5/5 | 3/5 | 3/5 | 468/540 | 0.7333 | 0 |
| R02 | 5/5 | 3/5 | 3/5 | 502/540 | 0.8593 | 0 |
| I02 | 5/5 | 1/5 | 1/5 | 396/540 | 0.4667 | 0 |
| I03 | 5/5 | 0/5 | 0/5 | 425/540 | 0.5741 | 0 |
| R03 | 5/5 | 3/5 | 3/5 | 468/540 | 0.7333 | 0 |
| I04 | 4/5 | 4/4 | 4/5 | 432/432 | 1 | 0 |
| R04 | 5/5 | 4/5 | 4/5 | 504/540 | 0.8667 | 0 |

| Configuration | Strategy | Campaign n | Mean complete/entered | Mean complete/slots | Mean candidate job success |
| --- | --- | --- | --- | --- | --- |
| Focused | independent | 2 | 0.1 | 0.1 | 0.5889 |
| Focused | recursive | 2 | 0.6 | 0.6 | 0.7963 |
| Expanded | independent | 1 | 0 | 0 | 0.5741 |
| Expanded | recursive | 1 | 0.6 | 0.6 | 0.7333 |
| Unrestricted | independent | 1 | 1 | 0.8 | 1 |
| Unrestricted | recursive | 1 | 0.8 | 0.8 | 0.8667 |

Descriptive means weight campaigns equally. No tests of statistical significance or confidence intervals are used. A higher observed completion rate is a software/research reliability finding, not established predictive improvement. Complete-case gains are selected by successful execution and cannot be treated as an unbiased strategy effect.

![Completion](figures/01_benchmark_completion.png)

Circles show campaign values; black diamonds show complete/allocated-slot yield. Numerators/denominators above bars refer to entered comparisons. These markers are not uncertainty intervals.

## Hypotheses and mechanisms — provisional coding

Classification rules use file paths, hypotheses, and patch changes. Exact artifact duplicates, equivalent causal fingerprints and related-but-distinct changes are separate. Target operations, conditional scope and mixture probabilities distinguish related mutation/seed hypotheses. Neither a repeated title nor a changed title alone determines equivalence. Every suggested label remains provisional unless a reviewer explicitly supplies a verified override and notes.

| Campaign | Provisional unique fingerprints | Novelty | Exact artifact repeats | Equivalent repeats | Mechanism families | Modified files |
| --- | --- | --- | --- | --- | --- | --- |
| I01 | 3 | 0.6 | 0 | 2 | 2 | 3 |
| R01 | 4 | 0.8 | 0 | 1 | 3 | 3 |
| R02 | 5 | 1 | 0 | 0 | 3 | 3 |
| I02 | 4 | 0.8 | 0 | 1 | 2 | 2 |
| I03 | 5 | 1 | 0 | 0 | 3 | 3 |
| R03 | 5 | 1 | 0 | 0 | 2 | 2 |
| I04 | 5 | 1 | 0 | 0 | 2 | 3 |
| R04 | 5 | 1 | 0 | 0 | 2 | 2 |

The first hypothesis is new within its campaign by construction; use iteration-level rows to distinguish post-first novelty. Richness, entropy and effective-family counts are reported with candidate counts. Cross-campaign exact/equivalent/related pairs are exported separately. Classification uncertainty is not a new independent replicate or an automatic scientific validity check.

Manually verified classification rows: 40/40. Copy [classification_review.csv](tables/classification_review.csv) to an input file outside results, edit labels, set verified=true and add review notes; rerun with --classifications. The default analysis/manual_classifications.csv is empty. Generated output is overwritten; input reviews are not.

![Mechanisms](figures/02_hypothesis_mechanisms.png)

![Novelty](figures/03_novelty_repetition.png)

## Failure evidence and causality

| Reported model-job subtype | Jobs |
| --- | --- |
| dtype_casting_error | 15 |
| hyperopt_search_space_error | 540 |

Model-job errors are counted once by job key, never by the number of duplicated aggregate diagnostics or repeated traceback lines. Validation regressions count candidates, timeouts count subprocesses, and performance uncertainty counts complete comparisons; these are different units.

| Category | Counting unit | Count across the artifact inventory |
| --- | --- | --- |
| candidate_validation_regression | candidate | 1 |
| dtype_casting_error | job | 15 |
| hyperopt_search_space_error | job | 540 |
| incomplete_successful_benchmark | comparison | 21 |
| infrastructure_failure | diagnostic | 0 |
| malformed_benchmark_output | job | 0 |
| missing_benchmark_evidence | job | 0 |
| model_evaluation_failure | job | 0 |
| performance_uncertainty | comparison | 18 |
| timeouts | subprocess | 0 |

Hyperopt failures report invalid bounds (nan and -inf). Saved patches repeatedly pre-log support for hp.loguniform, while the installed GOLEM helper applies np.log again. The logged domain rejection plus this static mismatch supports a specific explanation, but exact runtime parameter labels are not always logged. Evolutionary and final-tuner consumers need not interpret the same metadata identically. Do not infer that every prelogged patch necessarily failed: an affected operation may never be used.

Dtype tracebacks reach FEDOT inverse target decoding, LabelEncoder.inverse_transform and NumPy take with floating labels used as integer indices. This is a confirmed failure boundary. Target promotion during resampling or altered graph selection is a possible upstream cause, not established provenance. A candidate-only occurrence is not by itself proof of patch causality.

The invalid candidate has a stored baseline differential for `test/unit/composer/test_mutation_params.py::test_parameters_changer_return_correct`. No new candidate tests were executed. Full log excerpts and patch references are in [failure_investigations.json](tables/failure_investigations.json). Analysis-time helper/source snapshots are versioned in `analysis/reference_sources.json` and exported with hashes in [source_references.json](tables/source_references.json); no contemporaneous dependency source hashes were recorded, so their exact campaign-time identity cannot be independently certified.

![Failures](figures/05_benchmark_failures.png)

![Decisions](figures/04_candidate_decisions.png)

## Predictive gains and missing evidence

For complete units, gain = (mean candidate - mean paired parent)/frozen metric scale. Repetitions use sample standard deviation; margin = noise_multiplier × max(hypot(parent_sd,candidate_sd)/scale, calibration_noise/scale). Candidate gain and margin are arithmetic means over required units, with no square-root sample-size reduction. Recomputed values are checked against recorded decisions. The envelopes are heuristic engineering envelopes, **not statistical confidence intervals**.

| Candidate | Normalized gain | Heuristic margin | Lower | Upper | Original decision |
| --- | --- | --- | --- | --- | --- |
| R01-C01 | 0.001554 | 0.05736 | -0.05581 | 0.05892 | INCONCLUSIVE |
| R01-C03 | 0.0243 | 0.04432 | -0.02002 | 0.06861 | INCONCLUSIVE |
| R01-C05 | 0.001655 | 0.05551 | -0.05386 | 0.05717 | INCONCLUSIVE |
| R02-C02 | 0.002096 | 0.04914 | -0.04704 | 0.05123 | INCONCLUSIVE |
| R02-C04 | 0.004246 | 0.04996 | -0.04571 | 0.0542 | INCONCLUSIVE |
| R02-C05 | 0.004006 | 0.04627 | -0.04226 | 0.05027 | INCONCLUSIVE |
| I02-C03 | 0.0009779 | 0.04597 | -0.04499 | 0.04694 | INCONCLUSIVE |
| R03-C01 | -0.003731 | 0.04639 | -0.05013 | 0.04266 | INCONCLUSIVE |
| R03-C03 | 0.006135 | 0.0494 | -0.04327 | 0.05554 | INCONCLUSIVE |
| R03-C05 | 0.003319 | 0.05217 | -0.04885 | 0.05549 | INCONCLUSIVE |
| I04-C01 | -0.0003834 | 0.05074 | -0.05112 | 0.05036 | INCONCLUSIVE |
| I04-C02 | 0.002523 | 0.05354 | -0.05102 | 0.05606 | INCONCLUSIVE |
| I04-C03 | -0.00843 | 0.05954 | -0.06797 | 0.05111 | INCONCLUSIVE |
| I04-C05 | 0.005062 | 0.04869 | -0.04363 | 0.05375 | INCONCLUSIVE |
| R04-C01 | 0.005948 | 0.05045 | -0.04451 | 0.0564 | INCONCLUSIVE |
| R04-C02 | 0.006442 | 0.04931 | -0.04287 | 0.05575 | INCONCLUSIVE |
| R04-C03 | -0.003061 | 0.051 | -0.05406 | 0.04794 | INCONCLUSIVE |
| R04-C05 | 0.001516 | 0.05195 | -0.05043 | 0.05347 | INCONCLUSIVE |

22 candidate-level gains remain NA because benchmarking was incomplete or not entered. Partial finite rows are preserved for diagnostics and not promoted to a complete-case mean. Missing results are never zero. All final accepted sources equal the baseline in these artifacts; confirmation was skipped rather than measured. Therefore final confirmation gains, measured cumulative improvement and predictive gain-per-call/hour are NA. No confirmed predictive improvement is established. Incremental screening gains against evolving parents must not be summed as cumulative improvement.

![Gains](figures/06_normalized_gains.png)

NA text occupies a label position, not a zero-score marker. Points and horizontal envelopes represent only complete comparisons, including negative gains.

## Actual research memory and learning

| Recursive campaign | Records supplied / all prior | Prompts omitting records | Repeated exposed unsuccessful fingerprint | Observed Hyperopt recurrence with feedback |
| --- | --- | --- | --- | --- |
| R01 | 9/10 | 1 | 0 | 1 |
| R02 | 9/10 | 1 | 0 | 0 |
| R03 | 10/10 | 0 | 0 | 1 |
| R04 | 9/10 | 1 | 0 | 0 |

Actual Recursive prompts supply 37 of 40 possible prior records. 3 prompts omit at least one earlier record. Records are matched against title and mechanism, not assumed present because checkpoint history contains them. Missing older records recovered from earlier prompts can be tested against the actual character budget. Complete-record omission is distinguished from broken/truncated JSON.

Repeated unsuccessful fingerprints are split into exposed and not currently exposed. Prelogged-bound risks after visible Hyperopt feedback are separated from actually recurring Hyperopt job errors. A risky patch with no observed runtime failure is not counted as an observed repeat failure. Repeated uncertain mechanisms can be intentional refinements; a repeat alone is not proof of poor learning.

Manually verified learning assessments: 40. Automated lexical references and exposed relationships are review candidates only. Successful learning requires accurate reference to supplied evidence, a concrete adaptation and patch support. Memory presence, an improving score or generic language about prior outcomes alone is insufficient. Without manual verification, adaptation-success counts remain NA rather than a manufactured zero. Independent prompts are checked for absence of history.

![Memory](figures/07_memory_retention.png)

## Recorded cost and efficiency

| Campaign | Charged calls | Observed invocations | Benchmark-hours | Complete screens/hour | Wall-clock duration | Agent-call duration |
| --- | --- | --- | --- | --- | --- | --- |
| I01 | 10 | 10 | 14.18 | 0 | NA | NA |
| R01 | 10 | 10 | 13.14 | 0.2284 | NA | NA |
| R02 | 10 | 10 | 13.88 | 0.2161 | NA | NA |
| I02 | 10 | 10 | 11.28 | 0.08865 | NA | NA |
| I03 | 10 | 10 | 12.91 | 0 | NA | NA |
| R03 | 10 | 10 | 12.56 | 0.2389 | NA | NA |
| I04 | 10 | 10 | 11.13 | 0.3594 | NA | NA |
| R04 | 10 | 10 | 13.25 | 0.3019 | NA | NA |

Benchmark-hours sum each launched seed-subprocess execution once, including failed jobs/attempts and both arms. They measure occupied benchmark elapsed time, not CPU-hours or remote-model compute. Validation durations are exported separately. Charged calls are controller budget reservations, not provider billing.

Exact campaign completion timestamps and per-call agent durations are not stored in the available structured artifacts. Filesystem mtimes can change on copying/extraction and are deliberately excluded from deterministic metrics. Those durations remain NA. A separately named observed-span lower bound uses checkpoint start and the latest recorded AMLB UTC event, not a claimed total research runtime. No positive residual is automatically attributed to agent time.

![Efficiency](figures/08_computational_agent_efficiency.png)

Throughput is complete screening comparisons per benchmark-hour, **not predictive improvement per hour**. The latter and gain per Codex call are unavailable because no confirmation gain was measured.

## Discrepancies, design fidelity and validity limits

| Severity | Code | Source / finding |
| --- | --- | --- |
| warning | design_changed_from_previous_plan | Earlier plan has six campaigns; observed verified design has eight with scope/objective amendments. |
| warning | historical_freeze_reference_drift | FORMAL_EXPERIMENTS.md |
| warning | historical_freeze_reference_drift | FORMAL_PROTOCOL.md |
| warning | historical_freeze_reference_drift | README.md |
| warning | historical_freeze_reference_drift | autoresearch/agent.py |
| warning | historical_freeze_reference_drift | autoresearch/runner.py |
| warning | historical_freeze_reference_drift | experiments/reproducibility-20261127T130406Z-1540bb60/calibration.json |
| warning | historical_freeze_reference_drift | experiments/reproducibility-20261127T155116Z-f3ceb4e5/calibration.json |
| warning | historical_freeze_reference_drift | formal.yaml |
| warning | historical_freeze_reference_drift | formal_campaigns.json |
| warning | historical_freeze_reference_drift | main.py |
| warning | historical_freeze_reference_drift | pilot.yaml |
| warning | historical_freeze_reference_drift | pilot2-calibrated.yaml |
| warning | historical_freeze_reference_drift | tests/test_benchmark_failures.py |
| warning | historical_freeze_reference_drift | tests/test_pilot2_methodology.py |
| warning | historical_freeze_reference_drift | tests/test_reproducibility.py |
| warning | historical_freeze_reference_drift | tests/test_resume.py |
| warning | unrestricted_prompt_still_restrictive | Unrestricted objective/path context changed, but actual prefix still prioritizes tabular AutoML and avoids unrelated preprocessing. |

The earlier formal document allocated six campaigns; the observed design contains eight and changes scope and then objective. Current root freeze/YAML references may be historical or overwritten; configuration identity is verified against each checkpoint snapshot. Actual prompts retain the common tabular-priority prefix and instruction to avoid unrelated preprocessing even for the Unrestricted context, limiting fidelity of that label. This is an observed design discrepancy, not a controller change by this analysis.

Limitations include two Focused pairs versus one pair in each other configuration, nonrandom chronological order, stochastic time-limited training/model calls, known benchmark datasets, dependent seeds/folds/repeats and adaptive candidates, selection into complete cases, subjective provisional mechanism coding, omitted research records and unknown model attention, instruction-based information isolation, no per-campaign controller/dependency source hash, incomplete timing metadata, and no new confirmation measurements. Campaigns—not fits, candidates, folds or seeds—are the strategy-level units. No statistical significance, homogeneous four-pair effect or broad predictive superiority is claimed.

## Supplementary pooled description only

| Strategy | Campaigns across mixed treatments | Complete / entered | KEEP | REJECT | INCONCLUSIVE |
| --- | --- | --- | --- | --- | --- |
| independent | 4 | 5/19 | 0 | 1 | 19 |
| recursive | 4 | 13/20 | 0 | 0 | 20 |

These pooled counts mix scope/objective treatments and are not homogeneous replicate estimates.

## Reproduction and exports

From the project directory, using the existing environment with Matplotlib/PyYAML:

```bash
../automlbenchmark/frameworks/FEDOT/venv/bin/python -B analysis/main.py
../automlbenchmark/frameworks/FEDOT/venv/bin/python -B -m pytest -q -p no:cacheprovider analysis/tests
```

Protected input inventory: 23663 files. Outputs: CSV/JSON datasets under tables/, eight figures in PNG/SVG/PDF under figures/, and an output_manifest.json with content hashes. No run timestamp or filesystem mtime is embedded. See ../ANALYSIS.md for schemas, coding workflow, failure categories and reproducibility guarantees. Original inputs are rehashed after generation.
