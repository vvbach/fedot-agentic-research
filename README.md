# Focused AutoResearch Experiments

This branch contains selected experimental results and validation
evidence from the focused investigation of FEDOT preprocessing.

## Research objective

Investigate the performance gap between FEDOT and competing AutoML
frameworks on the Phishing dataset, identify its cause, and evaluate
the proposed improvement on other datasets.

## Implemented improvement

AutoResearch identified an inconsistency in categorical feature
representation between fit and predict.

The generated patch preserves fitted category labels for
low-cardinality numerical features during prediction.

- Modified file: `fedot/preprocessing/data_types.py`
- Baseline commit: `af30920c`
- Candidate commit: `cfa57739`
- FEDOT Pull Request: [#1484](https://github.com/aimclub/FEDOT/pull/1484)

## Ablation results

| Dataset | Baseline AUC | Candidate AUC | Mapping disabled |
|---|---:|---:|---:|
| Phishing | 0.773566 | 0.996906 | 0.774849 |
| Churn | 0.815139 | 0.915810 | 0.815139 |

The ablation study confirms that fitted category label reuse accounts
for almost all of the observed improvement on these two datasets.

## Regression tests

| Version | Passed | Failed |
|---|---:|---:|
| Baseline | 5 | 2 |
| Candidate | 7 | 0 |

## Transferability

The improvement was evaluated on additional datasets.
A reproducible regression was observed on Australian and investigated
through mapping ablation and fixed-pipeline diagnostics.

The overall confirmation result was INCONCLUSIVE due to uncertainty
in regression safety. Universal improvement is therefore not claimed.

## Repository structure

- `configs/` — focused research configurations.
- `experiments/phishing/` — accepted hypothesis, patch and evaluation.
- `experiments/transfer-*/` — cross-dataset evaluation.
- `experiments/ablation-mapping-*/` — mapping ablation results.
- `experiments/diagnostic-australian-*/` — regression diagnostics.
- `diagnostics/` — regression test evidence.

Only selected experimental artifacts are included.
Full execution logs and auxiliary research scripts are retained separately.
