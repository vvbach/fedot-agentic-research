# Autoresearch

Autoresearch is an academic prototype for studying agent-driven improvements to FEDOT under a fixed computational budget. This repository contains the implementation, one execution configuration, the hypothesis schema, and self-contained core tests. Historical analysis and experimental artifacts are kept separately.

## Method and strategies

Each iteration:

1. Generate a falsifiable research hypothesis from the assigned FEDOT source.
2. Develop a candidate modification in an isolated Git worktree.
3. Capture and validate the scoped patch.
4. Benchmark parent and candidate using paired, interleaved AMLB repetitions.
5. Evaluate the results and decide **KEEP**, **REJECT**, or **INCONCLUSIVE**.
6. Preserve accepted source, record the outcome, and continue within the original budget.

**Independent** research prompts receive the current source, objective, scope and budget without previous research records. **Recursive** prompts additionally receive bounded summaries of previous same-campaign hypotheses, outcomes and unresolved questions. The distinction is explicit in `runner.research_iteration()` and implemented by `memory.context()`.

Both strategies inherit accepted source changes within a campaign. Every new campaign starts from the configured baseline with empty memory. Records are saved for both strategies, but only Recursive receives them as subsequent research context. Confirmation is a terminal holdout report; it never changes screening selection or supplies later hypotheses.

The research prompt restricts access to current source and supplied context, excluding Git history, other checkouts and experiment artifacts. Development is restricted to declared target files. These information-access restrictions remain instruction-based.

## Architecture

```text
main.py                  operator CLI and explicit execution authorization
configs/research.yaml    runnable research configuration
schemas/hypothesis.json  structured research hypothesis
requirements.txt         controller and test dependencies
autoresearch/
  runner.py              research iterations, checkpoint recovery, terminal holdout
  agent.py               research/development prompts and process handling
  memory.py              bounded strategy-specific context and atomic JSON records
  evaluator.py           aggregation, uncertainty and acceptance formulas
  benchmark.py           official AMLB adapter, paired observations and calibration
  workspace.py           Git isolation, patch integrity and differential validation
  config.py              configuration loading and scientific validation
tests/                   core tests and synthetic configuration fixtures
licenses/                required third-party license notices
```

The core needs no historical artifacts. Calibration and experiment outputs are generated at execution time under `experiments/`, which is ignored by Git. The current reorganized implementation did not generate the historical results; original implementation snapshots remain in the external archive.

## Installation

Use Python 3.10 or newer on a POSIX system with Git. From the repository root:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -B -m pytest -q -p no:cacheprovider tests
```

PyYAML is the controller's only nonstandard import; pytest supports core tests and configured candidate validation. The test suite exercises the workflow using temporary repositories, synthetic observations and mocked agent/benchmark boundaries. Some adapter checks can skip when external source checkouts are unavailable. It does not require archived experiments or analysis dependencies.

Actual research additionally needs compatible external FEDOT and AutoMLBenchmark checkouts, their installed runtime environments, required benchmark data access, and the Codex CLI. Recorded source identities are:

| Component | Recorded identity |
| --- | --- |
| FEDOT | 0.7.5; `af30920c620b8ef5dde1e09a8ee6604ee3344620` |
| AutoMLBenchmark | `dfe8d21871e2dec2b7cab6c9fbfe3575ce4dadc6` |
| GOLEM / thegolem | 0.5.0; installation-origin metadata `602536101f93ed02ad9cbe0e4f9059c5cc1ba9db` |

Install each external project in its compatible environment and prepare AMLB's official FEDOT registration. These dependencies are not vendored or installed by requirements.txt. Full historical dependency locks are unavailable; installation-origin metadata does not certify complete experiment-time bytes.

Edit `configs/research.yaml` for your local checkouts, interpreter executables, Codex executable/model and output directory. `python` runs candidate validation, `amlb_python` runs AMLB, and `fedot_python` runs its isolated FEDOT child. Relative paths resolve from this repository root, regardless of config-file location. Preserve the intended scientific settings explicitly rather than rewriting historical configs or reusing incompatible calibration.

## Execution

Inspect commands with `.venv/bin/python -B main.py --help`. The default config is `configs/research.yaml`; select another with `--config <path>` before the subcommand.

For an authorized research run, generate fresh baseline calibration, check readiness, and start either strategy:

```bash
.venv/bin/python -B main.py prepare --authorize
.venv/bin/python -B main.py check
.venv/bin/python -B main.py run --strategy independent --authorize
.venv/bin/python -B main.py run --strategy recursive --authorize
```

`prepare` runs baseline benchmarks without agent calls, verifies existing calibration before reuse, and never overwrites calibration evidence. `check` performs read-only file/Git/calibration checks; before preparation it will report missing calibration. Each `run` creates a separate timestamp/UUID directory and uses the same configured budgets. Commands with `--authorize` launch real workloads; they are unnecessary for running the core tests.

Resume an interrupted campaign with `main.py resume --run-dir <run-directory> --authorize`. It uses the frozen checkpoint, retains spent slots/calls and the original deadline, and does not replay ambiguous attempts. Standalone candidate re-evaluation and the reproducibility CLI command are unsupported; baseline repeats are performed internally by `prepare`. All commands are sequential. Legacy mode/policy selectors, optional or scalar-path calibration, and fewer than two repetitions are rejected explicitly, including in frozen checkpoints. Earlier checkpoints containing removed options cannot resume; historical evidence remains unchanged.

## Validation and acceptance

The default config allows five candidates and ten research/development calls within 48 hours. Screening uses kc2, vehicle and cholesterol, seeds 42–44, folds 0–1 and three repetitions per arm. Every model job has 120 seconds, two cores and 4,096 MiB memory. Iris and credit-g are configured for confirmation. Exact tasks, metrics, scales, safety limits and timeouts are explicit in the config.

AMLB scores are already oriented, including losses. Repetitions aggregate into one task/seed/fold/metric unit and do not increase the paired sample count. Noise-aware unit gain is `(candidate_mean - baseline_mean) / metric_scale`; its noise is the larger of paired standard-deviation magnitude and baseline calibration noise, divided by that scale. Calibration noise is `max(abs(mean_b - mean_a), hypot(std_a, std_b))`. Unit margins use the configured multiplier; mean gain and margin average across units without dividing by the square root of sample size.

The default noise-aware policy requires complete matched observations and compatible calibration. A unit whose upper bound is below its regression limit causes REJECT; overlapping safety remains INCONCLUSIVE. KEEP requires every unit to be safe and the lower mean bound to strictly exceed both zero and the minimum gain. Only noise-aware evaluation and noise-aware regression safety are supported. These envelopes are engineering rules, not confidence intervals or significance tests.

Worktree, HEAD, scope, symlink/submodule, untracked-file, runtime-import and post-evaluation patch checks protect source identity. Candidate-only validation regressions are established against the pinned baseline. Shared failures, infrastructure errors, incomplete observations and uncertain gains do not become evidence of improvement. Process groups are terminated on timeout/interruption, and accepted commits are retained independently of temporary worktrees.

## Research findings and limits

Historical research comprised eight campaigns: two Focused pairs, one Expanded pair and one Broad-scope pair, historically labeled Unrestricted. Scope and objective changed chronologically, so these are not homogeneous experimental replicates. The broadest prompt still prioritized tabular AutoML and discouraged unrelated preprocessing.

The campaigns produced 40 candidates and 80 charged model calls. Thirty-nine candidates passed validation; 18 of 39 entered screening comparisons completed. Decisions were **0 KEEP, 1 REJECT, 39 INCONCLUSIVE**. Entered comparisons recorded 3,657 successful jobs and 555 explicit failures. All final sources remained at the baseline. Confirmation and cumulative predictive gains are unmeasured.

Recursive prompts exposed 37 of 40 possible prior records. Memory exposure or repeated mechanisms does not establish learning. Adaptive dependent candidates, selected known datasets, nonrandom chronology, incomplete comparisons, subjective coding and instruction-based access restrictions limit interpretation. The evidence establishes neither confirmed predictive improvement, statistical significance nor recursive learning. Live stochastic training and remote-model equivalence cannot be established by core tests.

Historical analysis, frozen campaign configs, reports, tables, figures, protocols, verification scripts and prior guides are preserved outside this repository in `../fedot-agentic-research-release-assets/autoresearch-research-archive.tar.gz`. Original implementation snapshots and raw evidence archives remain in that same external directory. This implementation does not read them. Original paths and research context are retained within the archive; archival checksums remain external.

Licensing remains a rights-holder decision; see [LICENSE.md](LICENSE.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Required upstream notices are retained under `licenses/`.
