# ABI–AKI model training plan

Predict new AKI after ICU hour 24 through day seven or earlier exit in MIMIC-IV 3.1 `updated_v1`. Use the **Advanced** feature set for both fixed settings and tuning. “Fixed settings” refers to the model hyperparameters. The historical **Baseline** set contains nine static predictors. Notebook **02** selects a single model. **03** evaluates the frozen XGBoost configuration, **04** studies feature ablation, **05** examines subgroups and **06** interprets the final model.

## Where to find results

| Notebook in `notebooks/` | What it shows | Key files per run |
| --- | --- | --- |
| [01_fixed_settings.ipynb](../notebooks/01_fixed_settings.ipynb) | Five-fold scores and curves for logistic regression, random forest, XGBoost and CatBoost with fixed settings (20 fits). | `summary_metrics.csv`, `figures/` |
| [02_tuning_and_selection.ipynb](../notebooks/02_tuning_and_selection.ipynb) | Optuna trials, fixed vs. tuned comparison, paired fold scores, OOF curves, one selected model and frozen cutoff. | `trials.csv`, `best_params.json`, `comparison.csv`, `leaderboard.csv`, `selection.json` |
| [03_final_evaluation.ipynb](../notebooks/03_final_evaluation.ipynb) | Single held-out evaluation of original XGBoost probabilities. | Test metrics, 95% intervals, curves, confusion matrix, private model and predictions |
| [04_feature_ablation.ipynb](../notebooks/04_feature_ablation.ipynb) | Compare six feature sets using the five development folds. | [Paired changes in AP, AUROC and Brier](../reports/FEATURE_ABLATION_20261213.md) |
| [05_subgroup_analysis.ipynb](../notebooks/05_subgroup_analysis.ipynb) | Examine ten prespecified subgroups using the saved Step 03 predictions. | [Group sizes, rates, scores and intervals](../reports/SUBGROUP_ANALYSIS_20261213.md) |
| [06_interpretation.ipynb](../notebooks/06_interpretation.ipynb) | Explain the frozen model on development data. Check fold ranks and compare saved logistic coefficients. | [SHAP, total gain and coefficient summaries](../reports/INTERPRETATION_20261214.md) |

**Decision · 2026-12-13.** Comparison and tuning share notebook 02. The fixed and tuned runs remain unchanged. Only the primary model continues, so the three other architectures remain development comparators. The separate comparison notebook is no longer needed.

| Directory under `experiments/` | Purpose |
| --- | --- |
| `01_fixed_settings/run_002/` | Verified fixed configurations and OOF predictions |
| `02_tuning/run_001/` | Original Optuna trials, best settings, verified pipelines and OOF predictions |
| `02_tuning_and_selection/run_001/` | Original AP-based CatBoost selection, preserved for the audit trail |
| `02_tuning_and_selection/run_002/` | **Active selection** · XGBoost trial 35 after post-hoc development review |
| `03_final_evaluation/run_001/` | **Completed** · Single internal test evaluation and frozen pipeline |
| `04_feature_ablation/run_001/` | **Completed** · 30 development fits, exact trial 35 reference replay and 25 paired comparisons |
| `05_subgroup_analysis/run_001/` | **Completed** · 10 subgroups, 2,000 patient resamples per group and no new scoring |
| `06_interpretation/run_001/` | **Completed** · Development-only TreeSHAP, total gain, rank stability and logistic regression appendix |

## How we choose

1. **Rank configurations by mean average precision (AP).** Compute AP separately on each of the [five saved validation folds](DATA_PIPELINE.md#five-fold-model-selection) and average the five scores equally. Reuse the folds for every trial without nested CV. Report mean ± sample SD for AP, AUROC and Brier score.
2. **Keep original settings eligible.** Choose the better of fixed and tuned settings per algorithm and rank the resulting four by the same rule. Use lower mean Brier only on exact AP ties at full precision. Show paired fold differences. All four tuned settings improved on their fixed counterparts in this run.
3. **Freeze one model and cutoff.** The final architecture choice was revised after reviewing the development results, as documented below. Verify one out-of-fold (OOF) prediction per development patient per configuration, matching original folds and labels with zero test overlap. Plot pooled ROC, precision–recall, calibration and decision curves. Maximize Youden's J (sensitivity + specificity − 1) on the primary model's pooled OOF predictions. Other cutoffs are descriptive.
4. **Evaluate once in 03.** Refit preprocessing and XGBoost on all 2,201 development patients. Score the 390 held-out patients once. Keep original risks and the exact development cutoff. Report AP, AUROC, Brier, calibration-in-the-large, joint calibration intercept and slope, ROC, precision–recall, calibration and decision curves. Include a confusion matrix, sensitivity, specificity, PPV, NPV, accuracy, balanced accuracy and F1. Use 2,000 patient-level percentile bootstrap draws with seed 42 for 95% intervals. Never tune the model or cutoff on these patients.

## Decisions recorded before testing · 2026-12-13

We dropped the separate logistic recalibration experiment. Development calibration-in-the-large was −0.0283 and slope was 1.083. These summaries motivated retaining the original probabilities but may hide local discrepancies. Assess calibration on the held-out patients without changing their predictions. The [evaluation settings](../configs/training/final_evaluation.json) bind the choice to the verified selection and define the following secondary analyses before evaluating the test set.

- **04 · Feature ablation.** Compare A full Advanced, B nine static Baseline features, C remove all six creatinine summaries, D remove urine volume and coverage, E remove both C and D, F remove completed fluid volume and vasopressor, ventilation, mannitol and hypertonic saline indicators. Remove columns before preprocessing so associated missingness indicators also disappear. Keep outcomes, eligibility, five development folds and trial 35 hyperparameters fixed. Refit preprocessing in each training fold. Report paired fold changes in AP, AUROC and Brier relative to A. These are exploratory comparisons on reused development folds.
- **05 · Subgroups.** Reuse saved test probabilities and the common frozen cutoff by age under 65 versus 65 or older, recorded sex, documented CKD versus no prior documentation, and overlapping retrospective flags for traumatic brain injury, subarachnoid hemorrhage, intracerebral hemorrhage and ischemic stroke. Keep subtype flags out of predictors. Report missing membership separately. Include counts, prevalence, AP, AUROC, Brier, sensitivity, specificity and patient-bootstrap intervals where estimable. Treat small strata as exploratory. No refitting or threshold selection.
- **06 · Interpretation.** Use global SHAP summaries from the saved model. Keep individual explanations private.

## Selection results

CatBoost trial 34 led XGBoost trial 35 on three of five folds. Its mean AP advantage was 0.000551. The original AP rule selected CatBoost. **Post-hoc decision before testing** · After reviewing the development metrics, we chose **tuned XGBoost only** for its higher mean AUROC, lower mean Brier and pooled calibration slope closer to one. This choice supersedes the AP-only decision and leaves the ranking intact. The small AP difference on reused development folds does not establish superiority on unseen patients.

| Algorithm | Fixed AP | Tuned AP | Tuned AUROC | Tuned Brier |
| --- | ---: | ---: | ---: | ---: |
| CatBoost | 0.82504 | 0.83227 | 0.73205 | 0.19493 |
| XGBoost | 0.82276 | 0.83172 | 0.73332 | 0.19335 |
| Random forest | 0.81239 | 0.82884 | 0.73068 | 0.19666 |
| Logistic regression | 0.81714 | 0.82633 | 0.72547 | 0.19515 |

Use the full-precision cutoff from `selection.json`. Original XGBoost probability ≥ `0.7019386887550354` gives 845 TP, 186 FP, 580 TN and 590 FN on the same OOF predictions used for threshold selection. The pooled calibration slope was 1.083, compared with 1.359 for tuned CatBoost. An independent solver verified the calibration estimates after macOS matrix multiplication warnings. These are retrospective development results.

## Run the fixed-settings experiment

Open [01_fixed_settings.ipynb](../notebooks/01_fixed_settings.ipynb) with the project's Python 3.12 kernel. The executed notebook shows aggregate results from `run_002`. Run all cells to check the stored results against the manifest. A fresh `RUN_ID` trains and verifies 20 fold pipelines using the [fixed settings](../configs/training/fixed_settings.json). The same experiment can run from the repository root without Jupyter.

```sh
uv pip install --python .venv/bin/python -r requirements-training.lock
.venv/bin/python -m abi_aki.training.fixed_settings --run-id run_003
```

The [environment lock](../requirements-training.lock) records the macOS arm64 environment. On this Mac, XGBoost also needs Homebrew's `libomp`. Use the local release and CV directories under `data/mimiciv_3_1/releases/`. The command requires a new run ID and never writes to the release.

Each model directory includes `fold_metrics.csv`, `oof_predictions.csv` and five bundles under `models/`. Use `float_precision="round_trip"` when reading the CSV probabilities. Each bundle contains a raw-predictor pipeline, the ordered feature list and time windows. Stage 01 stores no frozen threshold. Its pooled Youden results in `oof_diagnostics.csv` are exploratory.

**Run history.** The experiment directory and stage label were renamed after training. The stored source hashes retain the names and contents of files at fit time. The first execution used short decimal strings for XGBoost probabilities. Use `run_002`, which checks exact probability round trips and retains the same rankings. macOS Accelerate emitted matrix multiplication warnings. All saved pipelines reproduced the validation probabilities. Independent sums verified the logistic predictions and a separate solver verified the calibration estimates.

## Run tuning and selection

Open [02_tuning_and_selection.ipynb](../notebooks/02_tuning_and_selection.ipynb) with the project Python 3.12 kernel. Run all cells with `RUN_ID = "run_001"` and `SELECTION_ID = "run_002"` to verify both saved runs and display the aggregate results. A fresh selection ID repeats comparison from the saved predictions without model fitting. The [reviewed decision](../configs/training/selection.json) is bound to this tuning manifest and trial. A fresh tuning study requires a separate decision.

To repeat **only the comparison** from the repository root, use a fresh output ID.

```sh
.venv/bin/python -m abi_aki.training.selection --tuning-id run_001 --run-id run_003 --decision configs/training/selection.json
```

Omitting `--decision` reproduces the original AP-only rule. For 03, read `experiments/02_tuning_and_selection/run_002/selection.json`.

To run a separate **new search** into an unused tuning ID, use the following command.

```sh
.venv/bin/python -m abi_aki.training.tuning --run-id run_002
```

The [tuning configuration](../configs/training/tuning.json) specifies the source run, sampler seed and search spaces. Unchanged settings come from the fixed run. All four models remain unweighted. The five verified development folds are cached in memory during the search. Every trial evaluates all five folds, with no pruning or validation-based early stopping. Studies and trials run sequentially with seed 42 and up to four training threads per tree model. Tuned random forests sum predictions on one thread to keep the order of additions reproducible.

| Algorithm | Trials | Search |
| --- | ---: | --- |
| Logistic regression | 20 | Log-spaced grid of L2 regularization strengths via `C` |
| Random forest | 30 | TPE over depth, leaf size and feature sampling with 400 trees |
| XGBoost | 50 | TPE over tree count, learning rate, depth, child weight, row and column sampling and L2 penalty |
| CatBoost | 50 | TPE over iteration count, learning rate, depth, L2 leaf penalty and split randomness |

Each Tree-structured Parzen Estimator (TPE) study includes ten initial random trials in its budget. The 150 trials require 750 fold fits. After tuning, 20 additional fits reproduce each algorithm's best trial, verify its metrics exactly and save the pipelines and out-of-fold probabilities in the same layout as 01. Trial numbers start at zero within each algorithm.

- `trials.csv` contains all evaluated settings, durations and mean ± sample SD for AP, AUROC and Brier score. `trial_fold_metrics.csv` contains the individual scores.
- `best_params.json` contains the complete model settings to pass to the shared model builder. `manifest.json` records the best trial IDs, source manifest hash, original configuration, data hashes, seeds, versions and run checksums.
- `fold_metrics.csv` and `summary_metrics.csv` describe the four tuned candidates. Each model's local subdirectory contains five replayable bundles, its fold scores and private OOF predictions. The notebook displays aggregate trial histories and paired fold differences.

### Selection outputs

The selection runner rechecks the two source manifests and recomputes all 40 sets of validation scores from the private OOF files. Its output directory contains aggregate artifacts only.

- `comparison.csv` summarizes all eight configurations. `fold_metrics.csv` preserves the paired scores. `leaderboard.csv` ranks one configuration per algorithm.
- `oof_diagnostics.csv` includes confusion counts, threshold metrics and calibration. Only the row marked `frozen` advances. `decision_curve.csv` and `figures/` support the four-model comparison.
- `selection.json` is the input to 03. It identifies the selected architecture, parameters, source trial, OOF path and hash, full-precision cutoff and data provenance. Verify the OOF file hash before loading the selected probabilities. The source fold bundles retain their original empty thresholds.
- `manifest.json` records the two source manifest hashes, code revision, source hashes and output checksums.

Reusing validation folds for tuning and selection can inflate the best development scores. Keep the test partition sealed until 03.

## Final evaluation

[Notebook 03](../notebooks/03_final_evaluation.ipynb) displays the [reviewed aggregate results](../reports/FINAL_EVALUATION_20261213.md) and four curves. Run all cells using the project kernel. The following terminal command also verifies the saved checksums and prints the scores.

```sh
.venv/bin/python -m abi_aki.training.final_evaluation
```

The original execution used `--evaluate-once`. It verified the selected trial and cutoff from development, reserved `03_final_evaluation/run_001`, fitted on raw development predictors and checked the serialized pipeline on development examples. It verified the raw test partition against the release and assignment file and made a single prediction pass. The existing directory blocks a second scoring run. Preserve the directory and its private files.

- `scoring.json` records the checkpoint before reporting. If the aggregate report is interrupted, the default command can complete it from checksummed predictions without touching the test partition. The final `manifest.json` covers the report and checkpoint.
- `test_metrics.csv`, `confusion_matrix.csv`, `calibration.csv`, `decision_curve.csv` and `figures/` contain aggregate results. The reported slope and intercept are diagnostic estimates. The saved classifier still uses the original scale.
- The private `model.joblib` bundles preprocessing, XGBoost, feature names, outcome window, cutoff and selection. `feature_metadata.json` documents the fitted rules. For 05, verify the checksum for `test_predictions.csv`, join privately by patient and preserve the original flag. Never use 03 to optimize later experiments.

## Feature ablation

[Notebook 04](../notebooks/04_feature_ablation.ipynb) displays [the development results](../reports/FEATURE_ABLATION_20261213.md). Full Advanced achieved mean AP 0.83172 versus 0.76134 with static predictors alone. Of C–F, removing urine output produced the largest drop in AP (0.02503). The findings are exploratory because these folds guided model selection.

The runner reads the ablation definitions from `configs/training/final_evaluation.json`, verifies the active stage 02 selection, and loads only the original training and validation splits and saved development folds. It uses the saved assignments directly. It fits the preprocessor after selecting each raw feature set and checks all retained columns against the original transformed fold. A must reproduce the stage 02 development predictions and scores exactly before B–F run.

To verify the saved run, execute the notebook with `RUN_ID = "run_001"` or use the following command from the repository root.

```sh
.venv/bin/python -m abi_aki.training.feature_ablation --run-id run_001 --reuse
```

Reusing an existing ID verifies its input and output checksums. An unused ID starts 30 fits. Omit `--reuse` with a fresh ID to reject any existing directory. All results stay under `experiments/04_feature_ablation/<run_id>/`.

- `fold_metrics.csv` and `summary_metrics.csv` contain absolute performance. `paired_fold_deltas.csv` and `paired_summary.csv` give variant minus A, with equal-weight means and sample SD across folds.
- Each A–F directory contains `features.json`, fold scores, private OOF probabilities and five fitted pipelines. The manifest records the source hashes, selected settings and run checksums. Only reviewed aggregates leave the run directory.

## Subgroup analysis

[Notebook 05](../notebooks/05_subgroup_analysis.ipynb) displays the [ten prespecified subgroup results](../reports/SUBGROUP_ANALYSIS_20261213.md). The original cutoff identified 17 of 52 AKI cases in the SAH group and 61 of 79 in the ICH group. All 390 patients had complete membership fields. The four ABI subtypes overlap. Only three patients in the documented CKD group had no AKI, so its specificity is especially uncertain.

Use the project kernel or verify the saved aggregates from the repository root.

```sh
.venv/bin/python -m abi_aki.training.subgroup_analysis --run-id run_001 --reuse
```

An existing ID with `--reuse` rechecks the Step 03 manifest and Step 05 aggregates without loading patient records. An unused ID reruns the subgroup summaries and bootstrap. The [source configuration](../configs/training/subgroup_analysis.json) pins the Step 03 manifest and `updated_v1/cohort.csv`. The [evaluation configuration](../configs/training/final_evaluation.json) supplies the groups and bootstrap settings. The runner verifies saved probabilities, labels and flags against the original checksums and cutoff. It links patient IDs to age, recorded sex, CKD history and the four ABI flags in memory. It never opens the fitted model or raw test split.

Each run under `experiments/05_subgroup_analysis/` contains `subgroups.csv`, `intervals.csv` with valid draw counts, `membership.json` for missing values and overlap, and `manifest.json` for provenance. Only aggregate results are written.

## Interpretation

[Notebook 06](../notebooks/06_interpretation.ipynb) displays [the aggregate results](../reports/INTERPRETATION_20261214.md). Admission weight led mean absolute SHAP (0.2410), followed by urine monitoring coverage (0.2154) and completed fluid volume (0.1740). Coverage ranked 1st–3rd in the five validation folds, compared with 19th–34th for recorded urine volume.

**14 December 2026.** The pre-test plan specified global SHAP for the frozen fit. We chose the development population, grouping, plots and supporting analyses after Step 05. The final ranking describes the Step 03 model on the 2,201 patients used to fit it. For the stability check, each saved Step 02 trial 35 pipeline explained its own validation patients. The five saved trial 4 logistic models remain development comparators.

Run the notebook with the project kernel or verify the existing aggregates and source manifests from the repository root.

```sh
.venv/bin/python -m abi_aki.training.interpretation --run-id run_001 --reuse
```

An unused ID starts a new development-only interpretation run. The [settings](../configs/training/interpretation.json) pin the Step 03 and Step 04 manifests. The [runner](../abi_aki/training/interpretation.py) checks the selection, preprocessing metadata, saved model hashes, development splits and original fold assignments. It verifies that the raw margin equals bias plus signed contributions within tolerance and that the resulting probabilities agree with the original pipeline. It checks fold models against the saved development predictions. No training, tuning, cutoff changes or test access occurs.

The run stores `importance.csv`, `encoded.csv`, `groups.csv`, `dependence.csv`, `fold_ranks.csv`, `lr_folds.csv`, `lr_summary.csv` and a checksummed manifest. Only aggregates leave memory. The [report module](../abi_aki/training/interpretation_report.py) checks the tables and draws seven figures. The additional coefficient chart compares the ten largest absolute median continuous coefficients with the frozen model’s SHAP ranks using saved tables only. Keep the urine timing limitation in any interpretation.

## Implementation notes

- In 01 and 02, use the fold-specific `split+transformed/` tables for LR, RF and XGBoost. For CatBoost, apply the same training-only rules to `split/` while preserving gender and race as categories. Exclude IDs and the target. Document the [urine timing limitation](EXPORT_PREPROCESSING.md#decisions-and-differences-to-review).
- Keep functions in `abi_aki/training/` and settings in `configs/training/`. Each notebook reads saved inputs by run ID. Record source runs, release, folds, seeds and code revision. Save fold scores, OOF predictions and models by algorithm for fixed configurations and best trials.
- Keep `/experiments/` Git-ignored. Clear sensitive notebook outputs before committing. Put reviewed aggregates in `reports/`. Defer statistical significance tests, transformation experiments, mortality and survival analyses.
