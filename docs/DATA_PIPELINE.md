# ABI–AKI data pipeline

[English and Traditional Chinese overview · 資料流程總覽](DATA_PIPELINE_OVERVIEW.md)

The pipeline uses MIMIC-IV v3.1 data available at ICU hour 24 to predict new acute kidney injury (AKI) in patients with acute brain injury (ABI). The 70/15/15 modeling dataset release is available locally. [Release v1](../data/mimiciv_3_1/releases/v1/README.md)

<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 182" width="100%" role="img" aria-labelledby="pipeline-title">
  <title id="pipeline-title">From frozen raw records through clinical preprocessing to the first modeling dataset release</title>
  <rect width="960" height="182" rx="20" fill="#eff3f9"/>
  <g font-family="system-ui, sans-serif">
    <rect x="16" y="16" width="278" height="150" rx="16" fill="#144e72"/>
    <text x="36" y="56" fill="#fff" font-size="24" font-weight="700">raw/</text>
    <text x="36" y="90" fill="#fff" font-size="17" font-weight="650">9,983 candidate ICU stays</text>
    <text x="36" y="120" fill="#d8edff" font-size="15">Cohort + source events</text>
    <text x="36" y="144" fill="#d8edff" font-size="15">Queries 01–07</text>
    <path d="M304 91h17m-6-6 6 6-6 6" fill="none" stroke="#49627c" stroke-width="2.5" stroke-linecap="round"/>
    <rect x="330" y="16" width="300" height="150" rx="16" fill="#126458"/>
    <text x="350" y="56" fill="#fff" font-size="24" font-weight="700">preprocessed/</text>
    <text x="350" y="90" fill="#fff" font-size="17" font-weight="650">178 predictors + AKI label</text>
    <text x="350" y="120" fill="#d8f5eb" font-size="15">original · 2,587 patients</text>
    <text x="350" y="144" fill="#d8f5eb" font-size="15">updated_v1 · 2,591 patients</text>
    <path d="M640 91h17m-6-6 6 6-6 6" fill="none" stroke="#49627c" stroke-width="2.5" stroke-linecap="round"/>
    <rect x="666" y="16" width="278" height="150" rx="16" fill="#6c3b69"/>
    <text x="686" y="56" fill="#fff" font-size="24" font-weight="700">releases/</text>
    <text x="686" y="90" fill="#fff" font-size="17" font-weight="650">v1 · 70/15/15</text>
    <text x="686" y="120" fill="#f7deef" font-size="15">split/ · before transformations</text>
    <text x="686" y="144" fill="#f7deef" font-size="15">transformed/ · model inputs</text>
  </g>
</svg>

## Raw extraction

**Query 01 selects the cohort.** It picks the index ICU stay for each qualifying adult with ABI and applies the prespecified ESRD and prior dialysis-dependence exclusions. The result is 9,983 candidate stays.

**Queries 02–07 select source records.** Q02 extracts charted vitals and assessments, Q03 labs, Q04 urine and irrigation records, Q05 fluids and medications, Q06 procedures, and Q07 historical weights. The dictionaries identify what each chart and lab code measures. These queries select inputs for feature engineering. Statistical feature selection comes later.

**Link records to the index stay.** ICU events join by `stay_id`. Labs and historical weights link by subject and time window. The raw tables retain their event-level rows. In Python, events are grouped by stay, then the completed features and outcome labels are joined one-to-one. [Extraction and implementation details](EXPORT_PREPROCESSING.md)

## Clinical preprocessing

| Step | What happens |
| --- | --- |
| Engineer predictors | Clean values and units, then summarize first-day numeric measurements into mean, min, max, last, standard deviation, and slope. Add baseline history, admission weight, urine coverage, and treatment indicators. |
| Generate the AKI label | Assess creatinine, urine output, and renal replacement therapy retrospectively. Label incident AKI after hour 24 through day 7, with earlier discharge or death ending follow-up. A negative requires adequate observation. |
| Filter rows | Keep stays that pass the hour-24 eligibility check and have a valid binary outcome label. Candidate-level features, labels, and exclusion reasons remain in `intermediate/`. |

Both variants produce 178 predictors per retained stay. `updated_v1` adds timely ventilation chart evidence, a fallback admission weight in pounds, and longer creatinine history for early AKI ascertainment. The comparison report also documents the inherited urine timing issue. [Compare the two variants](../data/mimiciv_3_1/preprocessed/comparison/summary.md)

## Split and transformations

**Split by patient.** Release v1 uses a single 70/15/15 assignment across both variants, stratified by AKI label with seed 42. All 2,582 shared patients keep the same partition. The release report gives the realized counts and class balance.

<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 197" width="100%" role="img" aria-labelledby="split-title">
  <title id="split-title">Fit one transformer on the 70 percent training split, then apply the same transformer to all three splits</title>
  <rect width="960" height="197" rx="20" fill="#eff3f9"/>
  <g font-family="system-ui, sans-serif">
    <rect x="18" y="18" width="640" height="49" rx="10" fill="#126458"/>
    <rect x="663" y="18" width="137" height="49" rx="10" fill="#144e72"/>
    <rect x="805" y="18" width="137" height="49" rx="10" fill="#6c3b69"/>
    <text x="338" y="49" fill="#fff" text-anchor="middle" font-size="17" font-weight="700">Train · 70%</text>
    <text x="731.5" y="49" fill="#fff" text-anchor="middle" font-size="16" font-weight="700">Validation · 15%</text>
    <text x="873.5" y="49" fill="#fff" text-anchor="middle" font-size="16" font-weight="700">Test · 15%</text>
    <path d="M338 73v13m-5-5 5 5 5-5" fill="none" stroke="#126458" stroke-width="2.5" stroke-linecap="round"/>
    <rect x="18" y="92" width="640" height="43" rx="10" fill="#d8ece6"/>
    <text x="338" y="119" fill="#104f45" text-anchor="middle" font-size="17" font-weight="700">Fit on training rows only</text>
    <path d="M338 139v13m-5-5 5 5 5-5" fill="none" stroke="#49627c" stroke-width="2.5" stroke-linecap="round"/>
    <rect x="18" y="157" width="924" height="28" rx="8" fill="#293c59"/>
    <text x="480" y="177" fill="#fff" text-anchor="middle" font-size="15" font-weight="650">Apply those same fitted rules to train, validation, and test</text>
  </g>
</svg>

Keep the untransformed partitions under `split/`. The fitted transformer produces the corresponding files under `transformed/` using these rules:

1. Filter predictors using training missingness. The existing threshold removes features above 20% missingness.
2. Clip numeric extremes using percentiles learned from training rows.
3. Fill missing numeric values with training medians. Keep the existing missingness indicators.
4. Standardize numeric predictors with training means and scales.
5. One-hot encode categorical variables with categories learned from training rows.
6. Treat PCA as a future experiment. Fit it only on the applicable training rows if added.

During cross-validation, fit those rules again inside each fold using that fold’s training rows. An untouched copy of validation or test data helps with reproducibility. Leakage prevention comes from keeping their rows out of every fitting step.

### What the release manifest contains

`manifest.json` is the release’s machine-readable record. It identifies the source variant and checksums, split fractions and random seed, counts for each partition, and the files containing the assignments and the fitted transformer. The datasets and transformer live alongside it. This lets a teammate identify exactly which release was used for a model.

### Reproduce and verify the release

From the repository root, build into a new release ID and verify any saved release using the project environment.

```sh
.venv/bin/python -m abi_aki.release build --study data/mimiciv_3_1 --release-id v1
.venv/bin/python -m abi_aki.release verify data/mimiciv_3_1/releases/v1
```

### Five-fold model selection

See the [fixed-settings notebook](../notebooks/01_fixed_settings.ipynb) and [tuning and selection notebook](../notebooks/02_tuning_and_selection.ipynb) for five-fold results. Both use the same development patients and fold assignments. The [model training plan](MODEL_TRAINING_PLAN.md) describes run instructions, experiment outputs and the single held-out evaluation and prespecified secondary analyses.

Use the [saved folds for updated_v1](../data/mimiciv_3_1/releases/cv/v1/updated_v1/README.md). The [fold builder](../abi_aki/cv_folds.py) combines the untouched training and validation partitions into 2,201 development patients. It stratifies by AKI with seed 42. Each patient appears in validation once. The 390 test patients stay separate.

1. Train and validate within the same fold using its `split+transformed/` files. Remove `aki_label` from model inputs. The legacy training entry point still creates its own split.
2. Repeat across five folds and aggregate validation scores. Each fold learns its own preprocessing, so the encoded columns can differ. Use `split/` if fitting additional preprocessing.
3. In 02, compare fixed and tuned configurations by mean fold AP. Record the post-hoc choice of XGBoost after reviewing development metrics and freeze its original-probability cutoff.
4. In [03](../notebooks/03_final_evaluation.ipynb), refit preprocessing and XGBoost on all 2,201 development patients. Score the 390 held-out patients once. Assess calibration on the original probabilities. Keep the model, cutoff and private predictions frozen.
5. [Notebook 04](../notebooks/04_feature_ablation.ipynb) uses the saved development assignments directly. Each ablation removes raw predictors before fitting the fold-specific transformations, which also removes their missingness indicators. [Results and paired comparisons](../reports/FEATURE_ABLATION_20261213.md)
6. [Notebook 05](../notebooks/05_subgroup_analysis.ipynb) links the saved Step 03 predictions to subgroup membership in memory. It retains the original flags, reports overlapping ABI groups separately and saves [aggregate estimates and intervals](../reports/SUBGROUP_ANALYSIS_20261213.md). The model and test split stay closed.
7. [Notebook 06](../notebooks/06_interpretation.ipynb) summarizes the frozen Step 03 model's SHAP contributions on the 2,201 development patients. The runner applies the saved transformer to the original training and validation predictors. It checks rankings and logistic coefficients with the five saved Step 02 fold models. Neither test records nor test predictions are needed. [Aggregate results and limitations](../reports/INTERPRETATION_20261214.md)

To generate the folds from the repository root, run the command below. If the destination already exists, pass `--output` with a new directory. Use `--variant original` for a separate run on the reference cohort.

```sh
.venv/bin/python -m abi_aki.cv_folds
```

The local v1 directories were renamed to `split+transformed/` after export. The original release manifest and verifier still expect `transformed/` and the original file inventory. The fold builder checks the source splits and patient assignments against their recorded hashes independently.

### Release audit

The [EDA notebook](../data/mimiciv_3_1/releases/v1/updated_v1/eda.ipynb) contains the plots and tables for `updated_v1`. Open it to review split label balance, missingness filtering, percentile clipping, and median imputation. Rerunning the cells requires the local release and a Python notebook kernel with pandas, NumPy, and Matplotlib.
