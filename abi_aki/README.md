# ABI → AKI prediction research pipeline

Publication snapshot: 2026-11-26. MIMIC-IV **2.2**, feature schema **5**.

Use data available by ICU hour 24 to study new AKI in (24,168] hours,
following the index ICU stay. Compare Baseline and Advanced features with
LR, RF and XGBoost; an MLP is exploratory and excluded from primary model
selection. Baseline in schema v5 includes admission weight available by hour 24.
See [the protocol](docs/PROTOCOL.md) for outcome ascertainment, unknown/censored
states and the distinction between retrospective labels and available predictors.

## Included material

- `preprocess.py`: integrity checks, cohort, labels and reusable feature extraction.
- `train_inference.py`: patient-disjoint training, model storage and inference-only mode.
- `abi_aki/`: implementation shared by the entrypoints and CLI.
- `configs/`: portable defaults and a CPU-parallelism example.
- `tests/`: 64 existing tests using fabricated data, not actual MIMIC patient records.
- `scripts/`: sensitivity relabelling, aggregate Table 1 and feature documentation.
- `docs/`: research proposal, specification, protocol, literature review and handover.
- `outcome/*.md`: aggregate tables and feature definitions.
- `reports/RESULTS_20261125.md`: dated schema-v4 results; do not mix with schema-v5 results.

The repository includes no raw MIMIC tables, patient-level features/labels,
prediction rows, event caches, fitted models or individual SHAP examples.
Names such as `subject_id`, `hadm_id`, `stay_id`, and MIMIC item/ICD codes in
source code describe the schema and definitions; they are not patient records.
Real-data reproduction requires separately authorized MIMIC-IV files.

## Install

Run from this directory, normally `Digital_Health/abi_aki` after cloning.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-validated.txt
.venv/bin/python -m pip install -e . --no-deps
```

## Reproduce in an authorized local environment

Replace `/path/to/mimiciv/2.2` with the release directory containing `hosp/`,
`icu/`, and `SHA256SUMS.txt`. The default `data/mimiciv/2.2` is only a placeholder.
Use a fresh output directory for each new extraction or model run.

```sh
.venv/bin/python preprocess.py \
  --data-root /path/to/mimiciv/2.2 --output-dir artifacts/prepared_v5

.venv/bin/python train_inference.py \
  --data-dir artifacts/prepared_v5 --check-data

.venv/bin/python train_inference.py \
  --data-dir artifacts/prepared_v5 --output-dir artifacts/run_v5 \
  --feature-set both --config configs/train_example.json --analyze

.venv/bin/python train_inference.py \
  --data-dir artifacts/prepared_v5 --output-dir artifacts/inference_v5 \
  --trained-model artifacts/run_v5/selected_model.joblib
```

The inference-only command never fits a model. Missing/incomplete source data
are reported rather than replaced with fabricated real-data results. The
`prepared` status alone does not guarantee a trainable supervised cohort.
Validation AP selects the primary model and validation Youden J selects its
threshold before test evaluation. Preprocessing is fitted inside training folds.

## Tests and auxiliary outputs

```sh
.venv/bin/python -m unittest discover -s tests -v
PYTHONPATH=. .venv/bin/python scripts/make_table1.py \
  --prepared artifacts/prepared_v5 --output outcome
PYTHONPATH=. .venv/bin/python scripts/make_feature_list.py \
  --prepared artifacts/prepared_v5 --run artifacts/run_v5 --output outcome/FEATURES.md
PYTHONPATH=. .venv/bin/python scripts/relabel.py \
  --prepared artifacts/prepared_v5 --output artifacts/creatinine_only \
  --set aki_criteria=creatinine_only
```

Tests verify software behavior; they are not clinical or external validation.
The [handover](docs/HANDOVER.md) contains dated schema-v5 aggregate results and
limitations. Its historical schema-v4 sensitivity results are explicitly labelled.
Private run directories cited as numerical provenance are intentionally absent.
The Markdown documents are the maintained public versions; Word copies and
internal slide-production briefs are omitted.

This is a research implementation, not a prospectively validated clinical tool.
