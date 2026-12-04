# ABI → AKI prediction research pipeline

For MIMIC-IV 3.1, see the [data pipeline guide](docs/DATA_PIPELINE.md) and the [preprocessing runbook](docs/EXPORT_PREPROCESSING.md). The publication workflow below uses the full 2.2 release.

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
- `tests/`: 66 tests using fabricated data, not actual MIMIC patient records.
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

Run from the repository root after cloning (`cd Digital_Health`).

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-validated.txt
.venv/bin/python -m pip install -e . --no-deps
```

## Get the MIMIC-IV 2.2 data (each team member, own credentials)

The data are **not** in this repository and must not be shared through it or
any other cloud folder. MIMIC-IV is credentialed-access data: every member
downloads it with their own PhysioNet account after signing the MIMIC-IV
Data Use Agreement at <https://physionet.org/content/mimiciv/2.2/>.

The pipeline reads only 12 tables (about 4.6 GB compressed) plus the release
checksum file, so the full release is not needed:

```sh
mkdir -p data/mimiciv/2.2 && cd data/mimiciv/2.2
cat > files.txt <<'LIST'
https://physionet.org/files/mimiciv/2.2/SHA256SUMS.txt
https://physionet.org/files/mimiciv/2.2/hosp/patients.csv.gz
https://physionet.org/files/mimiciv/2.2/hosp/admissions.csv.gz
https://physionet.org/files/mimiciv/2.2/hosp/diagnoses_icd.csv.gz
https://physionet.org/files/mimiciv/2.2/hosp/labevents.csv.gz
https://physionet.org/files/mimiciv/2.2/hosp/d_labitems.csv.gz
https://physionet.org/files/mimiciv/2.2/hosp/omr.csv.gz
https://physionet.org/files/mimiciv/2.2/icu/icustays.csv.gz
https://physionet.org/files/mimiciv/2.2/icu/chartevents.csv.gz
https://physionet.org/files/mimiciv/2.2/icu/d_items.csv.gz
https://physionet.org/files/mimiciv/2.2/icu/outputevents.csv.gz
https://physionet.org/files/mimiciv/2.2/icu/inputevents.csv.gz
https://physionet.org/files/mimiciv/2.2/icu/procedureevents.csv.gz
LIST
# -c resumes an interrupted download; the password is asked once
wget -c -x -nH --cut-dirs=3 --user YOUR_PHYSIONET_USERNAME --ask-password -i files.txt
cd -
```

Keep `SHA256SUMS.txt` next to `hosp/` and `icu/`: preprocessing refuses any
table whose checksum does not match (for example a half-finished download).
Check the download before the long preprocessing run:

```sh
.venv/bin/python -m abi_aki audit --data-root data/mimiciv/2.2 --output reports/data_status.json
# prints "ready" when all 12 tables are verified
```

### Telling the code where the data are

The MIMIC-IV directory (the one containing `hosp/`, `icu/` and `SHA256SUMS.txt`)
is chosen in this order:

1. `--data-root /path/to/mimiciv/2.2` on `preprocess.py` or `python -m abi_aki audit|prepare`;
2. the environment variable `ABI_AKI_DATA_ROOT=/path/to/mimiciv/2.2`;
3. `data_root` in the config, default `data/mimiciv/2.2` relative to this folder
   (git-ignored, so the download above or a symlink
   `ln -s /path/to/mimiciv/2.2 data/mimiciv/2.2` works without any flag).

A wrong path stops immediately with a message, before any output is written.
Only `preprocess.py` reads raw MIMIC; `train_inference.py` and the `scripts/`
read the prepared directory it produces.

## Reproduce in an authorized local environment

Use a fresh output directory for each new extraction or model run.
Full preprocessing (checksums + extraction) took about 30 minutes on our server.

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
