# Clinical preprocessing for the MIMIC-IV 3.1 exports

For a visual overview of the three data stages, see the [data pipeline guide](DATA_PIPELINE.md).

Start with the local [comparison](../data/mimiciv_3_1/preprocessed/comparison/summary.md), then inspect the [reference](../data/mimiciv_3_1/preprocessed/original/reports/summary.md) and [updated](../data/mimiciv_3_1/preprocessed/updated_v1/reports/summary.md) reports. These links resolve on the machine holding the ignored outputs.

## Reproduce from the repository root

Use Python 3.12.16 and uv. The preprocessing lock pins the installed environment separately from the older full modeling requirements. The original installation used the following commands.

```sh
UV_CACHE_DIR=/private/tmp/abi-uv uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -c requirements-validated.txt numpy pandas scipy scikit-learn joblib matplotlib pytest
UV_CACHE_DIR=/private/tmp/abi-uv uv pip freeze > requirements-preprocessing.lock
```

For a new environment use the existing lock instead of regenerating it.

```sh
uv venv --python 3.12.16 .venv
uv pip install --python .venv/bin/python -r requirements-preprocessing.lock
mkdir -p data/mimiciv_3_1/preprocessed
MPLCONFIGDIR="$PWD/data/mimiciv_3_1/preprocessed/.mpl" .venv/bin/python -m pytest -q tests/test_exports.py tests/test_protocol.py tests/test_readiness.py -k 'not patient_disjoint and not preprocess_does_not_learn and not three_hidden and not inference_missing' > data/mimiciv_3_1/preprocessed/tests.txt
.venv/bin/python preprocess.py --config configs/original.json --output-dir data/mimiciv_3_1/preprocessed/original
.venv/bin/python preprocess.py --config configs/updated_v1.json --output-dir data/mimiciv_3_1/preprocessed/updated_v1
.venv/bin/python scripts/preprocessing/check_reference.py data/mimiciv_3_1/preprocessed/original
.venv/bin/python -m abi_aki.export_reports data/mimiciv_3_1/preprocessed
```

Use empty variant directories. For another run, choose a fresh ignored parent and pass it to the report command. Keep the working directory at the repository root. The report command rechecks membership, rebuilds both individual reports and compares the variants. The optional reference check reads three Python modules from the pinned trusted Git revision into a temporary package and runs them against the older exports. It writes only aggregate differences. No BigQuery access is needed.

Each variant has one human-readable report, `reports/summary.md`, with cohort flow, feature engineering, feature availability and the urine timing audit. `reports/feature_availability.csv` holds the requested per-feature aggregate inventory. The ventilation category counts are in `metadata/ventilation_categories.json`.

The local run uses the real OneDrive project directory, including its ordinary sync behavior. Git ignores the environment, raw inputs and output tree. Git ignore rules do not control OneDrive access. Keep sharing restricted. Do not publish patient tables, logs or manifests containing local paths.

## Implementation and input contract

- The default full-release entry point remains available. The two export configs select a separate integrity gate in `abi_aki/exports.py`. It validates the seven frozen tables, both versioned dictionaries and the three older exports under `data/mimiciv_3_1/raw`. Standalone validation is available with `.venv/bin/python -m abi_aki.exports data/mimiciv_3_1/raw data/mimiciv_3_1/preprocessed/manifest.json`.
- Q01 is the supplied candidate population. The local files cannot independently reconstruct diagnoses, prior admissions or the upstream first-stay search. Q06 links by unique stay only. Q03 retains its source admission separately during normalization, including missing and prior admissions. The raw export remains the event-level provenance record.
- Q02, Q03 and Q07 master and validation SQL now describe the expanded exports. The original masks remove five chart items, require all labs at or after ICU minus seven days, and keep only Weight (Lbs) without seq_num. Sorted row fingerprints check values and multiplicities independently of row order. SHA-256 freezes each file. SQL was checked against local data only. No query was submitted. Historical Q02 comments describe the smaller export.
- The adapter in `clinical_export.py` feeds chunks to the same release cleaning, numeric deduplication, medication mapping, urine processing and RRT logic. Literal oxygen device “None” is retained. The shared feature and label code handles both variants. Worker batches are computational only and retain every stay's entire timeline.
- The final CSV has three linkage identifiers, the ordered advanced whitelist and a binary outcome. The baseline list is a subset. Missing values remain. Candidate-level records, diagnostics and reasons live under intermediate. The four top-level CSV copies are kept for existing readers. Treat them as read-only. Run metadata lives under `metadata/`. Readers look there first and fall back to the flat JSON layout of older runs. Full-release event inspection and sensitivity scripts requiring normalized event archives cannot consume this export layout.
- Class-count readiness only evaluates the reference minimum. The status file flags the separate availability concern below. No later statistical step is part of these commands.

## Decisions and differences to review

The [extraction record](https://app.notion.com/p/429b25bc15cd8006926dc3a98ba853f3), [original protocol](https://app.notion.com/p/42bb25bc15cd80be9816f369c3f20cd9) and [custom protocol](https://app.notion.com/p/42bb25bc15cd80e5b8fac1c0f1323628) guide the implementation. The handoff supersedes provisional approval language. The [later transformations](https://app.notion.com/p/42bb25bc15cd81c2b7b5e65b5c70b0e7) remain deferred.

1. **Outcome versus eligibility.** The older flowchart calls all retrospectively labeled patients included. The actual readiness function also requires eligible or unknown baseline at prediction. The exported flow includes this last exclusion explicitly. The labels module header still refers to schema 4 and simplifies discharge. The active config is schema 5 and discharge alone cannot establish a negative. A positive takes priority over a crossing urine window, death censoring and inadequate negative observation.
2. **Availability.** The reference function masks an entire urine timestamp when any component was unavailable. It keeps that timestamp as an interval boundary. A truly live feed may lack even that boundary. The replay physically removes unavailable components, measures changes and leaves both primary outputs untouched. Removing rows can bridge gaps or expose incomplete net output. A replacement rule needs separate approval. Same-day OMR uses the inherited midnight assumption. Neither issue is resolved by a passing class-count check.
3. **Ventilation.** Apply the page's explicit positive lists by item. A simultaneous explicit noninvasive mode, mask, nasal oxygen, other listed incompatible oxygen device, T-piece, trach mask or literal None vetoes a positive timestamp. A tracheostomy tube requires a qualifying mode and no conflict. Type is audit-only, including brand names. Other unlisted categories are insufficient alone. The exact lists are in code and observed categories are tabulated. A valid different time or strict procedure still counts. Retrospective duration uses the longest overlapping procedure.
4. **Weight.** The fallback is last in priority in each time window. Blank units were interpreted as pounds for this frozen export after inspecting the dictionary, distribution and nearest valid chart weight within 24 hours either side. That pairing window is diagnostic only. The open range is 20–350 kg. For new-source ties take latest available nonmissing storage time, then larger value. Original tie ordering is unchanged. Keep both the original OMR midnight convention and dynamic weight summaries. Exclude plain Weight from both.
5. **History.** The reference description of encounter-wide early AKI is limited by the ICU-relative seven-day lab floor. Custom extends only creatinine to seven days before the earliest ED, hospital or ICU time. Pre-encounter values are references only. Attribution evaluates weight before history and reuses unchanged results. Ventilation cannot alter labels. The optional single-change comparisons therefore require no duplicate training tables.
6. **Verification limits.** Dictionary version comes from the supplied exports. Upstream release hashes, live source availability and clinical validity were not independently established. Duplicate projected input and procedure rows were counted and retained under the original rules. No attempt was made to match the older release's cohort size.

## Why input order and timestamp precision matter

The older and expanded chart files contain the same original rows with different ordering. The reference sorts on chart and storage times without a separate tie breaker for the last value. Using expanded order changed five last-value columns. Both variants therefore read the verified older chart file for shared measurements and use the expanded chart file for additional evidence. This preserves the local reference order. The ordering of a full v2.2 release cannot be inferred from these exports.

A first comparison that passed raw BigQuery timestamp strings directly to the reference lost 452 fractional-second procedure storage times under pandas single-format inference. That changed 62 ventilation flags. The export reader and the independent check now parse mixed precision before applying the unchanged clinical functions. This preserves the recorded event time and the same hour-24 cutoff. The reference check compares numeric results to 1e-12 absolute and relative tolerance and matches missing values.

After report generation, run the following read-back verification.

```sh
.venv/bin/python scripts/preprocessing/verify_outputs.py data/mimiciv_3_1/preprocessed
```

For saved runs created before a code change, add `--allow-source-changes` to verify the artifacts and record changed source paths. The original execution hashes remain in each run's metadata.
