# Project standards

- Separate raw extraction, cohort selection, temporal labels/features, modeling and analysis.
- Never modify source MIMIC files or silently substitute synthetic/patient-subset data.
- Enforce patient-disjoint splitting and fit learned preprocessing inside training CV folds.
- Treat absent clinical observations as unknown. Distinguish excluded, censored and observed-negative labels.
- Use explicit time windows, units and feature allowlists. IDs, outcome metadata and post-cutoff values are not model inputs.
- Save complete preprocessing with model, feature schema, threshold and time-window metadata for inference.
- Write deterministic, meaningful tests for temporal boundaries, KDIGO logic, censoring, data integrity and split leakage.
- Keep synthetic reports visibly marked. Do not claim clinical validation without complete real-data execution.
- Avoid unnecessary abstractions; use descriptive module/function names and actionable errors.
