"""One explicit experiment definition, shared by extraction and inference."""

import json
import math
import os
from pathlib import Path


DEFAULT_CONFIG = Path(__file__).with_name("default_config.json")
PREPROCESS_KEYS = ["data_root", "dataset_version", "feature_schema_version", "observation_hours", "outcome_end_hours", "age_strictly_greater_than",
                   "icu_policy", "urine_max_gap_hours", "urine_first_record_policy", "baseline_urine_policy", "creatinine_reference_policy",
                   "negative_urine_policy", "urine_label_timing",
                   "creatinine_max_gap_hours", "creatinine_endpoint_freshness_hours",
                   "weight_lookback_days", "early_aki_scope", "outcome_followup", "uo_outcome_window", "training_baseline", "baseline_requirement",
                   "aki_criteria", "outcome_min_stage", "outcome_design"]


DATA_ROOT_ENV = "ABI_AKI_DATA_ROOT"


def resolve_data_root(config, data_root=None):
    """Pick the MIMIC-IV release directory: --data-root > $ABI_AKI_DATA_ROOT > config "data_root".

    The chosen path is stored as an absolute path, so a prepared directory records exactly which
    release it was built from.
    """
    chosen = data_root or os.environ.get(DATA_ROOT_ENV) or config["data_root"]
    config["data_root"] = str(Path(chosen).expanduser().resolve())
    return config


def require_data_root(root):
    """Fail early with a readable message instead of a 'skipped' status when the path is wrong."""
    root = Path(root)
    missing = [name for name in ["hosp", "icu"] if not (root / name).is_dir()]
    if missing:
        raise SystemExit(f"MIMIC-IV data root {root} has no {'/'.join(missing)}/ folder. "
                         f"Pass --data-root /path/to/mimiciv/2.2 or set {DATA_ROOT_ENV}.")


def load_config(path=None):
    config = json.loads(DEFAULT_CONFIG.read_text())
    if path:
        config.update(json.loads(Path(path).read_text()))
    return validate_config(config)


def validate_config(config):
    gap = config["urine_max_gap_hours"]
    if gap is not None and (isinstance(gap, bool) or not isinstance(gap, (int, float)) or not math.isfinite(gap) or gap <= 0):
        raise ValueError("urine_max_gap_hours must be null (no duration limit) or a positive finite legacy limit")
    if not 0 < config["observation_hours"] < config["outcome_end_hours"]:
        raise ValueError("Require 0 < observation_hours < outcome_end_hours")
    if config["icu_policy"] != "first_per_patient":
        raise ValueError("This study uses the first ICU stay per patient")
    if abs(sum(config[k] for k in ["train_fraction", "validation_fraction", "test_fraction"]) - 1) > 1e-9:
        raise ValueError("Split fractions must sum to one")
    if any(config[k] <= 0 for k in ["train_fraction", "validation_fraction", "test_fraction"]):
        raise ValueError("Split fractions must be positive")
    if not 0 <= config["missing_fraction_limit"] < 1:
        raise ValueError("missing_fraction_limit must be in [0,1)")
    if (config["observation_hours"], config["outcome_end_hours"]) != (24, 168):
        raise ValueError("This protocol is fixed at 0-24h -> (24h,168h]; regenerate legacy 6h data")
    if config["feature_schema_version"] != 5:
        raise ValueError("Use feature_schema_version=5 (2026-11-26: admission weight in Baseline; 2026-11-24 labelling protocol); "
                         "regenerate legacy prepared data in a new directory")
    if not set(config.get("exploratory_models", [])).issubset(config["models"]):
        raise ValueError("exploratory_models must be a subset of models")
    if not set(config["models"]) - set(config.get("exploratory_models", [])):
        raise ValueError("At least one non-exploratory model is required for model selection")
    for key in ["creatinine_max_gap_hours", "creatinine_endpoint_freshness_hours", "weight_lookback_days"]:
        if isinstance(config[key], bool) or not isinstance(config[key], (int, float)) or config[key] <= 0:
            raise ValueError(f"{key} must be a positive number")
    policies = {"urine_first_record_policy": {"anchor_only", "from_icu_admission"},
                "baseline_urine_policy": {"one_complete_6h_window", "full_observation"},
                "creatinine_reference_policy": {"pre_icu_or_first_observation", "pre_icu_required"},
                "negative_urine_policy": {"daily_complete_6h_window", "full_horizon"},
                "urine_label_timing": {"retrospective_uniform", "record_endpoint"},
                "early_aki_scope": {"current_encounter", "lookback"},
                "outcome_followup": {"icu_discharge", "full_horizon"},
                "uo_outcome_window": {"after_landmark", "any"},
                # all_in_icu: comparator designs that do not exclude early AKI (scores everyone in ICU at hour 24)
                "training_baseline": {"retrospective", "landmark", "all_in_icu"},
                "aki_criteria": {"creatinine_and_urine", "creatinine_only"},
                "outcome_min_stage": {1, 2, 3},
                "outcome_design": {"landmark", "icu_any_time"},
                # observed_aki_only: exclude only AKI actually observed by hour 24 (deployment population);
                # confirmed: additionally require creatinine + urine evidence that no AKI was present.
                "baseline_requirement": {"observed_aki_only", "confirmed"}}
    for key, allowed in policies.items():
        if config[key] not in allowed:
            raise ValueError(f"Unsupported {key}: {config[key]}")
    if not config["feature_sets"] or not set(config["feature_sets"]).issubset({"baseline", "advanced"}):
        raise ValueError("feature_sets must contain baseline and/or advanced")
    if config["selection_metric"] != "average_precision" or config["threshold_policy"] != "validation_youden":
        raise ValueError("Supported selection/threshold policies: average_precision / validation_youden")
    if config["cv_folds"] < 2 or config["bootstrap_iterations"] < 1:
        raise ValueError("Need at least two CV folds and one bootstrap iteration")
    return config
