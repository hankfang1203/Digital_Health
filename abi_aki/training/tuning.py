"""Tune all four algorithms on the frozen development folds, without selecting a model."""

import argparse
import json
import platform
import re
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import optuna
import pandas as pd

from ..cv_folds import N_FOLDS
from ..data_audit import write_json
from ..exports import check, digest
from ..release import TARGET, file_checksums, read_json
from . import fixed_settings
from .cross_validation import fit_predict, run_cv
from .data_loader import load_development, native_inputs
from .evaluation import SCORES, fold_scores, summarize
from .models import NAMES, build_model

CONFIG = "configs/training/tuning.json"
STAGE = "02_tuning"


def prepare_folds(dev):
    """Verify each training-only transformation once for the entire search."""
    for number, parts, transformer, tables in dev.iter_folds():
        encoded = {s: t.drop(columns=TARGET).to_numpy() for s, t in tables.items()}
        _, native = native_inputs(parts, transformer, tables)
        yield (number, parts["train"][TARGET], parts["validation"][TARGET],
               transformer.categorical_, encoded, native)


def suggest(trial, space):
    params = {}
    for key, definition in space.items():
        if "choices" in definition:
            params[key] = trial.suggest_categorical(key, definition["choices"])
        else:
            options = definition.copy()
            method = {"int": trial.suggest_int, "float": trial.suggest_float}[options.pop("type")]
            params[key] = method(key, **options)
    return params


def best_trial(trials):
    """Apply the project tie-break at full precision, including ties in Optuna's objective."""
    return min(trials, key=lambda row: (-row["average_precision_mean"], row["brier_mean"],
                                        row["trial"]))


def search(name, folds, config, fixed):
    spec = config["models"][name]
    n = spec["trials"]
    seed = config["sampler_seed"]
    base = {**fixed["models"][name], **spec.get("fixed", {})}
    if name == "lr":
        grid = np.geomspace(*spec["C"], num=n).tolist()
        sampler = optuna.samplers.GridSampler({"C": grid}, seed=seed)
        space = {"C": {"choices": grid}}
    else:
        sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=config["startup_trials"])
        space = spec["space"]
    study = optuna.create_study(study_name=name, direction="maximize", sampler=sampler,
                                pruner=optuna.pruners.NopPruner())
    trials, scores = [], []

    def objective(trial):
        start = perf_counter()
        params = {**base, **suggest(trial, space)}
        rows = []
        for number, train_y, val_y, categories, encoded, native in folds:
            inputs = native if name == "catboost" else encoded
            model = build_model(name, params, fixed["seed"], fixed["threads"], categories)
            p = fit_predict(model, inputs, train_y, serial_forest=True)
            rows.append({"model": name, "trial": trial.number, "fold": number,
                         **fold_scores(val_y, p)})
        check(len(rows) == N_FOLDS, "Incomplete trial")
        metrics = summarize(pd.DataFrame(rows)).loc[name].to_dict()
        check(all(np.isfinite(v) for v in metrics.values()), "Nonfinite trial score")
        scores.extend(rows)
        trials.append({"model": name, "trial": trial.number, **metrics,
                       "seconds": perf_counter() - start, "params": json.dumps(params, sort_keys=True)})
        if len(trials) % 5 == 0 or len(trials) == n:
            print(f"{NAMES[name]} · {len(trials)}/{n} · best mean AP "
                  f"{best_trial(trials)['average_precision_mean']:.6f}", flush=True)
        return metrics["average_precision_mean"]

    study.optimize(objective, n_trials=n, n_jobs=1)
    check(len(trials) == n, f"Incomplete study for {name}")
    return trials, scores


def optimize(dev, config, fixed, work):
    folds = list(prepare_folds(dev))
    trials, scores, params, winners = [], [], {}, {}
    for name in NAMES:
        history, metrics = search(name, folds, config, fixed)
        best = best_trial(history)
        params[name] = json.loads(best["params"])
        winners[name] = best["trial"]
        trials.extend(history)
        scores.extend(metrics)
    pd.DataFrame(trials).to_csv(work / "trials.csv", index=False)
    all_scores = pd.DataFrame(scores)
    all_scores.to_csv(work / "trial_fold_metrics.csv", index=False)
    write_json(work / "best_params.json", params)

    # Only the four best configurations need model bundles. Independently refit and
    # replay them through the same pipeline and round-trip checks used in stage 01.
    refit = {**fixed, "models": params, "serial_forest_prediction": True}
    saved, oof = run_cv(dev, refit, work)
    expected = all_scores.loc[all_scores.trial.eq(all_scores.model.map(winners))]
    keys = ["model", "fold"]
    pd.testing.assert_frame_equal(saved.set_index(keys)[SCORES].sort_index(),
                                  expected.set_index(keys)[SCORES].sort_index(), check_exact=True)
    saved.to_csv(work / "fold_metrics.csv", index=False)
    summarize(saved).to_csv(work / "summary_metrics.csv")
    return {"best_trials": winners, "trials": len(trials), "search_fits": len(scores),
            "refit_fits": len(saved), "oof_rows_per_model": len(oof)}


def run_tuning(root, run_id, *, reuse=False):
    root = Path(root)
    check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run_id), "Invalid run ID")
    out = root / "experiments" / STAGE / run_id
    if out.exists() and not reuse:
        raise FileExistsError("Choose a new run ID to avoid overwriting a saved run")
    config = read_json(root / CONFIG)
    check(set(config["models"]) == set(NAMES), "All four studies are required")
    source_id = config["fixed_run"]
    check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", source_id), "Invalid fixed run ID")
    source = root / "experiments" / fixed_settings.STAGE / source_id / "manifest.json"
    if not source.is_file():
        raise FileNotFoundError(f"Missing fixed-settings manifest at {source}")
    # The source must already exist. Validate the saved inputs and checksums without training.
    fixed_settings.run_fixed_settings(root, source_id, reuse=True)
    manifest = read_json(source)
    check(manifest["run_id"] == source_id and manifest["stage"] == fixed_settings.STAGE,
          "Wrong fixed-settings source")
    fixed = manifest["config"]
    dev = load_development(root / "data/mimiciv_3_1/releases", fixed)
    check(manifest["data"] == dev.provenance, "Development folds differ from fixed run")
    inputs = {"stage": STAGE, "run_id": run_id, "config": config, "data": dev.provenance,
              "fixed_manifest_sha256": digest(source), "fixed_config": fixed}
    if out.exists():
        record = read_json(out / "manifest.json")
        check(all(record[k] == v for k, v in inputs.items()), "Tuning inputs changed. Choose a new run ID.")
        actual = file_checksums(out)
        check(all(actual.get(k) == v for k, v in record["file_checksums"].items()),
              "Saved tuning file missing or checksum changed")
        print(f"Loaded verified {STAGE}/{run_id}. No trials or refits were run.")
        return out

    packages = ("numpy", "scipy", "pandas", "scikit-learn", "joblib", "xgboost", "catboost", "optuna")
    provenance = fixed_settings.source_record()
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".tuning-") as tmp:
        work = Path(tmp)
        start = perf_counter()
        level = optuna.logging.get_verbosity()
        try:
            optuna.logging.set_verbosity(optuna.logging.WARNING)
            results = optimize(dev, config, fixed, work)
        finally:
            optuna.logging.set_verbosity(level)
        write_json(work / "manifest.json", {
            **inputs, **results, **provenance, "python": platform.python_version(),
            "packages": {p: version(p) for p in packages},
            "created_utc": datetime.now(timezone.utc).isoformat(), "seconds": perf_counter() - start,
            "selection_metric": "maximize mean fold AP, break exact ties by lower mean Brier",
            "samplers": {k: "GridSampler" if k == "lr" else "TPESampler" for k in NAMES},
            "parallel_trials": 1, "serial_forest_prediction": True, "pruning": False,
            "early_stopping": False, "thresholds": None,
            "scope": "development only, 24-hour urine timing caveat applies",
            "file_checksums": file_checksums(work),
        })
        out.mkdir()
        work.replace(out)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    out = run_tuning(Path.cwd(), args.run_id)
    print((out / "summary_metrics.csv").read_text())


if __name__ == "__main__":
    main()
