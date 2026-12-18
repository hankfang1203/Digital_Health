"""Compare verified development predictions and freeze one primary model in stage 02."""

import argparse
import re
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from ..data_audit import write_json
from ..exports import check, digest
from ..release import TARGET, file_checksums, read_csv, read_json
from . import fixed_settings, tuning
from .data_loader import load_development
from .evaluation import SCORES, decision_curve, fold_scores, pooled_diagnostics, summarize, validate_oof
from .models import NAMES
from .tuning_report import audit_trials
from .visualization import save_curves

STAGE = "02_tuning_and_selection"
RANKING_RULE = "highest mean fold AP, lower mean Brier only for an exact AP tie"


def verified_scores(run, expected):
    """Validate every OOF row and reproduce all fold metrics before ranking."""
    oof = expected.copy()
    rows = []
    for name in NAMES:
        saved = read_csv(run / name / "oof_predictions.csv")
        validate_oof(saved, expected, ["probability"])
        oof[name] = saved.probability
        for fold, part in saved.groupby("fold"):
            rows.append({"model": name, "fold": fold, **fold_scores(part[TARGET], part.probability)})
    folds = pd.DataFrame(rows)
    keys = ["model", "fold"]
    recorded = read_csv(run / "fold_metrics.csv").set_index(keys)
    pd.testing.assert_frame_equal(folds.set_index(keys)[SCORES].sort_index(),
                                  recorded[SCORES].sort_index(), check_exact=True)
    summary = summarize(folds)
    pd.testing.assert_frame_equal(summary.sort_index(),
                                  read_csv(run / "summary_metrics.csv").set_index("model").sort_index(),
                                  check_exact=True)
    return folds, summary, oof


def rank_candidates(comparison):
    """First resolve fixed vs tuned within an algorithm, then compare algorithms."""
    ranked = comparison.sort_values(["average_precision_mean", "brier_mean"], ascending=[False, True])
    return ranked.drop_duplicates("model").set_index("model")


def compare(fixed, tuned, dev, record, work, decision=None):
    expected = dev.rows[["subject_id", TARGET]].assign(fold=dev.folds)
    _, _, params = audit_trials(tuned)
    runs = {"fixed": fixed, "tuned": tuned}
    predictions, summaries, fold_tables = {}, [], []
    for setting, run in runs.items():
        folds, summary, predictions[setting] = verified_scores(run, expected)
        summaries.append(summary.reset_index().assign(setting=setting))
        fold_tables.append(folds.assign(setting=setting))
    comparison = pd.concat(summaries, ignore_index=True)
    board = rank_candidates(comparison)
    primary = board.index[0] if decision is None else decision["primary_model"]
    choice = board.at[primary, "setting"]
    trial = record["best_trials"][primary] if choice == "tuned" else None
    if decision is not None:
        check((choice, trial) == (decision["setting"], decision["trial"]),
              "Reviewed setting or trial differs from the saved candidate")
    source = runs[choice]
    comparison.to_csv(work / "comparison.csv", index=False)
    board.to_csv(work / "leaderboard.csv")
    pd.concat(fold_tables, ignore_index=True).to_csv(work / "fold_metrics.csv", index=False)

    # Compute operating points only after ranking. Only the primary cutoff is frozen.
    oof = expected.copy()
    for name, setting in board.setting.items():
        oof[name] = predictions[setting][name]
    diagnostics = pooled_diagnostics(oof, board.index).rename(columns={"exploratory_threshold": "threshold"})
    diagnostics["youden_j"] = diagnostics.sensitivity + diagnostics.specificity - 1
    diagnostics["frozen"] = diagnostics.index == primary
    diagnostics.to_csv(work / "oof_diagnostics.csv")
    dca = decision_curve(oof, NAMES)
    dca.to_csv(work / "decision_curve.csv", index=False)
    save_curves(oof, dca, work / "figures")

    fixed_config = record["fixed_config"]
    oof_file = source / primary / "oof_predictions.csv"
    write_json(work / "selection.json", {
        "primary_model": primary, "setting": choice, "feature_set": "advanced",
        "source_run": f"{source.parent.name}/{source.name}",
        "trial": trial, "ap_leader": board.index[0], "ranking_rule": RANKING_RULE,
        "params": params[primary] if choice == "tuned" else fixed_config["models"][primary],
        "seed": fixed_config["seed"], "threads": fixed_config["threads"],
        "selection_rule": RANKING_RULE if decision is None else decision["reason"],
        "post_hoc_decision": decision,
        "mean_fold_ap": board.at[primary, "average_precision_mean"],
        "threshold": diagnostics.at[primary, "threshold"],
        "threshold_rule": "original probability >= pooled development OOF Youden J cutoff",
        "youden_j": diagnostics.at[primary, "youden_j"],
        "oof_path": (Path("experiments") / source.parent.name / source.name / primary / oof_file.name).as_posix(),
        "oof_sha256": digest(oof_file), "data": dev.provenance,
    })


def run_selection(root, run_id, *, tuning_id, reuse=False, decision=None):
    """Use an existing search only. Missing input must never start training."""
    root = Path(root)
    for key in (run_id, tuning_id):
        check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", key), "Invalid run ID")
    out = root / "experiments" / STAGE / run_id
    if out.exists() and not reuse:
        raise FileExistsError("Choose a new run ID to avoid overwriting a saved selection")
    tuned = root / "experiments" / tuning.STAGE / tuning_id
    if not (tuned / "manifest.json").is_file():
        raise FileNotFoundError(f"Missing tuning run at {tuned}")
    # Reuse validates both manifests, source checksums and saved assignments.
    tuning.run_tuning(root, tuning_id, reuse=True)
    record = read_json(tuned / "manifest.json")
    fixed_id = record["config"]["fixed_run"]
    fixed = root / "experiments" / fixed_settings.STAGE / fixed_id
    inputs = {"stage": STAGE, "run_id": run_id, "data": record["data"],
              "fixed_run": fixed_id, "tuning_run": tuning_id,
              "fixed_manifest_sha256": digest(fixed / "manifest.json"),
              "tuning_manifest_sha256": digest(tuned / "manifest.json")}
    if decision is not None:
        check(decision["primary_model"] in NAMES and decision["reason"].strip(),
              "A reviewed selection needs a known algorithm and rationale")
        check(decision["tuning_manifest_sha256"] == inputs["tuning_manifest_sha256"],
              "Reviewed selection belongs to another tuning run")
    inputs["post_hoc_decision"] = decision
    if out.exists():
        previous = read_json(out / "manifest.json")
        # Original AP-only runs predate the optional review record.
        check(all(previous.get(k) == v for k, v in inputs.items()), "Selection inputs changed")
        actual = file_checksums(out)
        check(all(actual.get(k) == v for k, v in previous["file_checksums"].items()),
              "Saved selection file missing or checksum changed")
        return out

    dev = load_development(root / "data/mimiciv_3_1/releases", record["fixed_config"])
    check(dev.provenance == record["data"] and dev.provenance["test_overlap"] == 0,
          "Development membership changed")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".selection-") as tmp:
        work = Path(tmp)
        compare(fixed, tuned, dev, record, work, decision)
        write_json(work / "manifest.json", {
            **inputs, **fixed_settings.source_record(), "created_utc": datetime.now(timezone.utc).isoformat(),
            "scope": "development only, single architecture retained, 24-hour urine timing caveat applies",
            "file_checksums": file_checksums(work),
        })
        out.mkdir()
        work.replace(out)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--tuning-id", required=True)
    parser.add_argument("--decision", type=Path, help="Optional documented post-hoc choice for this search")
    args = parser.parse_args()
    out = run_selection(Path.cwd(), args.run_id, tuning_id=args.tuning_id,
                        decision=read_json(args.decision) if args.decision else None)
    print((out / "leaderboard.csv").read_text())
    print((out / "selection.json").read_text())


if __name__ == "__main__":
    main()
