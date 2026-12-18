"""Run all four classifiers with fixed settings. From the repository root use

    python -m abi_aki.training.fixed_settings --run-id run_001
"""

import argparse
import platform
import re
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from ..data_audit import write_json
from ..exports import check, digest
from ..release import file_checksums, read_json
from .cross_validation import run_cv
from .data_loader import load_development
from .evaluation import decision_curve, pooled_diagnostics, summarize
from .models import NAMES
from .visualization import save_curves

CONFIG = "configs/training/fixed_settings.json"
STAGE = "01_fixed_settings"


def source_record():
    package = Path(__file__).resolve().parents[1]
    sources = [*sorted((package / "training").glob("*.py")),
               *(package / f"{mod}.py" for mod in
                 ("analysis", "cv_folds", "features", "modeling", "preprocessing", "release"))]
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=package,
                                           stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    return {"git_head": revision,
            "source_sha256": {p.relative_to(package.parent).as_posix(): digest(p) for p in sources}}


def run_fixed_settings(root, run_id, *, reuse=False):
    """Build in a temporary folder so a failed fit cannot masquerade as a completed run."""
    root = Path(root)
    check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run_id), "Invalid run ID")
    config = read_json(root / CONFIG)
    check(set(config["models"]) == set(NAMES), "The fixed-settings comparison requires all four algorithms")
    dev = load_development(root / "data/mimiciv_3_1/releases", config)
    out = root / "experiments" / STAGE / run_id
    if out.exists():
        if not reuse:
            raise FileExistsError("Choose a new run ID to avoid overwriting a saved run")
        manifest = read_json(out / "manifest.json")
        check(manifest["config"] == config and manifest["data"] == dev.provenance,
              "Run inputs changed. Choose a new run ID.")
        actual = file_checksums(out)
        check(all(actual.get(k) == v for k, v in manifest["file_checksums"].items()),
              "Saved file missing or checksum changed")
        print(f"Loaded verified {run_id} from disk. No models were refitted.")
        return out

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".fixed-settings-") as tmp:
        work = Path(tmp)
        scores, oof = run_cv(dev, config, work)
        summary = summarize(scores)
        diagnostics = pooled_diagnostics(oof, NAMES)
        dca = decision_curve(oof, NAMES)
        scores.to_csv(work / "fold_metrics.csv", index=False)
        summary.to_csv(work / "summary_metrics.csv")
        diagnostics.to_csv(work / "oof_diagnostics.csv")
        dca.to_csv(work / "decision_curve.csv", index=False)
        save_curves(oof, dca, work / "figures")
        packages = ("numpy", "scipy", "pandas", "scikit-learn", "joblib", "matplotlib",
                    "xgboost", "catboost")
        write_json(work / "manifest.json", {
            "stage": STAGE, "run_id": run_id, "config": config, "data": dev.provenance,
            "created_utc": datetime.now(timezone.utc).isoformat(), **source_record(),
            "python": platform.python_version(), "packages": {p: version(p) for p in packages},
            "selection_metric": "mean fold average precision", "fits": len(scores),
            "oof_rows_per_model": len(oof), "thresholds": "descriptive pooled OOF Youden J only",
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
    out = run_fixed_settings(Path.cwd(), args.run_id)
    print((out / "summary_metrics.csv").read_text())


if __name__ == "__main__":
    main()
