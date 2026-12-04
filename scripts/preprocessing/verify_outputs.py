"""Read back both variants and check all deliverables without exposing patient rows."""

import argparse
import json
from pathlib import Path
import re
import sys

import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from abi_aki.data_audit import write_json
from abi_aki.export_reports import load, read
from abi_aki.exports import check, digest


def verify(root, *, allow_source_changes=False):
    result = {}
    for variant in ["original", "updated_v1"]:
        out = root / variant
        meta = out / "metadata"
        execution = read(meta / "execution.json")
        changed_sources = [
            path for path, expected in execution["sources"].items()
            if not Path(path).is_file() or digest(Path(path)) != expected
        ]
        if changed_sources and not allow_source_changes:
            raise ValueError(
                f"{variant} sources differ from the execution record: {', '.join(changed_sources)}. "
                "Use --allow-source-changes to verify saved artifacts while reporting those differences."
            )
        x = load(out)
        check(len(x) == 9983 and x.subject_id.is_unique, "Candidate count or identity")
        status = read(meta / "status.json")
        check(status["final_sha256"] == digest(out / "preprocessed_data.csv"), "Final checksum")
        check(status["status"] == "prepared_with_timing_caveat", "Incomplete run")
        for key in "config feature_groups item_mapping export_manifest cohort_flow training_readiness flowchart data_status execution weight_audit".split():
            read(meta / (key + ".json"))
        check(len(read(meta / "ventilation_categories.json")) > 0, "Missing ventilation category audit")
        for name in ["cohort", "features", "labels", "eligibility"]:
            p = out / "intermediate" / (name + ".csv")
            check(digest(p) == digest(out / p.name), "Legacy copy differs")
            t = pd.read_csv(p, usecols=["stay_id", "subject_id", "hadm_id"]).set_index("stay_id").sort_index()
            pd.testing.assert_frame_equal(t, x[["subject_id", "hadm_id"]])
        e = pd.read_csv(out / "intermediate/eligibility.csv").set_index("stay_id").sort_index()
        pd.testing.assert_frame_equal(e, x[e.columns])
        a = pd.read_csv(out / "reports/feature_availability.csv")
        cols = read(meta / "feature_groups.json")["advanced"]
        check(len(a) == 2 * len(cols) and set(a.feature) == set(cols), "Feature inventory")
        for scope, z in [("candidates", x), ("retained", x[x.retained])]:
            check(
                a[a.scope == scope].set_index("feature").missing.reindex(cols).eq(z[cols].isna().sum()).all(),
                "Missing counts",
            )
        result[variant] = dict(
            candidates=len(x),
            retained=int(x.retained.sum()),
            predictors=len(cols),
            positive=int(x.loc[x.retained, "aki_label"].sum()),
            sha256=status["final_sha256"],
            source_changes_since_execution=changed_sources,
        )
    comp = root / "comparison"
    for name in [
        "cohort_comparison",
        "label_transitions",
        "feature_missingness",
        "effects",
        "ventilation_evidence",
    ]:
        check(len(pd.read_csv(comp / (name + ".csv"))) > 0, "Missing comparison")
    transitions = pd.read_csv(comp / "label_transitions.csv")
    check(transitions.groupby(["contrast", "field"]).patients.sum().eq(len(x)).all(), "Transitions")
    for md in [
        comp / "summary.md",
        *[root / v / "reports" / "summary.md" for v in result],
    ]:
        for link in re.findall(r"\]\(([^)]+)\)", md.read_text()):
            p = md.parent / link
            if p.resolve() == (comp / "verification.json").resolve():
                continue  # This check writes that file only after all checks pass.
            check(p.exists(), "Missing report target " + str(p))
            if p.suffix == ".png":
                with Image.open(p) as image:
                    image.verify()
    parity = read(root / "original/metadata/reference_parity.json")
    check(all(not parity[k]["differences"] for k in ["features", "labels"]), "Reference differences")
    result["reference"] = parity
    result["strict_availability_verified"] = False
    write_json(comp / "verification.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--allow-source-changes", action="store_true",
        help="Check saved artifacts and report source changes since preprocessing",
    )
    args = parser.parse_args()
    verify(args.root, allow_source_changes=args.allow_source_changes)
