"""Read-only integrity checks; never consume an unfinished MIMIC download."""

import csv
import gzip
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


TABLES = {
    "hosp/patients.csv.gz": {"subject_id", "gender", "anchor_age", "anchor_year"},
    "hosp/admissions.csv.gz": {"subject_id", "hadm_id", "admittime", "dischtime", "race"},
    "hosp/diagnoses_icd.csv.gz": {"subject_id", "hadm_id", "icd_code", "icd_version"},
    "hosp/labevents.csv.gz": {"subject_id", "hadm_id", "itemid", "charttime", "storetime", "valuenum", "valueuom"},
    "hosp/d_labitems.csv.gz": {"itemid", "label", "fluid"},
    "hosp/omr.csv.gz": {"subject_id", "chartdate", "result_name", "result_value"},
    "icu/icustays.csv.gz": {"subject_id", "hadm_id", "stay_id", "intime", "outtime"},
    "icu/chartevents.csv.gz": {"subject_id", "hadm_id", "stay_id", "itemid", "charttime", "storetime", "value", "valuenum", "valueuom"},
    "icu/d_items.csv.gz": {"itemid", "label"},
    "icu/outputevents.csv.gz": {"subject_id", "hadm_id", "stay_id", "itemid", "charttime", "storetime", "value", "valueuom"},
    "icu/inputevents.csv.gz": {"subject_id", "hadm_id", "stay_id", "itemid", "starttime", "endtime", "storetime", "amount", "amountuom", "statusdescription"},
    "icu/procedureevents.csv.gz": {"subject_id", "hadm_id", "stay_id", "itemid", "starttime", "endtime", "storetime", "value"},
}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def _checksums(root):
    manifest = root / "SHA256SUMS.txt"
    result = {}
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            parts = line.split(maxsplit=1)
            if len(parts) == 2 and len(parts[0]) == 64:
                result[parts[1].lstrip("*").removeprefix("./")] = parts[0].lower()
    return result


def inspect_dataset(root, verify=True):
    """Verify each file independently, marking missing/partial files as unusable.

    SHA256SUMS must belong to the selected release. Without a release checksum a
    file stays unverified, even if its header is readable. Compare stat before
    and after reading so a concurrently changing download cannot pass.
    """
    root = Path(root).resolve()
    expected = _checksums(root)
    files = {}
    for relative, columns in TABLES.items():
        path = root / relative
        entry = {"status": "missing", "bytes": 0}
        files[relative] = entry
        if not path.is_file():
            continue
        before = path.stat()
        entry["bytes"] = before.st_size
        if before.st_size == 0:
            entry["status"] = "empty"
            continue
        try:
            if verify and relative in expected:
                digest = hashlib.sha256()
                with path.open("rb") as handle:
                    for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                        digest.update(block)
                if digest.hexdigest() != expected[relative]:
                    entry["status"] = "incomplete_or_checksum_mismatch"
                    continue
                entry["status"] = "verified"
            else:
                entry["status"] = "unverified"
            with gzip.open(path, "rt", newline="") as handle:
                header = set(next(csv.reader(handle)))
            missing = sorted(columns - header)
            if missing:
                entry.update(status="invalid_schema", missing_columns=missing)
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                entry["status"] = "changing_download"
        except (OSError, EOFError, UnicodeError, StopIteration, csv.Error) as exc:
            entry.update(status="unreadable", reason=type(exc).__name__)
    ready = all(row["status"] == "verified" for row in files.values())
    return {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_root": str(root), "dataset": "MIMIC-IV", "files": files,
        "ready": ready, "pipeline_status": "ready" if ready else "skipped_incomplete_dataset",
        "note": "No raw files modified. Missing or unverified files are not silently treated as empty tables.",
    }
