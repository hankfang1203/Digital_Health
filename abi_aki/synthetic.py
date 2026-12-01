"""Small fabricated raw MIMIC-like files for an end-to-end software smoke test."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .data_audit import TABLES


def make_demo(root, n=180, seed=42):
    root = Path(root)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("Synthetic fixture destination must be empty")
    rng = np.random.default_rng(seed)
    tables = {name: [] for name in TABLES}
    start = pd.Timestamp("2150-01-01")
    for i in range(n):
        subject, admission, stay = i + 1, i + 10001, i + 20001
        intime = start + pd.Timedelta(days=i * 10)
        risk = rng.normal()
        positive = rng.random() < 1 / (1 + np.exp(-(risk - 0.6)))
        idrow = {"subject_id": subject, "hadm_id": admission, "stay_id": stay}
        tables["hosp/patients.csv.gz"].append({"subject_id": subject, "gender": "M" if i % 2 else "F", "anchor_age": int(rng.integers(25, 85)), "anchor_year": intime.year})
        tables["hosp/admissions.csv.gz"].append({"subject_id": subject, "hadm_id": admission, "admittime": intime - pd.Timedelta(hours=24),
            "dischtime": intime + pd.Timedelta(hours=200), "deathtime": None, "race": "SYNTHETIC"})
        tables["icu/icustays.csv.gz"].append({**idrow, "intime": intime, "outtime": intime + pd.Timedelta(hours=192)})
        tables["hosp/diagnoses_icd.csv.gz"].append({"subject_id": subject, "hadm_id": admission, "icd_code": ["I610", "S065X0A", "I630"][i % 3], "icd_version": 10})
        baseline = float(rng.uniform(0.65, 1.1))
        creatinine_samples = [(-12, baseline), (2, baseline), (23, baseline + 0.02)]
        creatinine_samples += [(h, baseline + (0.5 if positive else 0.02)) for h in [47, 71, 95, 119, 143, 167]]
        for hour, value in creatinine_samples:
            tables["hosp/labevents.csv.gz"].append({"subject_id": subject, "hadm_id": admission, "itemid": 50912,
                "charttime": intime + pd.Timedelta(hours=hour), "storetime": intime + pd.Timedelta(hours=hour + 0.25), "valuenum": value, "valueuom": "mg/dL"})
        for itemid, value, unit in [(51006, 18 + 4 * risk + rng.normal(), "mg/dL"), (50983, 140 + rng.normal(0, 3), "mEq/L"), (50971, 4 + rng.normal(0, .3), "mEq/L")]:
            for hour in [2, 12, 23]:
                tables["hosp/labevents.csv.gz"].append({"subject_id": subject, "hadm_id": admission, "itemid": itemid,
                    "charttime": intime + pd.Timedelta(hours=hour), "storetime": intime + pd.Timedelta(hours=hour + 0.25), "valuenum": value, "valueuom": unit})
        for itemid, value, unit in [(226512, 70, "kg"), (220045, 80 + risk * 5 + rng.normal(), "bpm"),
                                    (220052, 80 - risk * 3 + rng.normal(), "mmHg"),
                                    (220739, int(np.clip(round(3 - risk), 1, 4)), ""),
                                    (223900, 4, ""), (223901, int(np.clip(round(5 - risk), 1, 6)), "")]:
            for hour in [1, 12, 23]:
                tables["icu/chartevents.csv.gz"].append({**idrow, "itemid": itemid, "charttime": intime + pd.Timedelta(hours=hour),
                    "storetime": intime + pd.Timedelta(hours=hour + .1), "valuenum": value, "value": str(value), "valueuom": unit})
        for hour in range(1, 169):
            volume = 80 + rng.normal(0, 3)
            tables["icu/outputevents.csv.gz"].append({**idrow, "itemid": 226559, "charttime": intime + pd.Timedelta(hours=hour),
                "storetime": intime + pd.Timedelta(hours=hour), "value": volume, "valueuom": "mL"})
        if risk > 0:
            tables["icu/inputevents.csv.gz"].append({**idrow, "itemid": 220995, "starttime": intime + pd.Timedelta(hours=2),
                "endtime": intime + pd.Timedelta(hours=3), "storetime": intime + pd.Timedelta(hours=3), "amount": 100,
                "amountuom": "mL", "statusdescription": "FinishedRunning"})
    tables["hosp/d_labitems.csv.gz"] = [{"itemid": 50912, "label": "Creatinine", "fluid": "Blood"}, {"itemid": 51006, "label": "Urea Nitrogen", "fluid": "Blood"}]
    tables["icu/d_items.csv.gz"] = [{"itemid": 220995, "label": "Mannitol"}, {"itemid": 221211, "label": "NaCl 3%"}]
    checksums = []
    for relative, records in tables.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        frame = pd.DataFrame(records) if records else pd.DataFrame(columns=sorted(TABLES[relative]))
        frame.to_csv(path, index=False)
        checksums.append(hashlib.sha256(path.read_bytes()).hexdigest() + "  " + relative)
    (root / "SHA256SUMS.txt").write_text("\n".join(checksums) + "\n")
    (root / "SYNTHETIC_ONLY.txt").write_text("Fabricated data for software testing. Not patients and not clinical evidence.\n")
