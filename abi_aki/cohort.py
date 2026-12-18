"""Retrospective acute ABI ascertainment; ICD codes are NOT timed predictors."""

import pandas as pd


ABI_TYPES = ["tbi", "epidural", "subdural", "subarachnoid", "intracerebral", "ischemic_stroke"]


def abi_types(code, version):
    code = str(code).upper().replace(".", "").strip()
    result = set()
    if int(version) == 10:
        # Initial encounter only: exclude subsequent care and sequelae S06...D/S.
        if code.startswith("S06") and len(code) == 7 and code.endswith("A"):
            result.add("tbi")
            for prefix, label in [("S064", "epidural"), ("S065", "subdural"), ("S066", "subarachnoid"), ("S063", "intracerebral")]:
                if code.startswith(prefix):
                    # S06.3 includes contusions; do not label every contusion ICH.
                    if prefix != "S063" or code.startswith(("S0634", "S0635", "S0636")):
                        result.add(label)
        for prefix, label in [("I60", "subarachnoid"), ("I61", "intracerebral"), ("I621", "epidural"), ("I63", "ischemic_stroke")]:
            if code.startswith(prefix):
                result.add(label)
        # I62.00 unspecified and I62.02 chronic SDH do not establish acute SDH.
        if code.startswith("I6201"):
            result.add("subdural")
    elif int(version) == 9:
        if code.startswith(tuple(str(i) for i in range(850, 855))):
            result.add("tbi")
        # Fracture codes only when an associated intracranial injury is encoded.
        if code[:3] in {"800", "801", "803", "804"} and len(code) >= 4 and code[3] in "12346789":
            result.add("tbi")
        if code.startswith(("8524", "8525", "4320")):
            result.add("epidural")
        if code.startswith(("8522", "8523", "4321")):
            result.add("subdural")
        if code.startswith(("430", "8520", "8521")):
            result.add("subarachnoid")
        # 853 is unspecified intracranial hemorrhage: TBI, not localized ICH.
        if code.startswith("431"):
            result.add("intracerebral")
        # 433/434 without infarction must not enter the ischemic-stroke cohort.
        if code.startswith(("433", "434")) and len(code) == 5 and code[-1] == "1":
            result.add("ischemic_stroke")
    return result


def build_cohort(patients, admissions, stays, diagnoses, config):
    for frame, key in [(patients, "subject_id"), (admissions, "hadm_id"), (stays, "stay_id")]:
        if frame[key].isna().any() or frame[key].duplicated().any():
            raise ValueError(f"{key} must be unique and nonmissing")
    stays = stays.copy()
    for col in ["intime", "outtime"]:
        stays[col] = pd.to_datetime(stays[col], errors="raise")
    if stays[["intime", "outtime"]].isna().any().any() or (stays.outtime <= stays.intime).any():
        raise ValueError("Invalid ICU interval")
    first = stays.sort_values(["subject_id", "intime", "stay_id"]).drop_duplicates("subject_id")
    flow = {"all_icu_stays": len(stays), "first_icu_patients": len(first)}
    first = first.merge(patients, on="subject_id", validate="one_to_one")
    first["age"] = first.anchor_age + first.intime.dt.year - first.anchor_year
    first = first.loc[first.age > config["age_strictly_greater_than"]].copy()
    flow["adults"] = len(first)
    diagnoses = diagnoses.copy()
    diagnoses["abi_types"] = [abi_types(c, v) for c, v in zip(diagnoses.icd_code, diagnoses.icd_version)]
    flags = diagnoses.loc[diagnoses.abi_types.map(bool)].groupby(["subject_id", "hadm_id"]).abi_types.agg(lambda x: set().union(*x))
    first = first.merge(flags, on=["subject_id", "hadm_id"], validate="many_to_one")
    first = first.merge(admissions, on=["subject_id", "hadm_id"], validate="many_to_one", suffixes=("", "_admission"))
    for col in ["admittime", "dischtime", "deathtime", "edregtime"]:
        if col in first:
            first[col] = pd.to_datetime(first[col], errors="raise")
    for kind in ABI_TYPES:
        first["abi_" + kind] = first.abi_types.map(lambda x: int(kind in x))
    first = first.drop(columns="abi_types")
    flow["adult_first_icu_with_abi_code"] = len(first)
    # ESRD/dialysis dependence changes the meaning of incident AKI.
    codes = diagnoses.icd_code.astype(str).str.replace(".", "", regex=False).str.upper()
    # Current-admission dialysis encounters/status can be a CONSEQUENCE of AKI.
    # Only ESRD-specific codes qualify here; dependence requires prior admission.
    esrd = ((diagnoses.icd_version.eq(10) & codes.str.startswith("N186"))
            | (diagnoses.icd_version.eq(9) & codes.str.startswith("5856")))
    esrd_admissions = set(diagnoses.loc[esrd, "hadm_id"])
    first = first.loc[~first.hadm_id.isin(esrd_admissions)].copy()
    flow["after_esrd_dialysis_dependence_exclusion"] = len(first)
    # Only prior discharged hospital admissions establish historical comorbidity.
    prior = diagnoses.merge(admissions[["subject_id", "hadm_id", "dischtime"]], on=["subject_id", "hadm_id"], validate="many_to_one")
    prior["dischtime"] = pd.to_datetime(prior.dischtime)
    prior = prior.merge(first[["subject_id", "stay_id", "intime", "admittime"]], on="subject_id")
    prior = prior.loc[prior.dischtime < prior.admittime]
    prior_code = prior.icd_code.astype(str).str.replace(".", "", regex=False).str.upper()
    dependence = ((prior.icd_version.eq(10) & prior_code.str.startswith(("N186", "Z992")))
                  | (prior.icd_version.eq(9) & prior_code.str.startswith(("5856", "V451"))))
    first = first.loc[~first.stay_id.isin(prior.loc[dependence, "stay_id"])].copy()
    flow["after_prior_dialysis_dependence_exclusion"] = len(first)
    for name, icd9, icd10 in [
        ("ckd", ("585",), ("N18",)), ("diabetes", ("250",), ("E10", "E11", "E13")),
        ("hypertension", ("401", "402", "403", "404", "405"), ("I10", "I11", "I12", "I13", "I15")),
        ("hyperlipidemia", ("272",), ("E78",)),
    ]:
        code = prior.icd_code.astype(str).str.replace(".", "", regex=False).str.upper()
        positive = (prior.icd_version.eq(9) & code.str.startswith(icd9)) | (prior.icd_version.eq(10) & code.str.startswith(icd10))
        first["history_" + name] = first.stay_id.isin(prior.loc[positive, "stay_id"]).astype(int)
    first["has_prior_admission"] = first.stay_id.isin(prior.stay_id).astype(int)
    return first.reset_index(drop=True), flow
