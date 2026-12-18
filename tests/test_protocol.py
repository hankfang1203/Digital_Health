"""Boundary tests use fabricated patients; no MIMIC access required."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from abi_aki.cohort import abi_types, build_cohort
from abi_aki.config import load_config
from abi_aki.data_audit import inspect_dataset
from abi_aki.events import normalize_numeric
from abi_aki.features import available_numeric, feature_groups
from abi_aki.labels import available_urine, creatinine_stages, covered_volume, label_stay, landmark_assessment, landmark_eligibility, select_weight, urine_intervals, urine_stages
from abi_aki.modeling import patient_split
from abi_aki.preprocessing import TabularPreprocessor
from abi_aki.synthetic import make_demo


TIME = pd.Timestamp("2150-01-01")


def numeric(hours, values, feature="creatinine"):
    return pd.DataFrame({"charttime": [TIME + pd.Timedelta(hours=h) for h in hours],
                         "storetime": [TIME + pd.Timedelta(hours=h) for h in hours], "value": values, "feature": feature})


def config(**overrides):
    result = load_config()
    result.update(overrides)
    return result


def regular_case():
    stay = SimpleNamespace(stay_id=1, intime=TIME, outtime=TIME + pd.Timedelta(hours=192),
                           dischtime=TIME + pd.Timedelta(hours=200), deathtime=pd.NaT, admittime=TIME - pd.Timedelta(hours=24))
    hours = [-12, 2, 23, 47, 71, 95, 119, 143, 167]
    events = pd.concat([numeric(hours, [1] * len(hours)), numeric([0], [70], "weight")])
    urine = numeric(range(1, 169), [70] * 168, "urine")
    rrt = pd.DataFrame({"charttime": pd.Series(dtype="datetime64[ns]")})
    return stay, events, urine, rrt


class KDIGOTests(unittest.TestCase):
    def test_absolute_boundary(self):
        result = creatinine_stages(numeric([0, 48], [1, 1.3]))
        self.assertEqual(result.stage.tolist(), [0, 1])

    def test_absolute_outside_48h(self):
        result = creatinine_stages(numeric([0, 48.1], [1, 1.3]))
        self.assertEqual(result.stage.tolist(), [0, 0])

    def test_ratio_and_stages(self):
        for value, expected in [(1.5, 1), (2, 2), (3, 3)]:
            self.assertEqual(creatinine_stages(numeric([0, 168], [1, value])).stage.iloc[-1], expected)

    def test_stable_high_is_not_acute(self):
        self.assertEqual(creatinine_stages(numeric([0, 24], [4.5, 4.5])).stage.iloc[-1], 0)

    def test_no_future_baseline(self):
        self.assertEqual(creatinine_stages(numeric([0, 24], [2, 1])).stage.tolist(), [0, 0])

    def test_reference_older_than_seven_days_unknown(self):
        row = creatinine_stages(numeric([0, 169], [1, 2])).iloc[-1]
        self.assertFalse(row.assessable)
        self.assertEqual(row.stage, 0)

    def test_single_sample_is_unassessable(self):
        self.assertFalse(creatinine_stages(numeric([0], [1])).assessable.iloc[0])

    def test_same_time_not_prior_reference(self):
        result = creatinine_stages(numeric([0, 0], [1, 2]))
        self.assertEqual(len(result), 1)
        self.assertFalse(result.assessable.iloc[0])

    def test_urine_stages_and_strict_rate(self):
        for volume, hour, expected in [(35, 6, 0), (34, 6, 1), (34, 12, 2), (0, 12, 3), (20, 24, 3)]:
            intervals = urine_intervals(numeric(range(0, hour + 1), [volume] * (hour + 1)), TIME, hour, 2)
            result = urine_stages(intervals, 70.0, TIME, hour)
            self.assertEqual(result.stage.iloc[-1], expected)

    def test_missing_urine_is_not_zero(self):
        intervals = urine_intervals(numeric([6], [0]), TIME, 6, 2)
        self.assertTrue(np.isnan(covered_volume(intervals, 0, 6)[0]))
        result = urine_stages(intervals, 70.0, TIME, 6)
        self.assertFalse(result.assessable.iloc[0])

    def test_missing_weight_makes_urine_unassessable(self):
        intervals = urine_intervals(numeric(range(0, 7), [0] * 7), TIME, 6, 2)
        self.assertFalse(urine_stages(intervals, None, TIME, 6).assessable.any())

    def test_weight_selection_lookback_and_availability(self):
        weights = numeric([-24 * 13, -1, 5], [80, 75, 70], "weight")
        self.assertEqual(select_weight(weights, TIME, 14, TIME + pd.Timedelta(hours=168)), (75.0, "pre_icu"))
        only_old = numeric([-24 * 15], [80], "weight")
        self.assertEqual(select_weight(only_old, TIME, 14, TIME + pd.Timedelta(hours=168)), (None, "missing"))
        within = numeric([-24 * 13], [80], "weight")
        self.assertEqual(select_weight(within, TIME, 14, TIME + pd.Timedelta(hours=168))[0], 80.0)
        icu_only = numeric([30, 5], [72, 70], "weight")
        self.assertEqual(select_weight(icu_only, TIME, 14, TIME + pd.Timedelta(hours=168)), (70.0, "icu"))
        late_store = numeric([5], [70], "weight"); late_store["storetime"] = TIME + pd.Timedelta(hours=30)
        cutoff = TIME + pd.Timedelta(hours=24)
        self.assertEqual(select_weight(late_store, TIME, 14, cutoff, stored_by=cutoff), (None, "missing"))

    def test_future_urine_interval_cannot_establish_baseline(self):
        intervals = urine_intervals(numeric([0, 1, 2, 3, 4, 5, 7], [35, 35, 35, 35, 35, 35, 0]), TIME, 7, 2)
        result = urine_stages(intervals, 70.0, TIME, 7)
        at_six = result.loc[result.charttime.eq(TIME + pd.Timedelta(hours=6))].iloc[0]
        self.assertFalse(at_six.assessable)
        self.assertEqual(at_six.stage, 0)

    def test_negative_irrigation_net_unknown(self):
        intervals = urine_intervals(numeric(range(1, 7), [50, 50, -10, 50, 50, 50]), TIME, 6, 2)
        self.assertTrue(np.isnan(covered_volume(intervals, 0, 6)[0]))

    def test_invalid_urine_timestamp_preserves_gap(self):
        intervals = urine_intervals(numeric(range(0, 7), [70, 70, 70, np.nan, 70, 70, 70]), TIME, 6, 2)
        volume, coverage = covered_volume(intervals, 0, 6)
        self.assertTrue(np.isnan(volume))
        self.assertEqual(coverage, 5)

    def test_first_record_only_anchors(self):
        intervals = urine_intervals(numeric([2, 3], [500, 70]), TIME, 3, None)
        self.assertEqual(intervals, [(2.0, 3.0, 70.0)])

    def test_interval_longer_than_cap_is_unobserved(self):
        intervals = urine_intervals(numeric([0, 9, 10], [0, 75, 70]), TIME, 10, load_config()["urine_max_gap_hours"])
        self.assertEqual(intervals, [(9.0, 10.0, 70.0)])
        self.assertEqual(urine_intervals(numeric([0, 6], [0, 300]), TIME, 6, 6), [(0.0, 6.0, 300.0)])

    def test_invalid_irrigant_component_invalidates_net(self):
        urine = pd.concat([numeric(range(1, 7), [70] * 6), numeric([3], [np.nan])])
        intervals = urine_intervals(urine, TIME, 6, 2)
        self.assertTrue(np.isnan(covered_volume(intervals, 0, 6)[0]))

    def test_negative_case(self):
        result = label_stay(*regular_case(), load_config())
        self.assertEqual(result["aki_label"], 0)

    def test_landmark_and_horizon_boundaries(self):
        for hour, expected in [(24, "excluded_preexisting_aki"), (24.01, "positive"), (168, "positive"), (168.01, "negative")]:
            stay, events, urine, rrt = regular_case()
            events = pd.concat([events, numeric([hour], [1.5])])
            self.assertEqual(label_stay(stay, events, urine, rrt, load_config())["label_status"], expected)

    def test_first_icu_creatinine_can_serve_as_reference(self):
        stay, events, urine, rrt = regular_case()
        events = events.loc[events.charttime >= TIME]
        self.assertEqual(label_stay(stay, events, urine, rrt, load_config())["label_status"], "negative")
        strict = config(creatinine_reference_policy="pre_icu_required", baseline_requirement="confirmed")
        self.assertEqual(label_stay(stay, events, urine, rrt, strict)["label_status"], "unknown_baseline")

    def test_future_positive_does_not_resolve_unknown_baseline(self):
        stay, events, urine, rrt = regular_case()
        first_day = events.feature.eq("creatinine") & events.charttime.between(TIME, TIME + pd.Timedelta(hours=24))
        events = pd.concat([events.loc[~first_day], numeric([48], [2])])
        self.assertIsNone(label_stay(stay, events, urine, rrt, config(baseline_requirement="confirmed"))["aki_label"])
        # Default: only OBSERVED early AKI excludes; unconfirmed baseline is kept and flagged.
        result = label_stay(stay, events, urine, rrt, load_config())
        self.assertEqual((result["aki_label"], result["baseline_confirmed"]), (1, False))

    def test_late_early_sample_excludes_not_predicts(self):
        stay, events, urine, rrt = regular_case()
        late = numeric([23.5], [2]); late["storetime"] = TIME + pd.Timedelta(hours=25)
        events = pd.concat([events, late])
        self.assertEqual(label_stay(stay, events, urine, rrt, load_config())["label_status"], "excluded_preexisting_aki")
        self.assertFalse(available_numeric(events, TIME, TIME + pd.Timedelta(hours=24)).value.eq(2).any())

    def test_death_censors_but_alive_icu_discharge_is_observed(self):
        stay, events, urine, rrt = regular_case(); stay.deathtime = TIME + pd.Timedelta(hours=40)
        result = label_stay(stay, events, urine, rrt, load_config())
        self.assertEqual((result["label_status"], result["followup_end"]), ("censored_before_horizon", "death"))
        for field in ["outtime", "dischtime"]:
            stay, events, urine, rrt = regular_case()
            setattr(stay, field, TIME + pd.Timedelta(hours=40))
            events = pd.concat([events, numeric([36], [1])])
            self.assertEqual(label_stay(stay, events, urine, rrt, load_config())["label_status"], "negative")
            self.assertEqual(label_stay(stay, events, urine, rrt, config(outcome_followup="full_horizon"))["label_status"],
                             "censored_before_horizon")

    def test_short_followup_without_outcome_creatinine_is_unknown(self):
        stay, events, urine, rrt = regular_case(); stay.outtime = TIME + pd.Timedelta(hours=30)
        result = label_stay(stay, events, urine, rrt, load_config())
        self.assertEqual(result["label_status"], "unknown_outcome")
        self.assertIn("no_comparable_outcome_creatinine", result["label_reason_codes"])

    def test_positive_before_censor_kept(self):
        stay, events, urine, rrt = regular_case(); stay.outtime = TIME + pd.Timedelta(hours=30)
        events = pd.concat([events, numeric([26], [2])])
        self.assertEqual(label_stay(stay, events, urine, rrt, load_config())["aki_label"], 1)

    def test_event_after_death_ignored(self):
        stay, events, urine, rrt = regular_case(); stay.deathtime = TIME + pd.Timedelta(hours=12)
        events = pd.concat([events, numeric([24], [2])])
        self.assertIsNone(label_stay(stay, events, urine, rrt, load_config())["aki_label"])

    def test_rrt(self):
        for hour, expected in [(24, "excluded_preexisting_aki"), (48, "positive")]:
            stay, events, urine, _ = regular_case()
            rrt = pd.DataFrame({"charttime": [TIME + pd.Timedelta(hours=hour)]})
            result = label_stay(stay, events, urine, rrt, load_config())
            self.assertEqual(result["label_status"], expected)
            self.assertEqual(result["max_aki_stage"], 3)

    def test_missing_outcome_urine_day_not_negative(self):
        stay, events, urine, rrt = regular_case()
        urine = urine.loc[~urine.charttime.between(TIME + pd.Timedelta(hours=72), TIME + pd.Timedelta(hours=96))]
        result = label_stay(stay, events, urine, rrt, load_config())
        self.assertEqual((result["label_status"], result["outcome_missing_urine_days"]), ("unknown_outcome", "4"))
        one_hour = regular_case()[2]
        one_hour = one_hour.loc[one_hour.charttime != TIME + pd.Timedelta(hours=168)]
        self.assertEqual(label_stay(stay, events, one_hour, rrt, load_config())["label_status"], "negative")

    def test_creatinine_gap_limit(self):
        stay, events, urine, rrt = regular_case()
        shifted = events.copy()
        shifted.loc[shifted.feature.eq("creatinine") & shifted.charttime.eq(TIME + pd.Timedelta(hours=71)), "charttime"] = TIME + pd.Timedelta(hours=82)
        self.assertEqual(label_stay(stay, shifted, urine, rrt, load_config())["label_status"], "negative")  # 35h gap
        dropped = events.loc[~(events.feature.eq("creatinine") & events.charttime.eq(TIME + pd.Timedelta(hours=71)))]
        result = label_stay(stay, dropped, urine, rrt, load_config())  # 48h gap
        self.assertEqual((result["label_status"], result["label_reason_codes"]), ("unknown_outcome", "outcome_creatinine_gap_exceeds_limit"))

    def test_urine_event_must_lie_after_landmark(self):
        stay, events, urine, rrt = regular_case()
        low = urine.charttime.between(TIME + pd.Timedelta(hours=23), TIME + pd.Timedelta(hours=26))
        spanning = urine.copy(); spanning.loc[low, "value"] = 10
        self.assertEqual(label_stay(stay, events, spanning, rrt, load_config())["label_status"], "excluded_evolving_at_landmark")
        self.assertEqual(label_stay(stay, events, spanning, rrt, config(uo_outcome_window="any"))["label_status"], "positive")
        later = urine.copy(); later.loc[urine.charttime.between(TIME + pd.Timedelta(hours=41), TIME + pd.Timedelta(hours=48)), "value"] = 10
        result = label_stay(stay, events, later, rrt, load_config())
        self.assertEqual((result["label_status"], result["first_aki_source"]), ("positive", "urine"))
        self.assertGreaterEqual(result["first_aki_hour"], 30)

    def test_pre_encounter_creatinine_aki_does_not_exclude(self):
        stay, events, urine, rrt = regular_case()
        events = pd.concat([events, numeric([-100, -90], [1.0, 1.6])])
        self.assertEqual(label_stay(stay, events, urine, rrt, load_config())["label_status"], "negative")
        self.assertEqual(label_stay(stay, events, urine, rrt, config(early_aki_scope="lookback"))["label_status"], "excluded_preexisting_aki")
        in_encounter = pd.concat([regular_case()[1], numeric([-20, -10], [1.0, 1.6])])
        self.assertEqual(label_stay(stay, in_encounter, urine, rrt, load_config())["label_status"], "excluded_preexisting_aki")


class SensitivityDesignTests(unittest.TestCase):
    def oliguric_later(self):
        stay, events, urine, rrt = regular_case()
        urine = urine.copy(); urine.loc[urine.charttime.between(TIME + pd.Timedelta(hours=41), TIME + pd.Timedelta(hours=48)), "value"] = 10
        return stay, events, urine, rrt

    def test_creatinine_only_ignores_urine(self):
        stay, events, urine, rrt = self.oliguric_later()
        self.assertEqual(label_stay(stay, events, urine, rrt, load_config())["label_status"], "positive")
        result = label_stay(stay, events, urine, rrt, config(aki_criteria="creatinine_only"))
        self.assertEqual(result["label_status"], "negative")
        # Missing outcome urine cannot make a creatinine-only negative unknown
        sparse = urine.loc[~urine.charttime.between(TIME + pd.Timedelta(hours=72), TIME + pd.Timedelta(hours=96))]
        self.assertEqual(label_stay(stay, events, sparse, rrt, config(aki_criteria="creatinine_only"))["label_status"], "negative")
        creat = pd.concat([events, numeric([60], [1.5])])
        self.assertEqual(label_stay(stay, creat, urine, rrt, config(aki_criteria="creatinine_only"))["first_aki_source"], "creatinine")

    def test_stage_two_outcome(self):
        stay, events, urine, rrt = regular_case()
        stage1 = pd.concat([events, numeric([60], [1.5])])
        self.assertEqual(label_stay(stay, stage1, urine, rrt, config(outcome_min_stage=2))["label_status"], "negative")
        stage2 = pd.concat([events, numeric([60], [2.0])])
        self.assertEqual(label_stay(stay, stage2, urine, rrt, config(outcome_min_stage=2))["label_status"], "positive")
        early_stage1 = pd.concat([events, numeric([10], [1.5])])
        self.assertEqual(label_stay(stay, early_stage1, urine, rrt, config(outcome_min_stage=2))["label_status"], "excluded_preexisting_aki")

    def test_icu_any_time_design_keeps_early_aki(self):
        stay, events, urine, rrt = regular_case()
        gu = config(outcome_design="icu_any_time", training_baseline="all_in_icu")
        early = pd.concat([events, numeric([10], [1.5])])
        result = label_stay(stay, early, urine, rrt, gu)
        self.assertEqual((result["aki_label"], result["aki_by_landmark"]), (1, True))
        self.assertEqual(label_stay(stay, events, urine, rrt, gu)["aki_label"], 0)
        stay.outtime = TIME + pd.Timedelta(hours=20)
        self.assertEqual(label_stay(stay, early, urine, rrt, gu)["label_status"], "censored_before_prediction")


class LeakageAndIntegrityTests(unittest.TestCase):
    def test_availability_cutoff_and_missing_storetime(self):
        events = numeric([1, 2, 24, 24.1], [1, 2, 3, 4])
        events.loc[0, "storetime"] = pd.NaT
        events.loc[1, "storetime"] = TIME + pd.Timedelta(hours=25)
        self.assertEqual(available_numeric(events, TIME, TIME + pd.Timedelta(hours=24)).value.tolist(), [3])

    def test_late_urine_does_not_bridge_coverage(self):
        urine = numeric(range(1, 7), [70] * 6)
        urine.loc[2, "storetime"] = TIME + pd.Timedelta(hours=8)
        usable = available_urine(urine, TIME, TIME + pd.Timedelta(hours=6))
        intervals = urine_intervals(usable, TIME, 6, 2)
        self.assertEqual(covered_volume(intervals, 0, 6)[1], 4)  # anchor at hour 1; late hour-3 record leaves 2-3 uncovered
        self.assertTrue(np.isnan(covered_volume(intervals, 0, 6)[0]))

    def test_eligibility_independent_of_future_outcome(self):
        stay, events, urine, rrt = regular_case()
        rrt["storetime"] = pd.Series(dtype="datetime64[ns]")
        self.assertEqual(landmark_eligibility(stay, events, urine, rrt, load_config()), "eligible")
        future = pd.concat([events, numeric([48], [4])])
        self.assertEqual(landmark_eligibility(stay, future, urine, rrt, load_config()), "eligible")
        early = pd.concat([events, numeric([5], [2])])
        self.assertEqual(landmark_eligibility(stay, early, urine, rrt, load_config()), "preexisting_aki")

    def test_late_reference_needs_policy_or_icu_reference(self):
        stay, events, urine, rrt = regular_case()
        events.loc[events.charttime < TIME, "storetime"] = TIME + pd.Timedelta(hours=25)
        rrt["storetime"] = pd.Series(dtype="datetime64[ns]")
        self.assertEqual(landmark_eligibility(stay, events, urine, rrt, load_config()), "eligible")
        strict = config(creatinine_reference_policy="pre_icu_required")
        self.assertEqual(landmark_eligibility(stay, events, urine, rrt, strict), "unknown_baseline")

    def test_one_complete_6h_urine_window_is_enough(self):
        stay, events, urine, rrt = regular_case()
        rrt["storetime"] = pd.Series(dtype="datetime64[ns]")
        late_start = urine.loc[urine.charttime >= TIME + pd.Timedelta(hours=17)]
        self.assertEqual(landmark_eligibility(stay, events, late_start, rrt, load_config()), "eligible")
        too_late = urine.loc[urine.charttime >= TIME + pd.Timedelta(hours=20)]
        result = landmark_assessment(stay, events, too_late, rrt, load_config())
        self.assertEqual((result["eligibility_status"], result["eligibility_reason_codes"]),
                         ("unknown_baseline", "no_complete_6h_urine_window_by_landmark"))

    def test_first_day_needs_icu_creatinine(self):
        stay, events, urine, rrt = regular_case()
        first_day = events.feature.eq("creatinine") & events.charttime.between(TIME, TIME + pd.Timedelta(hours=24))
        self.assertEqual(label_stay(stay, events.loc[~first_day], urine, rrt, config(baseline_requirement="confirmed"))["label_status"], "unknown_baseline")
        self.assertEqual(label_stay(stay, events.loc[~first_day], urine, rrt, load_config())["baseline_confirmed"], False)
        no_recent = events.loc[~(events.feature.eq("creatinine") & events.charttime.eq(TIME + pd.Timedelta(hours=23)))]
        self.assertNotEqual(label_stay(stay, no_recent, urine, rrt, load_config())["label_status"], "unknown_baseline")

    def test_pre_icu_or_late_weight_is_used_for_whole_stay(self):
        stay, events, urine, rrt = regular_case()
        rrt["storetime"] = pd.Series(dtype="datetime64[ns]")
        no_weight = events.loc[events.feature.ne("weight")]
        self.assertEqual(landmark_assessment(stay, no_weight, urine, rrt, load_config())["eligibility_reason_codes"], "missing_weight")
        pre_icu = pd.concat([no_weight, numeric([-24 * 10], [70], "weight")])
        self.assertEqual(landmark_eligibility(stay, pre_icu, urine, rrt, load_config()), "eligible")
        too_old = pd.concat([no_weight, numeric([-24 * 15], [70], "weight")])
        self.assertEqual(landmark_eligibility(stay, too_old, urine, rrt, load_config()), "unknown_baseline")
        late = pd.concat([no_weight, numeric([23], [70], "weight")])
        oliguric = urine.copy(); oliguric.loc[oliguric.charttime <= TIME + pd.Timedelta(hours=12), "value"] = 20
        self.assertEqual(landmark_eligibility(stay, late, oliguric, rrt, load_config()), "preexisting_aki")
        self.assertEqual(label_stay(stay, late, oliguric, rrt, load_config())["label_status"], "excluded_preexisting_aki")

    def test_static_baseline_excludes_every_dynamic_measurement(self):
        groups = feature_groups()
        expected_static = {"age", "gender", "race", "admission_weight_kg", "history_ckd", "history_diabetes", "history_hypertension",
                           "history_hyperlipidemia", "has_prior_admission"}
        self.assertEqual(set(groups["baseline"]), expected_static)
        self.assertTrue(expected_static < set(groups["advanced"]))
        self.assertFalse(set(groups["baseline"]) & set(groups["dynamic_only"]))
        self.assertTrue({"urine_ml", "creatinine_last", "gcs_eye_min", "mannitol_use"} <= set(groups["advanced"]))

    def test_cohort_first_stay_selected_before_abi_filter(self):
        with tempfile.TemporaryDirectory() as temp:
            make_demo(temp, n=2)
            patients, admissions, stays, diagnoses = [pd.read_csv(Path(temp) / p) for p in ["hosp/patients.csv.gz", "hosp/admissions.csv.gz", "icu/icustays.csv.gz", "hosp/diagnoses_icd.csv.gz"]]
            earlier = stays.iloc[0].copy()
            earlier["stay_id"] = 90001; earlier["hadm_id"] = 90001
            earlier["intime"] = TIME - pd.Timedelta(days=30); earlier["outtime"] = TIME - pd.Timedelta(days=29)
            stays = pd.concat([stays, earlier.to_frame().T], ignore_index=True)
            result, _ = build_cohort(patients, admissions, stays, diagnoses, load_config())
            self.assertNotIn(1, result.subject_id.tolist())

    def test_new_dialysis_status_does_not_exclude_incident_cases(self):
        with tempfile.TemporaryDirectory() as temp:
            make_demo(temp, n=2)
            patients, admissions, stays, diagnoses = [pd.read_csv(Path(temp) / p) for p in ["hosp/patients.csv.gz", "hosp/admissions.csv.gz", "icu/icustays.csv.gz", "hosp/diagnoses_icd.csv.gz"]]
            extra = {"subject_id": 1, "hadm_id": 10001, "icd_code": "Z992", "icd_version": 10}
            diagnoses = pd.concat([diagnoses, pd.DataFrame([extra])], ignore_index=True)
            result, _ = build_cohort(patients, admissions, stays, diagnoses, load_config())
            self.assertIn(1, result.subject_id.tolist())

    def test_static_history_must_precede_hospital_admission(self):
        with tempfile.TemporaryDirectory() as temp:
            make_demo(temp, n=2)
            patients, admissions, stays, diagnoses = [pd.read_csv(Path(temp) / p) for p in ["hosp/patients.csv.gz", "hosp/admissions.csv.gz", "icu/icustays.csv.gz", "hosp/diagnoses_icd.csv.gz"]]
            previous = admissions.iloc[0].copy()
            previous["hadm_id"] = 90001
            previous["admittime"] = TIME - pd.Timedelta(hours=72)
            previous["dischtime"] = TIME - pd.Timedelta(hours=12)
            admissions = pd.concat([admissions, previous.to_frame().T], ignore_index=True)
            diagnoses = pd.concat([diagnoses, pd.DataFrame([{"subject_id": 1, "hadm_id": 90001, "icd_code": "N183", "icd_version": 10}])])
            result, _ = build_cohort(patients, admissions, stays, diagnoses, load_config())
            self.assertEqual(result.loc[result.subject_id.eq(1), "history_ckd"].iloc[0], 0)
            admissions.loc[admissions.hadm_id.eq(90001), "dischtime"] = TIME - pd.Timedelta(hours=25)
            result, _ = build_cohort(patients, admissions, stays, diagnoses, load_config())
            self.assertEqual(result.loc[result.subject_id.eq(1), "history_ckd"].iloc[0], 1)

    def test_creatinine_unit_conversion(self):
        frame = pd.DataFrame({"itemid": [50912, 50912], "valuenum": [88.4, 1], "valueuom": ["umol/L", "mystery"], "charttime": [TIME] * 2, "storetime": [TIME] * 2})
        result = normalize_numeric(frame, {50912: "creatinine"})
        self.assertEqual(result.value.tolist(), [1])

    def test_patient_disjoint_and_reject_duplicates(self):
        data = pd.DataFrame({"subject_id": range(100), "stay_id": range(100), "aki_label": [0, 1] * 50})
        split = patient_split(data, load_config())
        self.assertEqual(split.value_counts().to_dict(), {"train": 60, "validation": 20, "test": 20})
        data.loc[1, "subject_id"] = 0
        with self.assertRaises(ValueError): patient_split(data, load_config())

    def test_preprocess_does_not_learn_from_test(self):
        train = pd.DataFrame({"age": [20., 30., 40., 50., 60.], "rare": [np.nan] * 5, "gender": ["M", "F", "F", "M", "F"]})
        prep = TabularPreprocessor().fit(train)
        median = prep.medians_.copy(); upper = prep.upper_.copy()
        test = train.copy(); test["age"] = 10000; test["gender"] = "NEW"
        result = prep.transform(test)
        self.assertTrue(np.isfinite(result).all())
        pd.testing.assert_series_equal(median, prep.medians_); pd.testing.assert_series_equal(upper, prep.upper_)
        self.assertNotIn("rare", prep.kept_)

    def test_three_hidden_layer_nn_and_exploratory_selection(self):
        from abi_aki.modeling import BalancedMLP
        rng = np.random.default_rng(0)
        X = rng.normal(size=(200, 4)); y = (X[:, 0] + rng.normal(scale=.5, size=200) > 1).astype(int)
        model = BalancedMLP(hidden_layer_sizes=(8, 6, 4), max_iter=200).fit(X, y)
        self.assertEqual(len(model.model_.hidden_layer_sizes), 3)
        self.assertEqual(model.predict_proba(X).shape, (200, 2))
        with self.assertRaises(ValueError): BalancedMLP(hidden_layer_sizes=(8, 4)).fit(X, y)
        self.assertIn("mlp", load_config()["exploratory_models"])

    def test_inference_missing_schema_fails(self):
        frame = pd.DataFrame({"age": [1., 2., 3.]})
        prep = TabularPreprocessor().fit(frame)
        with self.assertRaises(ValueError): prep.transform(pd.DataFrame({"wrong": [1.]}))

    def test_acute_codes_only(self):
        self.assertIn("tbi", abi_types("S06.5X0A", 10))
        self.assertFalse(abi_types("S06.5X0S", 10))
        self.assertFalse(abi_types("I62.02", 10))
        self.assertFalse(abi_types("434.90", 9))
        self.assertIn("ischemic_stroke", abi_types("434.91", 9))
        self.assertFalse(abi_types("I69.3", 10))
        self.assertEqual(abi_types("85300", 9), {"tbi"})

    def test_audit_detects_partial_download(self):
        with tempfile.TemporaryDirectory() as temp:
            make_demo(temp, n=2)
            self.assertTrue(inspect_dataset(temp)["ready"])
            path = Path(temp) / "hosp/diagnoses_icd.csv.gz"
            path.write_bytes(path.read_bytes()[:20])
            status = inspect_dataset(temp)
            self.assertFalse(status["ready"])
            self.assertEqual(status["files"]["hosp/diagnoses_icd.csv.gz"]["status"], "incomplete_or_checksum_mismatch")


if __name__ == "__main__":
    unittest.main()
