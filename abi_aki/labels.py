"""Incident KDIGO-compatible labels, with explicit unknown/censored states.

Protocol (feature_schema_version 4, 2026-11-24):
- Urine volume is assigned to the interval since the preceding chart record;
  the first record only anchors the series. Intervals longer than
  ``urine_max_gap_hours`` are treated as unobserved (never as zero output).
- Urine rates use ONE fixed weight per stay: the latest measurement within
  ``weight_lookback_days`` before ICU admission, else the earliest ICU
  measurement. At the hour-24 landmark only weights stored by hour 24 count.
- Early AKI (<= hour 24) is searched from the current hospital encounter
  start; older creatinine values serve only as comparison references.
- Outcome urine events must come from windows that lie entirely after the
  landmark, so physiology already present at hour 24 is not relabelled as
  a future event.
- ``baseline_requirement=observed_aki_only`` (default) excludes only AKI actually
  observed by hour 24; incomplete first-day data no longer excludes a patient
  (``baseline_confirmed`` records whether absence of AKI was demonstrable).
- With ``outcome_followup=icu_discharge`` alive ICU discharge without AKI is
  an observed negative; death without AKI is censored.
"""

import numpy as np
import pandas as pd


URINE_WINDOWS = (6, 12, 24)


def creatinine_stages(creatinine):
    """Past-only 48h absolute and 7d ratio comparisons; no admission-wide minimum."""
    if creatinine.empty:
        return pd.DataFrame(columns=["charttime", "stage", "assessable"])
    points = creatinine.groupby("charttime", as_index=False).value.max().sort_values("charttime")
    rows = []
    for point in points.itertuples():
        history = points.loc[(points.charttime < point.charttime) & (points.charttime >= point.charttime - pd.Timedelta(days=7))]
        recent = history.loc[history.charttime >= point.charttime - pd.Timedelta(hours=48)]
        minimum = history.value.min()
        rise = bool(not recent.empty and point.value >= recent.value.min() + 0.3 - 1e-9)
        ratio = point.value / minimum if pd.notna(minimum) and minimum > 0 else np.nan
        stage = 0
        if ratio >= 3 or (point.value >= 4 and (rise or ratio >= 1.5)):
            stage = 3
        elif ratio >= 2:
            stage = 2
        elif rise or ratio >= 1.5:
            stage = 1
        rows.append({"charttime": point.charttime, "stage": stage, "assessable": bool(len(history))})
    return pd.DataFrame(rows)


def urine_intervals(urine, intime, end, max_gap=None, first_record_policy="anchor_only"):
    """Return bounded intervals (left hour, right hour, net mL) with coverage."""
    if urine.empty:
        return []
    points = urine.groupby("charttime").value.agg(lambda x: x.sum() if x.notna().all() else np.nan).sort_index()
    if first_record_policy not in {"anchor_only", "from_icu_admission"}:
        raise ValueError("Unknown first urine record policy")
    previous = None if first_record_policy == "anchor_only" else 0.0
    intervals = []
    for time, volume in points.items():
        hour = (time - intime).total_seconds() / 3600
        if hour < 0:
            continue
        if hour > end:
            break
        if previous is None or hour == 0:
            previous = hour
            continue
        gap = hour - previous
        if (max_gap is None or gap <= max_gap + 1e-9) and pd.notna(volume) and volume >= 0:
            intervals.append((previous, hour, float(volume)))
        previous = hour
    return intervals


def covered_volume(intervals, start, end):
    covered, volume = 0.0, 0.0
    for left, right, amount in intervals:
        overlap = max(0.0, min(end, right) - max(start, left))
        if overlap:
            covered += overlap
            volume += amount * overlap / (right - left)
    return (volume if abs(covered - (end - start)) < 1e-7 else np.nan), covered


def available_urine(urine, intime, cutoff):
    """Keep invalid/late components as gaps instead of silently bridging them."""
    urine = urine.loc[(urine.charttime >= intime) & (urine.charttime <= cutoff)].copy()
    if len(urine):
        valid_time = urine.groupby("charttime").storetime.agg(lambda x: x.notna().all() and (x <= cutoff).all())
        urine.loc[~urine.charttime.isin(valid_time.index[valid_time]), "value"] = np.nan
    return urine


def select_weight(weights, intime, lookback_days, latest_time, stored_by=None):
    """One fixed weight: latest pre-ICU value in the lookback, else earliest ICU value."""
    weights = weights.loc[weights.value.notna() & (weights.charttime >= intime - pd.Timedelta(days=lookback_days))
                          & (weights.charttime <= latest_time)]
    if stored_by is not None:
        weights = weights.loc[weights.storetime.notna() & (weights.storetime <= stored_by)]
    pre = weights.loc[weights.charttime <= intime].sort_values("charttime")
    if len(pre):
        return float(pre.value.iloc[-1]), "pre_icu"
    if len(weights):
        return float(weights.sort_values("charttime").value.iloc[0]), "icu"
    return None, "missing"


def reference_weight(numeric, intime, lookback_days, latest_time, stored_by=None):
    selected = select_weight(numeric.loc[numeric.feature.eq("weight")], intime, lookback_days, latest_time, stored_by)
    if selected[0] is not None:
        return selected
    fallback = numeric.loc[numeric.feature.eq("fallback_lb")]
    if stored_by is not None:
        fallback = fallback.loc[fallback.storetime <= stored_by]
    fallback = fallback.sort_values(["charttime", "storetime", "value"], na_position="first").drop_duplicates("charttime", keep="last")
    value, source = select_weight(fallback, intime, lookback_days, latest_time)
    return value, "226531_" + source if value is not None else source


def history_start(stay, config):
    anchor = encounter_start(stay, config) if config.get("variant") == "updated_v1" else stay.intime
    return anchor - pd.Timedelta(days=7)


def encounter_start(stay, config):
    """Earliest time at which an AKI criterion counts as early AKI of this encounter."""
    if config["early_aki_scope"] == "lookback":
        return stay.intime - pd.Timedelta(days=7)
    times = [stay.intime]
    for field in ["admittime", "edregtime"]:
        value = pd.to_datetime(getattr(stay, field, pd.NaT), errors="coerce")
        if pd.notna(value):
            times.append(value)
    return min(times)


def urine_stages(intervals, weight, intime, end, retrospective=False, min_window_start=None):
    """KDIGO urine stages at hourly points and chart endpoints using one fixed weight (kg)."""
    columns = ["charttime", "stage", "assessable", "urine_rate_6h", "urine_rate_12h", "urine_rate_24h", "weight_kg", "uses_later_interval_endpoint"]
    rows = []
    times = sorted(set(range(6, int(np.floor(end)) + 1)) | {r for _, r, _ in intervals if r >= 6})
    for hour in times:
        time = intime + pd.Timedelta(hours=hour)
        if weight is None:
            rows.append({"charttime": time, "stage": 0, "assessable": False})
            continue
        # Future-ending volumes cannot establish diagnoses before their endpoint (real-time view).
        observed = intervals if retrospective else [interval for interval in intervals if interval[1] <= hour]
        volumes = {}
        for window in URINE_WINDOWS:
            start = hour - window
            too_early = start < -1e-9 or (min_window_start is not None and start < min_window_start - 1e-9)
            volumes[window] = np.nan if too_early else covered_volume(observed, start, hour)[0]
        rates = {window: volume / window / weight for window, volume in volumes.items()}
        stage = 0
        if rates[24] < 0.3 or volumes[12] == 0:
            stage = 3
        elif rates[12] < 0.5:
            stage = 2
        elif rates[6] < 0.5:
            stage = 1
        rows.append({"charttime": time, "stage": stage, "assessable": bool(pd.notna(rates[6])),
                     "urine_rate_6h": rates[6], "urine_rate_12h": rates[12], "urine_rate_24h": rates[24], "weight_kg": weight,
                     "uses_later_interval_endpoint": bool(retrospective and any(left < hour < right for left, right, _ in intervals))})
    return pd.DataFrame(rows, columns=columns)


def baseline_details(creat, scr, uo, intervals, weight, intime, cutoff, config, retrospective=False):
    """Can we establish 'no AKI by hour 24'? Explained separately from model features."""
    baseline_scr = scr.loc[(scr.charttime >= intime) & (scr.charttime <= cutoff) & scr.assessable]
    pre = creat.loc[creat.charttime < intime]
    observed = creat.loc[(creat.charttime >= intime) & (creat.charttime <= cutoff)]
    source = "pre_icu" if not pre.empty else "first_observation" if not observed.empty else "missing"
    has_reference = not pre.empty or (config["creatinine_reference_policy"] == "pre_icu_or_first_observation" and len(observed) > 0)
    times = baseline_scr.charttime.sort_values().tolist()
    fresh = bool(times and (cutoff - times[-1]).total_seconds() / 3600 <= config["creatinine_endpoint_freshness_hours"])
    boundaries = [intime] + times + [cutoff]
    max_gap = max((b - a).total_seconds() / 3600 for a, b in zip(boundaries, boundaries[1:]))
    scr_known = has_reference and bool(times) and fresh and max_gap <= config["creatinine_max_gap_hours"]
    obs = (cutoff - intime).total_seconds() / 3600
    observed_intervals = intervals if retrospective else [interval for interval in intervals if interval[1] <= obs]
    coverage = covered_volume(observed_intervals, 0, obs)[1]
    available_windows = uo.loc[(uo.charttime <= cutoff) & uo.assessable]
    if config["baseline_urine_policy"] == "one_complete_6h_window":
        uo_known = weight is not None and not available_windows.empty
    else:
        uo_known = (weight is not None and pd.notna(covered_volume(observed_intervals, 0, obs)[0])
                    and bool((uo.charttime.eq(cutoff) & uo.assessable).any()))
    reasons = []
    if not has_reference:
        reasons.append("missing_allowed_creatinine_reference")
    if not times:
        reasons.append("no_comparable_baseline_creatinine")
    elif not fresh:
        reasons.append("no_recent_creatinine_before_landmark")
    if times and max_gap > config["creatinine_max_gap_hours"]:
        reasons.append("baseline_creatinine_gap_exceeds_limit")
    if weight is None:
        reasons.append("missing_weight")
    elif not uo_known:
        reasons.append("no_complete_6h_urine_window_by_landmark")
    return {"creatinine_assessable": bool(scr_known), "urine_assessable": bool(uo_known),
            "creatinine_reference_source": source, "creatinine_observations": len(observed),
            "baseline_urine_coverage_hours": float(coverage), "baseline_urine_unobserved_hours": float(max(0, obs - coverage)),
            "baseline_assessable_6h_endpoints": len(available_windows),
            "baseline_first_assessable_urine_time": available_windows.charttime.min().isoformat() if len(available_windows) else None,
            "baseline_last_assessable_urine_time": available_windows.charttime.max().isoformat() if len(available_windows) else None,
            "reasons": reasons}


def landmark_assessment(stay, numeric, urine, rrt, config):
    """Eligibility using ONLY data available (charted AND stored) by hour 24; used for inference flags."""
    cutoff = stay.intime + pd.Timedelta(hours=config["observation_hours"])
    for field in ["outtime", "dischtime", "deathtime"]:
        time = getattr(stay, field, pd.NaT)
        if pd.notna(time) and time <= cutoff:
            return {"eligibility_status": "not_in_icu_at_prediction", "eligibility_reason_codes": "left_icu_or_died_at_or_before_landmark"}
    known = numeric.loc[(numeric.charttime <= cutoff) & numeric.storetime.notna() & (numeric.storetime <= cutoff)]
    creat = known.loc[known.feature.eq("creatinine") & (known.charttime >= history_start(stay, config))]
    stages = creatinine_stages(creat)
    weight, weight_source = reference_weight(known, stay.intime, config["weight_lookback_days"], cutoff)
    intervals = urine_intervals(available_urine(urine, stay.intime, cutoff), stay.intime,
                                config["observation_hours"], config["urine_max_gap_hours"], config["urine_first_record_policy"])
    uo = urine_stages(intervals, weight, stay.intime, config["observation_hours"])
    start = encounter_start(stay, config)
    known_rrt = rrt.loc[(rrt.charttime <= cutoff) & (rrt.charttime >= start) & rrt.storetime.notna() & (rrt.storetime <= cutoff)]
    detail = baseline_details(creat, stages, uo, intervals, weight, stay.intime, cutoff, config)
    early_reasons = []
    if (stages.stage.gt(0) & (stages.charttime >= start)).any():
        early_reasons.append("observed_early_creatinine_aki")
    if uo.stage.gt(0).any():
        early_reasons.append("observed_early_urine_aki")
    if len(known_rrt):
        early_reasons.append("observed_early_rrt")
    reasons = detail.pop("reasons")
    status = "preexisting_aki" if early_reasons else "eligible" if detail["creatinine_assessable"] and detail["urine_assessable"] else "unknown_baseline"
    detail.update(weight_kg=weight, weight_source=weight_source)
    return {"eligibility_status": status, "eligibility_reason_codes": ";".join(early_reasons or ([] if status == "eligible" else reasons)),
            **{f"at_prediction_{key}": value for key, value in detail.items()}}


def landmark_eligibility(stay, numeric, urine, rrt, config):
    return landmark_assessment(stay, numeric, urine, rrt, config)["eligibility_status"]


def outcome_observation(scr, uo, scr_baseline, cutoff, followup, followup_hours, config):
    """Reasons why 'no AKI detected' is NOT an adequately observed negative (empty list = adequate)."""
    post_scr = scr.loc[(scr.charttime > cutoff) & (scr.charttime <= followup) & scr.assessable]
    times = sorted(scr_baseline.charttime.tolist()[-1:] + post_scr.charttime.tolist())
    max_gap = max(((b - a).total_seconds() / 3600 for a, b in zip(times, times[1:])), default=np.inf)
    fresh = bool(times and (followup - times[-1]).total_seconds() / 3600 <= config["creatinine_endpoint_freshness_hours"])
    intime = cutoff - pd.Timedelta(hours=config["observation_hours"])
    ends = (pd.to_datetime(uo.charttime) - intime).dt.total_seconds() / 3600
    assessable = uo.assessable.astype(bool)
    missing_days = []
    for day in range(2, 8):
        first_end = (day - 1) * 24 + 6
        if first_end > followup_hours + 1e-9:
            break  # fewer than six follow-up hours on this ICU day: no window required
        last_end = min(day * 24, followup_hours)
        if not (ends.between(first_end, last_end) & assessable).any():
            missing_days.append(day)
    reasons = []
    if config["negative_urine_policy"] == "daily_complete_6h_window" and missing_days:
        reasons.append("insufficient_outcome_urine_windows")
    if post_scr.empty:
        reasons.append("no_comparable_outcome_creatinine")
    elif not fresh:
        reasons.append("no_recent_creatinine_before_followup_end")
    if not post_scr.empty and max_gap > config["creatinine_max_gap_hours"]:
        reasons.append("outcome_creatinine_gap_exceeds_limit")
    return reasons, missing_days


def label_stay_icu_any_time(stay, numeric, urine, rrt, config):
    """Comparator design (as in Gu et al. 2026): AKI at ANY time during the ICU stay, early AKI NOT excluded.

    Requires ICU stay > landmark (same features); no observation requirement for negatives, mirroring
    derived-table practice. Used only to quantify how much the landmark design changes performance.
    """
    cutoff = stay.intime + pd.Timedelta(hours=config["observation_hours"])
    followup = stay.outtime
    for field in ["dischtime", "deathtime"]:
        time = getattr(stay, field, pd.NaT)
        if pd.notna(time):
            followup = min(followup, time)
    followup_hours = (followup - stay.intime).total_seconds() / 3600
    numeric = numeric.loc[numeric.charttime <= followup]
    creat = numeric.loc[numeric.feature.eq("creatinine") & (numeric.charttime >= history_start(stay, config))]
    scr = creatinine_stages(creat)
    weight, weight_source = reference_weight(numeric, stay.intime, config["weight_lookback_days"], followup)
    intervals = urine_intervals(urine, stay.intime, followup_hours, config["urine_max_gap_hours"], config["urine_first_record_policy"])
    uo = urine_stages(intervals, weight, stay.intime, followup_hours, retrospective=True)
    use_uo = config["aki_criteria"] == "creatinine_and_urine"
    min_stage = config["outcome_min_stage"]
    events = {"creatinine": scr.loc[scr.stage.ge(min_stage) & (scr.charttime >= stay.intime), "charttime"],
              "urine": uo.loc[uo.stage.ge(min_stage), "charttime"] if use_uo else pd.Series(dtype="datetime64[ns]"),
              "rrt": rrt.loc[(rrt.charttime >= stay.intime) & (rrt.charttime <= followup), "charttime"]}
    present = {name: times.min() for name, times in events.items() if len(times)}
    first = min(present.values(), default=pd.NaT)
    result = {"stay_id": int(stay.stay_id), "aki_label": None, "label_status": "censored_before_prediction",
              "first_aki_time": first.isoformat() if pd.notna(first) else None,
              "first_aki_hour": float((first - stay.intime).total_seconds() / 3600) if pd.notna(first) else None,
              "first_aki_source": min(present, key=present.get) if present else None,
              "aki_by_landmark": bool(pd.notna(first) and first <= cutoff), "baseline_confirmed": None,
              "weight_kg": weight, "weight_source": weight_source, "followup_hours": float(followup_hours),
              "followup_end": "death" if pd.notna(getattr(stay, "deathtime", pd.NaT)) and stay.deathtime <= followup else "icu_or_hospital_discharge",
              "label_reason_codes": "left_icu_or_died_at_or_before_landmark"}
    if followup > cutoff:
        positive = pd.notna(first)
        result.update(aki_label=int(positive), label_status="positive" if positive else "negative",
                      label_reason_codes="aki_any_time_in_icu" if positive else "no_observed_aki_in_icu")
    return result


def label_stay(stay, numeric, urine, rrt, config):
    if config["outcome_design"] == "icu_any_time":
        return label_stay_icu_any_time(stay, numeric, urine, rrt, config)
    obs, horizon = config["observation_hours"], config["outcome_end_hours"]
    cutoff = stay.intime + pd.Timedelta(hours=obs)
    end = stay.intime + pd.Timedelta(hours=horizon)
    followup = min(stay.outtime, end)
    for field in ["dischtime", "deathtime"]:
        time = getattr(stay, field, pd.NaT)
        if pd.notna(time):
            followup = min(followup, time)
    death = getattr(stay, "deathtime", pd.NaT)
    died_in_followup = bool(pd.notna(death) and death <= followup)
    followup_hours = (followup - stay.intime).total_seconds() / 3600
    numeric = numeric.loc[numeric.charttime <= followup]
    creat = numeric.loc[numeric.feature.eq("creatinine") & (numeric.charttime >= history_start(stay, config))]
    scr = creatinine_stages(creat)
    # Retrospective labels: one fixed weight known any time through the 7-day horizon.
    weight, weight_source = reference_weight(numeric, stay.intime, config["weight_lookback_days"], end)
    intervals = urine_intervals(urine, stay.intime, followup_hours, config["urine_max_gap_hours"], config["urine_first_record_policy"])
    retrospective = config["urine_label_timing"] == "retrospective_uniform"
    uo = urine_stages(intervals, weight, stay.intime, followup_hours, retrospective=retrospective)
    after = config["uo_outcome_window"] == "after_landmark"
    uo_outcome = urine_stages(intervals, weight, stay.intime, followup_hours, retrospective=retrospective,
                              min_window_start=obs if after else None)
    start = encounter_start(stay, config)
    rrt = rrt.loc[(rrt.charttime <= followup) & (rrt.charttime >= start)]
    use_uo = config["aki_criteria"] == "creatinine_and_urine"
    min_stage = config["outcome_min_stage"]  # early exclusion always uses any stage (same base cohort)
    no_times = pd.Series(dtype="datetime64[ns]")
    early = pd.concat([scr.loc[scr.stage.gt(0) & (scr.charttime >= start) & (scr.charttime <= cutoff), "charttime"],
                       uo.loc[uo.stage.gt(0) & (uo.charttime <= cutoff), "charttime"] if use_uo else no_times,
                       rrt.loc[rrt.charttime <= cutoff, "charttime"]])
    in_window = lambda t: (t > cutoff) & (t <= end)
    outcome_scr = scr.loc[scr.stage.ge(min_stage) & in_window(scr.charttime), "charttime"]
    outcome_uo = uo_outcome.loc[uo_outcome.stage.ge(min_stage) & in_window(uo_outcome.charttime), "charttime"] if use_uo else no_times
    outcome_rrt = rrt.loc[in_window(rrt.charttime), "charttime"]
    first = min([s.min() for s in [outcome_scr, outcome_uo, outcome_rrt] if len(s)], default=pd.NaT)
    first_source = ("creatinine" if len(outcome_scr) and outcome_scr.min() == first else
                    "urine" if len(outcome_uo) and outcome_uo.min() == first else "rrt" if pd.notna(first) else None)
    evolving = use_uo and bool((uo.stage.ge(min_stage) & in_window(uo.charttime)).any())
    scr_baseline = scr.loc[(scr.charttime >= stay.intime) & (scr.charttime <= cutoff) & scr.assessable]
    detail = baseline_details(creat, scr, uo, intervals, weight, stay.intime, cutoff, config, retrospective=retrospective)
    baseline_known = detail["creatinine_assessable"] and (detail["urine_assessable"] or not use_uo)
    observation_reasons, missing_days = outcome_observation(scr, uo, scr_baseline, cutoff, followup, followup_hours, config)
    if not use_uo:
        observation_reasons = [r for r in observation_reasons if r != "insufficient_outcome_urine_windows"]
    first_uo_row = uo_outcome.loc[uo_outcome.charttime.eq(first) & uo_outcome.stage.gt(0)]
    result = {
        "stay_id": int(stay.stay_id), "aki_label": None, "label_status": "unknown_baseline",
        "first_aki_time": first.isoformat() if pd.notna(first) else None,
        "first_aki_hour": float((first - stay.intime).total_seconds() / 3600) if pd.notna(first) else None,
        "first_aki_source": first_source,
        "rrt_within_outcome": bool(len(outcome_rrt)),
        "baseline_creatinine_assessable": detail["creatinine_assessable"],
        "baseline_urine_assessable": detail["urine_assessable"],
        "baseline_confirmed": bool(baseline_known),
        "early_scr": bool((scr.stage.gt(0) & scr.charttime.between(start, cutoff)).any()),
        "weight_kg": weight, "weight_source": weight_source,
        "urine_coverage_hours": covered_volume(intervals, 0, followup_hours)[1],
        "followup_hours": float(followup_hours),
        "followup_end": ("death" if died_in_followup else "day7" if followup >= end else "icu_or_hospital_discharge"),
        "max_aki_stage": int(max([0, 3 if len(rrt) else 0] + scr.loc[scr.charttime >= start, "stage"].tolist() + uo.stage.tolist())),
        "baseline_creatinine_reference_source": detail["creatinine_reference_source"],
        "baseline_urine_coverage_hours": detail["baseline_urine_coverage_hours"],
        "baseline_urine_unobserved_hours": detail["baseline_urine_unobserved_hours"],
        "baseline_assessable_6h_endpoints": detail["baseline_assessable_6h_endpoints"],
        "baseline_reason_codes": ";".join(detail["reasons"]),
        "outcome_missing_urine_days": ";".join(map(str, missing_days)),
        "first_aki_from_retrospective_urine": bool(len(first_uo_row) and first_uo_row.uses_later_interval_endpoint.any()),
        "label_reason_codes": "",
    }
    if followup <= cutoff:
        result.update(label_status="censored_before_prediction", label_reason_codes="left_icu_or_died_at_or_before_landmark")
    elif len(early):
        result.update(label_status="excluded_preexisting_aki", label_reason_codes="aki_at_or_before_landmark")
    elif not baseline_known and config["baseline_requirement"] == "confirmed":
        result["label_reason_codes"] = ";".join(detail["reasons"])
    elif pd.notna(first):
        result.update(aki_label=1, label_status="positive", label_reason_codes="incident_aki_in_outcome_window")
    elif evolving:
        result.update(label_status="excluded_evolving_at_landmark", label_reason_codes="urine_aki_window_spans_landmark")
    elif followup < end and (died_in_followup or config["outcome_followup"] == "full_horizon"):
        reason = "died_before_day7_without_observed_aki" if died_in_followup else "left_icu_before_day7_without_observed_aki"
        result.update(label_status="censored_before_horizon", label_reason_codes=reason)
    elif observation_reasons:
        result.update(label_status="unknown_outcome", label_reason_codes=";".join(observation_reasons))
    else:
        result.update(aki_label=0, label_status="negative", label_reason_codes="no_detected_aki_with_required_followup")
    return result


def build_labels(cohort, events, config):
    grouped = {name: {key: part for key, part in events[name].groupby("stay_id")} for name in ["numeric", "urine", "rrt"]}
    rows = []
    for stay in cohort.itertuples():
        args = [grouped[name].get(stay.stay_id, events[name].iloc[:0]) for name in ["numeric", "urine", "rrt"]]
        rows.append(label_stay(stay, *args, config))
    return pd.DataFrame(rows)
