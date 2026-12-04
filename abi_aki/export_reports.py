"""Aggregate-only reports. Rebuild from saved candidate tables without clinical recomputation."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .data_audit import write_json
from .exports import IDS, check, digest
from .export_run import final_table
from .features import NUMERIC_CONCEPTS, STATS

IMPLEMENTATION_NOTES = Path(__file__).resolve().parents[1] / "docs" / "EXPORT_PREPROCESSING.md"

STEPS = [
    ("censored_before_prediction", "Left ICU or died by hour 24"),
    ("excluded_preexisting_aki", "AKI by hour 24"),
    ("unknown_baseline", "Unconfirmed baseline exclusion (inactive)"),
    ("excluded_evolving_at_landmark", "Urine window crosses hour 24"),
    ("censored_before_horizon", "Death before day 7 without observed AKI"),
    ("unknown_outcome", "Insufficient evidence for a negative"),
    ("prospective", "Known early AKI or exit at prediction"),
]


def read(p):
    return json.loads(p.read_text())


def table(d):
    d = d.fillna("—").astype(str)
    row = lambda xs: "| " + " | ".join(str(x).replace("|", "/").replace("\n", " ") for x in xs) + " |"
    return "\n".join([row(d.columns), row(["---"] * len(d.columns)), *[row(x) for x in d.values]])


def counts(s, name):
    return table(s.fillna("unknown").value_counts().rename_axis(name).reset_index(name="Patients"))


def stats(s):
    return " / ".join(f"{x:.1f}" for x in s.quantile([0.25, 0.5, 0.75]))


def bars(p, title, labels, values, xlabel, color="#14796e"):
    os.environ.setdefault("MPLCONFIGDIR", str(p.resolve().parents[2] / ".mpl"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 1.8 + 0.43 * len(labels)), layout="constrained")
    bars = ax.barh(range(len(labels)), values, color=color, height=0.62)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.bar_label(bars, labels=[f"{n:,}" for n in values], padding=5)
    ax.set_xlim(0, max(values + [1]) * 1.18)
    ax.set_title(title, loc="left", weight="bold", pad=14, color="#173652")
    ax.set_xlabel(xlabel)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", alpha=0.14)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=150)
    plt.close(fig)


def load(out):
    m = out / "metadata"
    c, f, y, d = [
        pd.read_csv(out / "intermediate" / (k + ".csv"))
        for k in ["cohort", "features", "labels", "diagnostics"]
    ]
    final, ready = final_table(c, f, y, read(m / "config.json"))
    pd.testing.assert_frame_equal(final, pd.read_csv(out / "preprocessed_data.csv"), check_dtype=False)
    check(ready == read(m / "training_readiness.json"), "Readiness mismatch")
    x = (
        f.merge(y, on=IDS, validate="one_to_one")
        .merge(d, on="stay_id", validate="one_to_one")
        .set_index("stay_id")
        .sort_index()
    )
    check(len(x) == len(c) and x.index.is_unique, "Incomplete diagnostics")
    x["retained"] = x.index.isin(final.stay_id)
    return x


def availability(x, cols, scope):
    z = x[cols]
    a = pd.DataFrame(dict(observed=z.count(), missing=z.isna().sum(), missing_fraction=z.isna().mean()))
    a["scope"] = scope
    a["patients"] = len(x)
    a["above_20_percent"] = a.missing_fraction.gt(0.2)
    a["concept"] = a.index.str.replace("_(mean|min|max|last|std|slope)$", "", regex=True)
    a["distinct"] = z.nunique()
    for k in ["gender", "race"]:
        a.loc[k, "categories"] = json.dumps(z[k].value_counts().to_dict())
    return a.join(z.describe().T.drop(columns="count")).rename_axis("feature").reset_index()


def flow(x):
    n = len(x)
    rows = [
        dict(step="Candidate index stays", excluded=0, remaining=n, remaining_pct=100.0, excluded_pct=0.0)
    ]
    for status, label in STEPS:
        lost = int(
            (
                x.label_status.eq(status) if status != "prospective" else (x.aki_label.notna() & ~x.retained)
            ).sum()
        )
        n -= lost
        rows.append(
            dict(
                step=label,
                excluded=lost,
                remaining=n,
                remaining_pct=round(100 * n / len(x), 2),
                excluded_pct=round(100 * lost / len(x), 2),
            )
        )
    check(n == x.retained.sum(), "Flow mismatch")
    return rows


def individual(out):
    m, r = out / "metadata", out / "reports"
    implementation_link = os.path.relpath(IMPLEMENTATION_NOTES, r.resolve())
    x = load(out)
    v = read(m / "config.json")["variant"]
    cols = read(m / "feature_groups.json")["advanced"]
    manifest, env, ready = [
        read(m / (k + ".json")) for k in ["export_manifest", "execution", "training_readiness"]
    ]
    t = x[x.retained]
    pos = t[t.aki_label.eq(1)]
    steps = flow(x)
    info = dict(steps=steps, **ready, consistency_check=True, aki_prevalence=t.aki_label.mean())
    for k in ["cohort_flow", "flowchart"]:
        write_json(m / (k + ".json"), info)
    bars(
        r / "figures/flow.png",
        "Who remains after each exclusion?",
        [a["step"] for a in steps],
        [a["remaining"] for a in steps],
        "Patients remaining",
    )
    flowtext = f"""Both checks must pass. The first six exclusions use the retrospective status in protocol order. The last removes otherwise labeled patients who could not be scored at hour 24. Percentages use all {len(x):,} candidates.

![Patients remaining](figures/flow.png)

{table(pd.DataFrame(steps))}

### Retrospective outcomes

{counts(x.label_status, "Status")}

### What was known at hour 24

{counts(x.eligibility_status, "Prospective status")}

An uncertain baseline is allowed under the observed-AKI policy. Of the {x.aki_label.notna().sum():,} patients with binary retrospective labels, {steps[-1]["excluded"]:,} fail the prospective check. The retained group includes {t.eligibility_status.eq("unknown_baseline").sum():,} with an uncertain prospective baseline. Retrospective baseline confirmation is missing in {(~t.baseline_confirmed).sum():,} retained patients."""
    a = pd.concat([availability(frame, cols, s) for frame, s in [(x, "candidates"), (t, "retained")]])
    a.to_csv(r / "feature_availability.csv", index=False)
    concept_ranges = (
        a.groupby(["concept", "scope"]).missing_fraction
        .agg(lambda values: f"{values.min():.1%} to {values.max():.1%}")
        .unstack("scope")
        .rename(columns={"candidates": "Candidates", "retained": "Retained"})
        .rename_axis("Concept")
        .reset_index()
    )
    b = a[a.scope.eq("retained")]
    x[cols].isna().mean().rename("missing_fraction").to_csv(out / "availability.csv")
    bins = ["0%", ">0–20%", ">20–40%", ">40–60%", ">60–80%", ">80–100%"]
    dist = pd.cut(b.missing_fraction, [-1, 0, 0.2, 0.4, 0.6, 0.8, 1], labels=bins).value_counts(sort=False)
    bars(
        r / "figures/missing.png",
        "Missing values among retained patients",
        bins,
        dist.tolist(),
        "Number of predictors",
        "#466695",
    )
    unknown = x[x.label_status.eq("unknown_outcome")].label_reason_codes.str.split(";").explode()
    raw = pd.DataFrame(
        [
            dict(
                source=k,
                rows=j["rows"],
                repeated=j["duplicate_rows"],
                original=j.get("original", {}).get("rows", "same"),
            )
            for k, j in manifest["files"].items()
        ]
    )
    metrics = []
    for scope, z in [("Candidates", x), ("Retained", t)]:
        metrics.append(
            dict(
                group=scope,
                patients=len(z),
                strict_weight=z.admission_weight_kg.count(),
                retrospective_weight=z.weight_kg.count(),
                urine_assessable=int(z.baseline_urine_assessable.sum()),
                ventilation=f"{z.ventilation_documented.sum():,} ({z.ventilation_documented.mean():.1%})",
            )
        )
    sources = (
        pd.concat(
            [
                x.admission_weight_source.value_counts(),
                x.weight_source.value_counts(),
                t.admission_weight_source.value_counts(),
                t.weight_source.value_counts(),
            ],
            axis=1,
        )
        .fillna(0)
        .astype(int)
    )
    sources.columns = ["All strict", "All retrospective", "Retained strict", "Retained retrospective"]
    origins = pd.crosstab(x.strict_origin, x.retrospective_origin)
    replay = []
    for scope, z in [("Candidates", x), ("Retained", t)]:
        replay.append(
            dict(
                group=scope,
                unavailable_rows=int(z.unavailable_urine_rows.sum()),
                affected_patients=int(z.filter(regex="^replay_changed_urine").any(axis=1).sum()),
                volume_changed=int(z.replay_changed_urine_ml.sum()),
                coverage_changed=int(z.replay_changed_urine_covered_hours.sum()),
                eligibility_changed=int(z.replay_changed_eligibility_status.sum()),
            )
        )
    tests = out.parent / "tests.txt"
    testline = (
        tests.read_text().strip().splitlines()[-1] if tests.exists() else "No local test record supplied"
    )
    command_note = (
        "The reproduction command uses the current folder layout. The original execution predates that move."
        if env.get("command_paths_updated_after_execution")
        else "This command was recorded at execution."
    )
    inputs = (
        "The reference uses procedure evidence, original weight sources and ICU-relative history."
        if v == "original"
        else "The custom rules add timely chart ventilation, fallback pounds and encounter-relative creatinine history. See the comparison for attribution."
    )
    ventilation_rule = "A qualifying invasive ventilation procedure overlaps the first 24 hours and was stored by hour 24."
    if v == "updated_v1":
        ventilation_rule += " Timely chart evidence from the approved device and mode categories can also qualify."
    parity_path = out.parent / "original/metadata/reference_parity.json"
    parity_note = "The independent reference comparison is pending."
    if parity_path.exists():
        parity = read(parity_path)
        if all(not parity[k]["differences"] for k in ["features", "labels"]):
            parity_note = (
                f"The pinned reference code reproduced all {parity['features']['columns']} shared feature and eligibility fields "
                f"and {parity['labels']['columns']} shared label fields across {len(x):,} candidates after export timestamp normalization. "
                "Numeric comparisons used absolute and relative tolerances of 1e-12. "
                "[Reference check](../../original/metadata/reference_parity.json)"
            )
        else:
            parity_note = (
                "The independent reference check found discrepancies. Review the parity file before use."
            )
    (r / "summary.md").write_text(f"""# ABI and incident AKI · {v}

MIMIC-IV 3.1 yielded **{len(t):,} retained patients** from {len(x):,} candidates. **{len(pos):,} developed AKI ({len(pos) / len(t):.2%})** and {len(t) - len(pos):,} met the observed-negative criteria. {inputs}

[Final CSV](../preprocessed_data.csv) · [Feature inventory](feature_availability.csv) · [Comparison](../../comparison/summary.md)

> **Review the urine timing limitation.** Hiding unavailable records changed volume or coverage for {replay[1]["affected_patients"]} retained patients. Both variants preserve the reference rule. See the replay below.

## How patients entered the dataset

{flowtext}

## What the outcomes mean

The target covers (24, 168] ICU hours, ending earlier at ICU exit, hospital discharge or death. In retained positives, onset hour quartiles (25th / median / 75th) were **{stats(pos.first_aki_hour)}**. Simultaneous first criteria use creatinine, then urine, then RRT. Maximum stage reflects the reference code’s full encounter assessment, including crossing urine windows.

{table(pos.first_aki_source.value_counts().reindex(["creatinine", "urine", "rrt"], fill_value=0).rename_axis("First criterion").reset_index(name="Patients"))}

{counts(pos.max_aki_stage, "Maximum stage in positives")}

Retained follow-up hours from ICU admission had quartiles **{stats(t.followup_hours)}**.

{counts(t.followup_end, "Follow-up ended at")}

### Why an undetected event can remain unknown

A negative needs comparable post-landmark creatinine, gaps at most 36 hours, a final observation within 24 hours of follow-up end and a covered six-hour urine window on each applicable ICU day. A final day shorter than six hours is exempt. These reasons overlap among {x.label_status.eq("unknown_outcome").sum():,} unknown outcomes.

{counts(unknown, "Reason")}

## How the predictors were engineered

Each retained ICU stay has **{len(cols)} predictors**. These include nine baseline columns, {len(NUMERIC_CONCEPTS) * len(STATS)} numeric time-series summaries and seven other first-day features. The [predictor list](../metadata/feature_groups.json) defines the columns, and the [item mapping](../metadata/item_mapping.json) records the source concepts.

### Numeric time series

For each stay, we grouped numeric chart and lab records into **{len(NUMERIC_CONCEPTS)} clinical concepts**. Examples include heart rate, systolic and diastolic pressure, temperature, creatinine and the three GCS components. We standardized supported units where required and applied prespecified validity limits where defined. Readings had to be charted from ICU admission through hour 24, inclusive, with a recorded storage time at or before hour 24. Each concept produces six columns from its eligible readings.

| Suffix | Calculation |
| --- | --- |
| `_mean` | Arithmetic mean across readings. Each reading has equal weight. |
| `_min` and `_max` | Lowest and highest eligible readings. |
| `_last` | Latest eligible reading by chart time, ordered by storage time within a chart-time tie. |
| `_std` | Population standard deviation. A single eligible reading yields zero. |
| `_slope` | Least-squares change per hour from ICU admission. Requires at least two distinct chart times. |

For example, heart rates of 80, 100 and 90 bpm at hours 2, 6 and 10 produce a mean of 90, a minimum of 80, a maximum of 100, a last value of 90, a standard deviation of 8.16 bpm and a slope of 1.25 bpm per hour. A concept with zero eligible readings has six missing summaries.

### Baseline and other first-day predictors

| Predictors | Construction |
| --- | --- |
| Age, sex, recorded race, four comorbidity-history flags and prior-admission flag | Use the values already derived in the index-stay cohort. |
| `admission_weight_kg` | Use the latest valid weight in the 14-day lookback, otherwise the first valid ICU weight available by hour 24. updated_v1 adds the pound-weight fallback when the original sources yield no valid weight. |
| `urine_ml` and `urine_covered_hours` | Reconstruct intervals up to six hours long. Sum valid net urine output after subtracting irrigation, and record how many hours those intervals cover. See the timing caveat below. |
| `fluid_completed_ml` | Sum documented mL from qualifying administrations started and completed by hour 24, with timely storage. |
| `vasopressor_use`, `mannitol_use` and `hypertonic_saline_use` | Record documented use if a qualifying positive administration started in the first 24 hours and was stored by hour 24. |
| `ventilation_documented` | {ventilation_rule} |

The additional historical creatinine in updated_v1 is used in AKI assessment. Both variants use the first-day window for the six creatinine predictor summaries. Both also use the original weight series for the six dynamic weight summaries.

The clinical feature list was specified before preprocessing. All approved columns were kept. The 20% missingness rule and other data-dependent transformations are reserved for training folds after splitting.

## What was available to the predictor

Counts below use each row’s population. Urine assessability refers to retrospective baseline coverage with weight. Strict first-day urine coverage among retained patients had quartiles **{stats(t.urine_covered_hours)} hours**. A ventilation zero means no qualifying documentation.

{table(pd.DataFrame(metrics))}

The fixed reference uses the latest pre-ICU weight, otherwise the earliest ICU weight. Strict selection requires timely storage. Retrospective selection can use later evidence through follow-up. OMR dates count at midnight. Both variants omit the 30 ambiguous OMR entries.

{table(sources.rename_axis("Weight source").reset_index())}

The table below traces strict sources (rows) to retrospective sources (columns) across all candidates.

{table(origins.rename_axis("Strict source").reset_index())}

![Missingness](figures/missing.png)

Among retained patients, **{b.above_20_percent.sum()}** predictors exceed 20% missingness and **{b.observed.eq(0).sum()}** are entirely absent ({", ".join(b.loc[b.observed.eq(0), "feature"])}). The [feature availability CSV](feature_availability.csv) is an aggregate inventory with observed and missing counts and descriptive statistics for each predictor, for candidates and retained patients.

{table(b.nlargest(6, "missing_fraction")[["feature", "observed", "missing_fraction"]].round(4))}

<details>
<summary>Missingness by clinical concept</summary>

Ranges show the lowest and highest missingness among the columns for each concept.

{table(concept_ranges)}

</details>

## Reproduction and integrity

The seven local exports passed key, timing, mapping and count checks. All three reconstructed subsets matched the older exports by row fingerprints with multiplicity. Repeated projected rows below were preserved at ingestion. The original numeric and RRT deduplication rules still apply. SQL was inspected locally and was not run in BigQuery.

**Two export details matter for replication.** The expanded chart file orders some equal chart and storage times differently. This changed last values for diastolic pressure (100 candidates), height (31), mean pressure (101), systolic pressure (91) and temperature (1) in the initial comparison. Both runs now use the verified older chart order for shared observations. Also, default single-format parsing discarded 452 valid fractional-second procedure storage times and changed 62 ventilation flags. Both readers now parse mixed timestamp precision before applying the unchanged clinical cutoffs. See the [implementation notes]({implementation_link}).

{table(raw)}

{parity_note}

Base revision `{manifest["git"]}` plus local changes. [Execution record](../metadata/execution.json) includes source hashes and dependency versions. Python {env["python"]}. [Manifest](../metadata/export_manifest.json) includes paths, SHA-256 values, schemas, units and dictionary provenance.

{command_note}

```sh
{env["command"]}
```

Selected synthetic checks — {testline}. The final CSV was read back and checked against the one-to-one join, binary targets and exact supervised membership. The three identifiers are linkage fields. Only the advanced list in [feature groups](../metadata/feature_groups.json) defines predictors. All candidate-level reasons remain in [intermediate tables](../intermediate/).

### Timing limitation that needs review

Timing checks cover chart and storage cutoffs. One inherited caveat matters for deployment. A late urine component invalidates its whole timestamp and leaves a gap boundary. Its volume is hidden, but its existence can affect coverage. Static history also depends on the supplied cohort extraction. These retrospective exports cannot prove live availability.

We replayed hour 24 after physically hiding unavailable first-day urine rows. Counts show how often the reference result changed. This diagnostic can bridge gaps or omit a late irrigation component, so it is not a proposed replacement. Neither primary dataset was changed.

{table(pd.DataFrame(replay))}

**Ready for manual review, with a timing limitation.** The minimum class-count check passed. Missing values remain intact. No split, learned transformation or model was produced.
""")
    for p in [
        r / "summary.md",
        r / "feature_availability.csv",
        r / "figures/flow.png",
        r / "figures/missing.png",
        out / "preprocessed_data.csv",
        out / "intermediate/eligibility.csv",
    ]:
        check(p.stat().st_size > 0, "Missing output")
    status = dict(
        status="prepared_with_timing_caveat",
        strict_availability_verified=False,
        training_ready=True,
        real_training_completed=False,
        final_sha256=digest(out / "preprocessed_data.csv"),
        report_source_sha256=digest(Path(__file__)),
    )
    write_json(m / "status.json", status)


def transition(a, b, field, contrast):
    return (
        pd.DataFrame(
            dict(before=a[field].fillna("(none)").astype(str), after=b[field].fillna("(none)").astype(str))
        )
        .groupby(["before", "after"])
        .size()
        .reset_index(name="patients")
        .assign(field=field, contrast=contrast)
    )


def compare(root):
    out = root / "comparison"
    out.mkdir(exist_ok=True)
    implementation_link = os.path.relpath(IMPLEMENTATION_NOTES, out.resolve())
    left, right = root / "original", root / "updated_v1"
    for p in [left, right]:
        check(
            read(p / "metadata/status.json")["status"] == "prepared_with_timing_caveat", "Incomplete variant"
        )
    a, b = map(load, [left, right])
    pd.testing.assert_frame_equal(a[["subject_id", "hadm_id"]], b[["subject_id", "hadm_id"]])
    check(
        read(left / "metadata/export_manifest.json") == read(right / "metadata/export_manifest.json"),
        "Different inputs",
    )
    groups = read(left / "metadata/feature_groups.json")
    check(groups == read(right / "metadata/feature_groups.json"), "Different schemas")
    cols = groups["advanced"]
    fixed = [k for k in cols if k not in ["ventilation_documented", "admission_weight_kg"]]
    pd.testing.assert_frame_equal(a[fixed], b[fixed], check_exact=True)
    for k in ["admission_weight_kg", "weight_kg"]:
        pd.testing.assert_series_equal(a[k].dropna(), b.loc[a[k].notna(), k], check_exact=True)
    check(
        a.ventilation_documented.eq(a.procedure_positive).all()
        and b.ventilation_documented.eq(b[["procedure_positive", "chart_positive"]].max(axis=1)).all(),
        "Ventilation union",
    )
    common = a.retained & b.retained
    gained = int((~a.retained & b.retained).sum())
    lost = int((a.retained & ~b.retained).sum())
    w = b.copy()
    counter = pd.read_csv(right / "intermediate/without_extended_history_changed_inputs.csv").set_index(
        "stay_id"
    )
    check(set(counter.index) == set(b.index[b.extra_creatinine.gt(0)]), "History counterfactual coverage")
    w.loc[counter.index, counter.columns] = counter
    w["retained"] = w.label_status.isin(["positive", "negative"]) & w.eligibility_status.isin(
        ["eligible", "unknown_baseline"]
    )
    fields = [
        "label_status",
        "eligibility_status",
        "label_reason_codes",
        "eligibility_reason_codes",
        "retained",
    ]
    contrasts = [("combined", a, b), ("weight only", a, w), ("history after weight", w, b)]
    changes = pd.concat(
        [transition(l, h, k, name) for name, l, h in contrasts for k in fields], ignore_index=True
    )
    changes.to_csv(out / "label_transitions.csv", index=False)
    effects = []
    for name, l, h in contrasts:
        effects.append(
            dict(
                change=name,
                labels_changed=int(l.label_status.ne(h.label_status).sum()),
                eligibility_changed=int(l.eligibility_status.ne(h.eligibility_status).sum()),
                entered=int((~l.retained & h.retained).sum()),
                left=int((l.retained & ~h.retained).sum()),
            )
        )
    pd.DataFrame(effects).to_csv(out / "effects.csv", index=False)
    summary = []
    missing = []
    flows = []
    vent = []
    for v, z in [("original", a), ("updated_v1", b)]:
        t = z[z.retained]
        row = dict(
            variant=v,
            retained=len(t),
            positive=int(t.aki_label.sum()),
            negative=int(t.aki_label.eq(0).sum()),
            prevalence=f"{t.aki_label.mean():.2%}",
            retention=f"{len(t) / len(z):.2%}",
        )
        summary.append(row)
        flows.append(pd.DataFrame(flow(z)).assign(**row))
        for scope, s in [("candidates", z), ("retained", t), ("common", z[common])]:
            missing.append(availability(s, cols, scope).assign(variant=v))
            vent.append(
                dict(
                    variant=v,
                    scope=scope,
                    n=len(s),
                    flagged=int(s.ventilation_documented.sum()),
                    prevalence=f"{s.ventilation_documented.mean():.2%}",
                )
            )
    pd.concat(flows).to_csv(out / "cohort_comparison.csv", index=False)
    pd.concat(missing).to_csv(out / "feature_missingness.csv", index=False)
    pd.DataFrame(vent).to_csv(out / "ventilation_prevalence.csv", index=False)
    proc = b.procedure_positive.astype(bool)
    chart = b.chart_positive.astype(bool)
    retro = b.retro_hours.notna()
    sources = np.select(
        [proc & chart, proc, chart], ["Both", "Procedure only", "Chart only"], default="Neither"
    )
    duration = (
        pd.cut(b.retro_hours, [-np.inf, 24, 72, np.inf], labels=["≤24 h", "24–72 h", ">72 h"])
        .astype(object)
        .fillna("No overlap")
    )
    detail = pd.crosstab(
        pd.Series(sources, index=b.index, name="Strict evidence"), duration.rename("Longest procedure")
    )
    detail = detail.reindex(columns=["≤24 h", "24–72 h", ">72 h", "No overlap"], fill_value=0)
    detail["Total"] = detail.sum(axis=1)
    detail.to_csv(out / "ventilation_evidence.csv")
    bars(
        out / "figures/evidence.png",
        "Timely ventilation evidence across all candidates",
        list(detail.index),
        detail.Total.tolist(),
        "Patients",
    )
    changed = changes[(changes.before != changes.after)]

    def moved(field, contrast="combined"):
        return table(
            changed[(changed.field == field) & (changed.contrast == contrast)][
                ["before", "after", "patients"]
            ]
        )

    def matrix(field):
        return table(pd.crosstab(a[field].rename("Original ↓"), b[field]).reset_index())

    audit = read(right / "metadata/weight_audit.json")
    new_early = int((~a.early_scr & b.early_scr).sum())
    early = lambda s: s.eligibility_reason_codes.fillna("").str.contains("observed_early_creatinine_aki")
    weights = []
    for v, z in [("original", a), ("updated_v1", b)]:
        weights.append(
            dict(
                variant=v,
                strict=z.admission_weight_kg.count(),
                retrospective=z.weight_kg.count(),
                strict_urine=int(z.at_prediction_urine_assessable.eq(True).sum()),
                retrospective_urine=int(z.baseline_urine_assessable.sum()),
            )
        )
    pd.DataFrame(weights).to_csv(out / "weight_coverage.csv", index=False)
    bars(
        out / "figures/membership.png",
        "Changes in supervised membership",
        ["Entered", "Left"],
        [gained, lost],
        "Patients",
        "#466695",
    )
    (out / "summary.md").write_text(f"""# What changed in updated_v1?

[Independent verification](verification.json) · [Reproduction commands and decisions]({implementation_link})

Both runs started with **{len(a):,}** MIMIC-IV 3.1 index stays. The largest predictor change was ventilation documentation. The smaller net change in cohort size hides movement in both directions.

{table(pd.DataFrame(summary))}

Prevalence uses retained patients. Retention uses all candidates. **{common.sum():,}** patients appear in both datasets, **{gained}** entered and **{lost}** left. No retained binary label switched directly between positive and negative.

![Membership changes](figures/membership.png)

[Original report](../original/reports/summary.md) · [Updated report](../updated_v1/reports/summary.md) · [Exclusions by stage](cohort_comparison.csv)

> **Review before splitting.** The original urine logic can depend on the existence of records stored after hour 24. The final section quantifies this limitation.

## Which rule changed membership?

Ventilation changes a predictor only. To separate the other effects, we evaluated weight first, then added history with weight held fixed. For stays with extra valid creatinine, the same clinical functions were rerun with the original lower bound. Elsewhere the inputs already match. Attribution follows that order. The counts below refer to changes in status, including unlabeled outcomes.

{table(pd.DataFrame(effects))}

The weight fallback made some previously unknown outcomes assessable. Extended history removed patients whose AKI was already present before prediction. The unchanged positive count therefore masks a change in who qualifies.

### Retrospective outcomes that changed

{moved("label_status")}

### Full retrospective transition matrix

{matrix("label_status")}

### Prospective eligibility at hour 24

Read across each original row to see its custom destinations. Unknown baseline remains scorable unless another exclusion applies.

{matrix("eligibility_status")}

The [complete transitions](label_transitions.csv) include unchanged cells, both reason-code fields and the two separate effects. Each field within each contrast sums to {len(a):,}.

## Ventilation evidence became available earlier

Timely procedure evidence identified **{proc.sum():,}** patients. Adding the chart whitelist recovered **{(chart & ~proc).sum():,}**, bringing the total to **{(chart | proc).sum():,} ({(chart | proc).mean():.1%})**. Both event and storage time must qualify. For example, a timely tube observation can count even if its corresponding procedure is entered on day three.

![Evidence sources](figures/evidence.png)

There were **{b.ambiguous.sum():,}** contradictory timestamps across **{b.ambiguous.gt(0).sum():,}** patients. Only those timestamps were suppressed. {b.trach_mode.sum():,} timestamps paired tracheostomy with a qualifying mode and no conflict. Brand alone never qualifies. [Category frequencies and roles](../updated_v1/metadata/ventilation_categories.json) include unresolved values.

### Retrospective procedure comparison

Ignoring procedure storage time identifies {retro.sum():,} overlaps. Of these, {(retro & (chart | proc)).sum():,} had timely evidence in either source. {(~retro & chart).sum():,} chart positives had no overlapping qualifying procedure. These differences warrant review. Retrospective overlap is a diagnostic comparator and cannot establish accuracy. Columns use the longest overlapping procedure duration per patient.

{table(detail.reset_index())}

## Weight recovery depended on availability time

{table(pd.DataFrame(weights))}

These are patient counts out of all candidates. Strict urine assessment is evaluated only for patients reaching prediction. The fallback recovered **{b.admission_weight_kg.count() - a.admission_weight_kg.count()}** strict and **{b.weight_kg.count() - a.weight_kg.count()}** retrospective weights. Every previously selected weight was preserved. The six dynamic weight statistics were identical.

All {audit["blank_units"]:,} item 226531 records lacked units. We interpreted them as pounds based on the dictionary label and agreement with the nearest valid original chart weight within ±24 hours. Among {audit["paired_rows"]:,} matched rows from {audit["paired_stays"]:,} stays, median absolute difference after conversion was **{audit["absolute_kg_difference"]["50%"]:.2f} kg**. The maximum was {audit["absolute_kg_difference"]["max"]:.1f} kg, so agreement is imperfect. Pairing was an aggregate audit only. No paired value replaced a predictor. {audit["valid"]:,} rows passed the open 20–350 kg range. There were {audit["conflicting_units"]} explicit unit conflicts and {audit["discordant_ties"]} disagreeing timestamp ties. Both variants excluded ambiguous OMR weights.

Weight alone changed these retrospective outcomes.

{moved("label_status", "weight only")}

## Earlier creatinine revealed prior AKI

The expanded history added **{b.extra_creatinine.sum():,} valid observations** across **{b.extra_creatinine.gt(0).sum():,} patients** before numeric deduplication. **{new_early}** additional patients met early creatinine criteria retrospectively. **{(early(b) & ~early(a)).sum()}** newly had that reason documented in the strict landmark assessment. Some were already excluded for another reason. Only events from encounter start count as early AKI. Earlier samples can supply rolling references.

With weight held fixed, history changed these retrospective outcomes.

{moved("label_status", "history after weight")}

## Compare like with like

Ventilation prevalence uses the population in each row. The common group isolates predictor changes from changes in who was retained.

{table(pd.DataFrame(vent))}

[Feature availability](feature_missingness.csv) separates all candidates, each retained group and common patients. Across all candidates, every predictor except admission weight and ventilation matched exactly, including missing values. Differences elsewhere between retained groups therefore reflect membership. Ventilation is a documented-evidence flag and has no missing category.

## Review before splitting

The datasets pass the reference membership and class-count checks. **Strict real-time equivalence is unresolved.** Removing rows unavailable at prediction changed urine volume or coverage for {a.filter(regex="^replay_changed_urine").any(axis=1).sum():,} candidates, including {a[a.retained].filter(regex="^replay_changed_urine").any(axis=1).sum():,} original and {b[b.retained].filter(regex="^replay_changed_urine").any(axis=1).sum():,} custom retained patients. The inherited rule leaves gap boundaries at late timestamps. Both runs preserve it. Decide how to handle those gaps before claiming a deployable hour-24 predictor. Review chart-only evidence, inferred pound units and the inherited urine timing caveat in the individual reports before deployment research. The comparison measures ascertainment and selection. Predictive performance remains untested.
""")
    check(
        not ((a.aki_label != b.aki_label) & a.aki_label.notna() & b.aki_label.notna()).any(),
        "Review binary switches",
    )
    write_json(
        out / "status.json",
        dict(
            status="compared",
            common=int(common.sum()),
            entered=gained,
            left=lost,
            effects=effects,
            new_early_scr=new_early,
            unchanged_predictors=len(fixed),
        ),
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    for variant in ["original", "updated_v1"]:
        individual(args.root / variant)
    compare(args.root)
