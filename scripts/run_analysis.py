#!/usr/bin/env python3
"""Run semi-synthetic experiments and export dashboard-ready artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from ecommerce_experiment.config import load_config, project_path
from ecommerce_experiment.experiment import (
    analyze_scenario,
    covariate_balance,
    repeated_aa_test,
    required_sample_size,
    sample_ratio_mismatch,
)
from ecommerce_experiment.metrics import decision_status
from ecommerce_experiment.monitoring import build_monitoring_table
from ecommerce_experiment.simulation import build_scenarios


def json_default(value: Any) -> Any:
    """Serialize NumPy and pandas scalar values."""
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    raise TypeError(f"Cannot serialize {type(value)!r}")


def write_json(path: Path, payload: Any) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, default=json_default, allow_nan=False)


def clean_json_values(payload: dict[str, Any]) -> dict[str, Any]:
    """Replace non-finite floats with null before strict JSON output."""
    result: dict[str, Any] = {}
    for key, value in payload.items():
        if isinstance(value, float) and not np.isfinite(value):
            result[key] = None
        else:
            result[key] = value
    return result


def extract_metric_uplift(uplifts: pd.DataFrame, metric: str, field: str) -> float:
    row = uplifts.loc[uplifts["metric"].eq(metric)]
    return float(row.iloc[0][field])


def build_daily_arm_metrics(
    events_dir: Path,
    assignments: pd.DataFrame,
    experiment_start: str,
    experiment_end: str,
) -> pd.DataFrame:
    """Build observed arm-level daily health metrics without inventing effect timing."""
    events_glob = str((events_dir / "**" / "*.parquet").as_posix()).replace("'", "''")
    assignment_frame = assignments[["user_id", "arm"]].drop_duplicates("user_id")
    connection = duckdb.connect()
    connection.register("assignments", assignment_frame)
    query = f"""
        WITH user_day AS (
            SELECT
                CAST(e.event_date AS DATE) AS event_date,
                e.user_id,
                a.arm,
                MAX(CASE WHEN e.event_type = 'view' THEN 1 ELSE 0 END) AS exposed,
                MAX(CASE WHEN e.event_type = 'cart' THEN 1 ELSE 0 END) AS carted,
                MAX(CASE WHEN e.event_type = 'purchase' THEN 1 ELSE 0 END) AS purchased,
                SUM(CASE WHEN e.event_type = 'purchase' THEN e.price ELSE 0 END) AS gross_revenue
            FROM read_parquet('{events_glob}', hive_partitioning = true) AS e
            INNER JOIN assignments AS a USING (user_id)
            WHERE e.event_time >= TIMESTAMP '{experiment_start}'
              AND e.event_time < TIMESTAMP '{experiment_end}'
            GROUP BY 1, 2, 3
        )
        SELECT
            event_date,
            arm,
            COUNT(*) AS users,
            SUM(purchased) AS purchasing_users,
            SUM(carted) AS cart_users,
            SUM(gross_revenue) AS gross_revenue,
            SUM(purchased) / COUNT(*) AS cvr,
            SUM(carted) / COUNT(*) AS cart_rate,
            SUM(gross_revenue) / COUNT(*) AS gross_rpu
        FROM user_day
        WHERE exposed = 1
        GROUP BY 1, 2
        ORDER BY event_date, arm
    """
    result = connection.execute(query).fetch_df()
    connection.close()
    return result


def generate_report(
    output_path: Path,
    data_quality: dict[str, Any],
    power: dict[str, Any],
    srm: dict[str, Any],
    aa: dict[str, Any],
    decisions: pd.DataFrame,
    inference: pd.DataFrame,
    cuped: pd.DataFrame,
    segments: pd.DataFrame,
    monitoring: pd.DataFrame,
) -> None:
    """Generate a concise evidence-led experiment report from measured outputs."""
    lines = [
        "# Experiment Analysis Report",
        "",
        "> Treatment assignment, treatment effects, and coupon costs are simulated on top of",
        "> real public e-commerce behavior data. Results demonstrate methodology and are not",
        "> evidence from a production experiment.",
        "",
        "## Data and design",
        "",
        f"- Clean sampled events: {data_quality.get('event_count', 0):,}",
        f"- Distinct sampled users: {data_quality.get('user_count', 0):,}",
        f"- Empirical baseline CVR: {power['baseline_cvr']:.2%}",
        f"- MDE: {power['relative_mde']:.1%} relative",
        f"- Required total sample: {power['required_total_users']:,}",
        f"- Actual analysis sample: {power['actual_total_users']:,} ({power['sample_adequacy']})",
        f"- SRM check: {srm['status']} (p={srm['p_value']:.4f})",
        (
            f"- Repeated A/A false-positive rate: {aa['false_positive_rate']:.1%} "
            f"across {aa['iterations']} runs ({aa['status']})"
        ),
        "",
        "## Scenario decisions",
        "",
        "| Scenario | Decision | Rationale |",
        "|---|---|---|",
    ]
    for row in decisions.itertuples(index=False):
        lines.append(f"| {row.scenario} | {row.decision} | {row.rationale} |")

    lines.extend(["", "## Primary and business effects", ""])
    for row in inference.itertuples(index=False):
        if row.test == "cvr":
            lines.extend(
                [
                    f"### {row.scenario}",
                    "",
                    f"- CVR relative uplift: {row.relative_uplift:.2%}",
                    f"- CVR absolute 95% CI: [{row.ci_low:.2%}, {row.ci_high:.2%}]",
                    f"- Two-sided p-value: {row.p_value:.4g}",
                ]
            )
        elif row.test == "net_rpu":
            lines.extend(
                [
                    f"- Net RPU relative uplift: {row.relative_uplift:.2%}",
                    (
                        f"- Bootstrap difference CI: [{row.bootstrap_ci_low:.4f}, "
                        f"{row.bootstrap_ci_high:.4f}]"
                    ),
                ]
            )
        elif row.test == "net_aov":
            lines.extend(
                [
                    f"- Net order-proxy value relative uplift: {row.relative_uplift:.2%}",
                    (
                        f"- Cluster-bootstrap difference CI: [{row.bootstrap_ci_low:.4f}, "
                        f"{row.bootstrap_ci_high:.4f}]"
                    ),
                ]
            )

    customer_segments = segments.loc[
        segments["scenario"].eq("personalized_coupon")
        & segments["segment_type"].eq("customer_type")
    ].set_index("segment")
    lines.extend(["", "## Pre-specified segment evidence", ""])
    for segment_name in ("new", "existing"):
        row = customer_segments.loc[segment_name]
        lines.append(
            f"- **{segment_name.title()} users:** CVR {row['relative_uplift']:+.2%}, "
            f"net RPU {row['net_rpu_relative_uplift']:+.2%}, and net order-proxy value "
            f"{row['net_aov_relative_uplift']:+.2%} relative to control."
        )

    lines.extend(
        [
            "",
            "## Recommendation",
            "",
            (
                "- Do not launch the aggressive-discount strategy; its conversion gain does "
                "not compensate for the measured net commercial harm."
            ),
            (
                "- Do not roll the personalized coupon out globally. Use a limited new-user "
                "rollout with a persistent holdout, because new users show the strongest point "
                "estimates while the overall order-value interval still crosses the guardrail."
            ),
            (
                "- Power the follow-up for net RPU and net order-proxy value non-inferiority; "
                "treat current segment results as exploratory rather than confirmatory."
            ),
            "",
            "## CUPED",
            "",
        ]
    )
    for row in cuped.itertuples(index=False):
        lines.append(
            f"- **{row.scenario}:** variance reduction {row.variance_reduction:.2%}; "
            f"adjusted treatment effect {row.test_absolute_uplift:.4f}."
        )
    alerts = monitoring.loc[monitoring["alert"].astype(bool)]
    lines.extend(["", "## KPI monitoring", ""])
    if alerts.empty:
        lines.append("- No daily KPI breached the configured |z| ≥ 3 threshold.")
    else:
        for row in alerts.itertuples(index=False):
            lines.append(
                f"- **{row.date:%Y-%m-%d} · {row.metric}:** actual {row.actual_value:.4f} "
                "vs trailing "
                f"expectation {row.expected_value:.4f} (z={row.z_score:.2f})."
            )
        lines.append(
            "- Treat the alert as a prompt for instrumentation and operational investigation, "
            "not proof of a causal incident."
        )
    lines.extend(
        [
            "",
            "## Interpretation constraints",
            "",
            "- A purchase session is used as an order proxy because the source has no order ID.",
            "- Net revenue subtracts simulated coupon cost; it is not accounting profit.",
            (
                "- Segment analyses are pre-specified but remain exploratory; "
                "Benjamini-Hochberg adjusted p-values are reported."
            ),
            (
                "- The decision rule requires a positive significant CVR effect without "
                "point-estimate guardrail harm; interval uncertainty against the -5% floors "
                "limits the rollout scope."
            ),
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    config = load_config()
    processed_dir = project_path("data", "processed")
    dashboard_dir = project_path("data", "dashboard")
    report_dir = project_path("reports")
    dashboard_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    cohort = pd.read_parquet(processed_dir / "experiment_cohort")
    experiments = build_scenarios(cohort, config)
    experiments.to_parquet(processed_dir / "simulated_experiments.parquet", index=False)

    first_scenario_name = next(iter(config["scenarios"]))
    diagnostic_frame = experiments.loc[experiments["scenario"].eq(first_scenario_name)]
    srm = sample_ratio_mismatch(diagnostic_frame["arm"], config["experiment"]["treatment_share"])
    balance = covariate_balance(diagnostic_frame)
    aa = repeated_aa_test(
        cohort,
        config["experiment"]["aa_iterations"],
        config["project"]["random_seed"],
        config["experiment"]["alpha"],
    )
    baseline_cvr = float(cohort["purchased"].mean())
    power = required_sample_size(
        baseline_cvr,
        config["experiment"]["relative_mde"],
        config["experiment"]["alpha"],
        config["experiment"]["power"],
        config["experiment"]["treatment_share"],
        config["experiment"]["alternative"],
    )
    power["actual_total_users"] = len(cohort)
    power["sample_adequacy"] = (
        "PASS" if len(cohort) >= power["required_total_users"] else "UNDERPOWERED"
    )

    summary_frames = []
    uplift_frames = []
    segment_frames = []
    inference_rows = []
    cuped_rows = []
    decision_rows = []

    for scenario_name, scenario_frame in experiments.groupby("scenario", observed=True):
        analysis = analyze_scenario(scenario_frame, config)
        summary = analysis["summary"]
        uplifts = analysis["uplifts"]
        segments = analysis["segments"].copy()
        segments.insert(0, "scenario", scenario_name)
        summary_frames.append(summary)
        uplift_frames.append(uplifts)
        segment_frames.append(segments)

        cvr = clean_json_values(analysis["cvr_test"])
        rpu = clean_json_values(analysis["rpu_test"])
        aov = clean_json_values(analysis["aov_test"])
        inference_rows.extend(
            [
                {"scenario": scenario_name, "test": "cvr", **cvr},
                {"scenario": scenario_name, "test": "net_rpu", **rpu},
                {"scenario": scenario_name, "test": "net_aov", **aov},
            ]
        )
        cuped_rows.append({"scenario": scenario_name, **analysis["cuped"]})

        net_rpu_relative = extract_metric_uplift(uplifts, "net_rpu", "relative_uplift")
        net_aov_relative = extract_metric_uplift(uplifts, "net_aov", "relative_uplift")
        decision, rationale = decision_status(
            cvr["p_value"],
            cvr["absolute_uplift"],
            net_rpu_relative,
            net_aov_relative,
            rpu["control"],
            rpu["bootstrap_ci_low"],
            aov["control"],
            aov["bootstrap_ci_low"],
            config["experiment"]["guardrails"]["net_rpu_relative_floor"],
            config["experiment"]["guardrails"]["net_aov_relative_floor"],
            config["experiment"]["alpha"],
        )
        decision_rows.append(
            {"scenario": scenario_name, "decision": decision, "rationale": rationale}
        )

    summaries = pd.concat(summary_frames, ignore_index=True)
    uplifts = pd.concat(uplift_frames, ignore_index=True)
    segments = pd.concat(segment_frames, ignore_index=True)
    inference = pd.DataFrame(inference_rows)
    cuped = pd.DataFrame(cuped_rows)
    decisions = pd.DataFrame(decision_rows)

    daily = pd.read_parquet(processed_dir / "daily_metrics")
    daily_arm = build_daily_arm_metrics(
        processed_dir / "events",
        diagnostic_frame[["user_id", "arm"]],
        config["periods"]["experiment_start"],
        config["periods"]["experiment_end"],
    )
    monitoring = build_monitoring_table(daily)

    summaries.to_csv(dashboard_dir / "metric_summary.csv", index=False)
    uplifts.to_csv(dashboard_dir / "metric_uplifts.csv", index=False)
    segments.to_csv(dashboard_dir / "segment_effects.csv", index=False)
    inference.to_csv(dashboard_dir / "inference.csv", index=False)
    cuped.to_csv(dashboard_dir / "cuped.csv", index=False)
    decisions.to_csv(dashboard_dir / "decisions.csv", index=False)
    balance.to_csv(dashboard_dir / "covariate_balance.csv", index=False)
    daily.to_csv(dashboard_dir / "daily_metrics.csv", index=False)
    daily_arm.to_csv(dashboard_dir / "daily_arm_metrics.csv", index=False)
    monitoring.to_csv(dashboard_dir / "monitoring.csv", index=False)
    write_json(dashboard_dir / "power_analysis.json", clean_json_values(power))
    write_json(dashboard_dir / "srm.json", clean_json_values(srm))
    write_json(dashboard_dir / "aa_test.json", clean_json_values(aa))

    quality_path = processed_dir / "data_quality.json"
    with quality_path.open(encoding="utf-8") as file:
        data_quality = json.load(file)
    generate_report(
        report_dir / "experiment_report.md",
        data_quality,
        power,
        srm,
        aa,
        decisions,
        inference,
        cuped,
        segments,
        monitoring,
    )
    print(f"Analysis complete. Dashboard exports: {dashboard_dir}")


if __name__ == "__main__":
    main()
