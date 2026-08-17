"""Experiment design, diagnostics, frequentist inference, bootstrap, and CUPED."""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize, proportions_ztest

from ecommerce_experiment.metrics import metric_summary, metric_uplifts
from ecommerce_experiment.simulation import hash_uniform


def required_sample_size(
    baseline_cvr: float,
    relative_mde: float,
    alpha: float = 0.05,
    power: float = 0.80,
    treatment_share: float = 0.50,
    alternative: str = "two-sided",
) -> dict[str, float | int]:
    """Calculate required control and treatment sample sizes for a CVR test."""
    target_cvr = baseline_cvr * (1 + relative_mde)
    effect_size = abs(proportion_effectsize(baseline_cvr, target_cvr))
    ratio = treatment_share / (1 - treatment_share)
    control_n = math.ceil(
        NormalIndPower().solve_power(
            effect_size=effect_size,
            alpha=alpha,
            power=power,
            ratio=ratio,
            alternative=alternative,
        )
    )
    treatment_n = math.ceil(control_n * ratio)
    return {
        "baseline_cvr": baseline_cvr,
        "target_cvr": target_cvr,
        "relative_mde": relative_mde,
        "alpha": alpha,
        "power": power,
        "required_control_users": control_n,
        "required_treatment_users": treatment_n,
        "required_total_users": control_n + treatment_n,
    }


def sample_ratio_mismatch(
    arm: pd.Series, expected_treatment_share: float = 0.50
) -> dict[str, float | int | str]:
    """Run a chi-square goodness-of-fit test for the planned allocation."""
    counts = arm.value_counts()
    control = int(counts.get("control", 0))
    treatment = int(counts.get("treatment", 0))
    total = control + treatment
    expected = [total * (1 - expected_treatment_share), total * expected_treatment_share]
    statistic, p_value = stats.chisquare([control, treatment], f_exp=expected)
    return {
        "control_users": control,
        "treatment_users": treatment,
        "chi_square": float(statistic),
        "p_value": float(p_value),
        "status": "PASS" if p_value >= 0.001 else "FAIL",
    }


def standardized_mean_difference(control: np.ndarray, treatment: np.ndarray) -> float:
    """Calculate the pooled-standard-deviation mean difference."""
    pooled = math.sqrt((np.var(control, ddof=1) + np.var(treatment, ddof=1)) / 2)
    return float((np.mean(treatment) - np.mean(control)) / pooled) if pooled else 0.0


def covariate_balance(
    experiment: pd.DataFrame,
    columns: Iterable[str] = ("pre_revenue", "pre_order_proxies", "pre_sessions", "pre_views"),
) -> pd.DataFrame:
    """Report pre-assignment balance with standardized mean differences."""
    rows = []
    control = experiment[experiment["arm"].eq("control")]
    treatment = experiment[experiment["arm"].eq("treatment")]
    for column in columns:
        control_values = control[column].to_numpy(dtype=float)
        treatment_values = treatment[column].to_numpy(dtype=float)
        smd = standardized_mean_difference(control_values, treatment_values)
        rows.append(
            {
                "covariate": column,
                "control_mean": float(np.mean(control_values)),
                "treatment_mean": float(np.mean(treatment_values)),
                "standardized_mean_difference": smd,
                "status": "PASS" if abs(smd) < 0.10 else "REVIEW",
            }
        )
    return pd.DataFrame(rows)


def proportion_test(experiment: pd.DataFrame, outcome: str = "purchased") -> dict[str, float]:
    """Run a two-proportion z-test and normal-approximation difference CI."""
    control = experiment[experiment["arm"].eq("control")][outcome].to_numpy(dtype=int)
    treatment = experiment[experiment["arm"].eq("treatment")][outcome].to_numpy(dtype=int)
    counts = np.array([treatment.sum(), control.sum()])
    observations = np.array([len(treatment), len(control)])
    statistic, p_value = proportions_ztest(counts, observations, alternative="two-sided")
    p_treatment = float(treatment.mean())
    p_control = float(control.mean())
    difference = p_treatment - p_control
    standard_error = math.sqrt(
        p_treatment * (1 - p_treatment) / len(treatment)
        + p_control * (1 - p_control) / len(control)
    )
    critical = stats.norm.ppf(0.975)
    return {
        "control": p_control,
        "treatment": p_treatment,
        "absolute_uplift": difference,
        "relative_uplift": difference / p_control if p_control else float("nan"),
        "ci_low": difference - critical * standard_error,
        "ci_high": difference + critical * standard_error,
        "statistic": float(statistic),
        "p_value": float(p_value),
    }


def welch_test(experiment: pd.DataFrame, outcome: str) -> dict[str, float]:
    """Run Welch's unequal-variance t-test for a user-level metric."""
    control = experiment.loc[experiment["arm"].eq("control"), outcome].to_numpy(dtype=float)
    treatment = experiment.loc[experiment["arm"].eq("treatment"), outcome].to_numpy(dtype=float)
    statistic, p_value = stats.ttest_ind(treatment, control, equal_var=False)
    difference = float(treatment.mean() - control.mean())
    return {
        "control": float(control.mean()),
        "treatment": float(treatment.mean()),
        "absolute_uplift": difference,
        "relative_uplift": (
            difference / abs(float(control.mean())) if control.mean() else float("nan")
        ),
        "statistic": float(statistic),
        "p_value": float(p_value),
    }


def poisson_bootstrap_mean_difference(
    control: np.ndarray,
    treatment: np.ndarray,
    iterations: int,
    seed: int,
    batch_size: int = 10,
) -> dict[str, float]:
    """Memory-bounded Poisson bootstrap CI for a difference in user means."""
    rng = np.random.default_rng(seed)
    estimates: list[np.ndarray] = []
    completed = 0
    while completed < iterations:
        batch = min(batch_size, iterations - completed)
        control_weights = rng.poisson(1, size=(batch, len(control))).astype(np.float32)
        treatment_weights = rng.poisson(1, size=(batch, len(treatment))).astype(np.float32)
        control_means = (control_weights @ control) / np.maximum(control_weights.sum(axis=1), 1)
        treatment_means = (treatment_weights @ treatment) / np.maximum(
            treatment_weights.sum(axis=1), 1
        )
        estimates.append(treatment_means - control_means)
        completed += batch
    distribution = np.concatenate(estimates)
    low, high = np.quantile(distribution, [0.025, 0.975])
    return {
        "bootstrap_iterations": iterations,
        "bootstrap_ci_low": float(low),
        "bootstrap_ci_high": float(high),
        "bootstrap_standard_error": float(np.std(distribution, ddof=1)),
    }


def poisson_bootstrap_ratio_difference(
    control_numerator: np.ndarray,
    control_denominator: np.ndarray,
    treatment_numerator: np.ndarray,
    treatment_denominator: np.ndarray,
    iterations: int,
    seed: int,
    batch_size: int = 10,
) -> dict[str, float]:
    """Memory-bounded user-cluster bootstrap CI for a difference in ratios."""
    rng = np.random.default_rng(seed)
    estimates: list[np.ndarray] = []
    completed = 0
    while completed < iterations:
        batch = min(batch_size, iterations - completed)
        control_weights = rng.poisson(1, size=(batch, len(control_numerator))).astype(np.float32)
        treatment_weights = rng.poisson(1, size=(batch, len(treatment_numerator))).astype(
            np.float32
        )
        control_ratio = (control_weights @ control_numerator) / np.maximum(
            control_weights @ control_denominator, 1
        )
        treatment_ratio = (treatment_weights @ treatment_numerator) / np.maximum(
            treatment_weights @ treatment_denominator, 1
        )
        estimates.append(treatment_ratio - control_ratio)
        completed += batch
    distribution = np.concatenate(estimates)
    low, high = np.quantile(distribution, [0.025, 0.975])
    return {
        "bootstrap_iterations": iterations,
        "bootstrap_ci_low": float(low),
        "bootstrap_ci_high": float(high),
        "bootstrap_standard_error": float(np.std(distribution, ddof=1)),
    }


def cuped_adjust(
    experiment: pd.DataFrame, outcome: str = "net_revenue", covariate: str = "pre_revenue"
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Adjust a continuous outcome with a pre-experiment covariate."""
    frame = experiment.copy()
    x = frame[covariate].to_numpy(dtype=float)
    y = frame[outcome].to_numpy(dtype=float)
    x_variance = float(np.var(x, ddof=1))
    theta = float(np.cov(y, x, ddof=1)[0, 1] / x_variance) if x_variance else 0.0
    adjusted = y - theta * (x - x.mean())
    raw_variance = float(np.var(y, ddof=1))
    adjusted_variance = float(np.var(adjusted, ddof=1))
    output_column = f"{outcome}_cuped"
    frame[output_column] = adjusted
    return frame, {
        "outcome": outcome,
        "covariate": covariate,
        "theta": theta,
        "raw_variance": raw_variance,
        "cuped_variance": adjusted_variance,
        "variance_reduction": 1 - adjusted_variance / raw_variance if raw_variance else 0.0,
    }


def repeated_aa_test(
    experiment: pd.DataFrame, iterations: int, seed: int, alpha: float
) -> dict[str, float | int]:
    """Validate the randomization/inference path with repeated null assignments."""
    outcomes = experiment["purchased"].to_numpy(dtype=int)
    user_ids = experiment["user_id"]
    p_values = []
    for iteration in range(iterations):
        treatment = hash_uniform(user_ids, f"aa-{seed}-{iteration}") < 0.5
        counts = np.array([outcomes[treatment].sum(), outcomes[~treatment].sum()])
        observations = np.array([treatment.sum(), (~treatment).sum()])
        _, p_value = proportions_ztest(counts, observations, alternative="two-sided")
        p_values.append(float(p_value))
    p_values_array = np.asarray(p_values)
    false_positives = int(np.sum(p_values_array < alpha))
    lower_count, upper_count = stats.binom.interval(0.95, iterations, alpha)
    false_positive_rate = float(false_positives / iterations)
    return {
        "iterations": iterations,
        "alpha": alpha,
        "false_positives": false_positives,
        "false_positive_rate": false_positive_rate,
        "acceptance_interval_low": float(lower_count / iterations),
        "acceptance_interval_high": float(upper_count / iterations),
        "status": (
            "PASS"
            if lower_count / iterations <= false_positive_rate <= upper_count / iterations
            else "REVIEW"
        ),
        "median_p_value": float(np.median(p_values_array)),
    }


def segment_effects(
    experiment: pd.DataFrame,
    segment_columns: Iterable[str] = ("customer_type", "value_segment", "activity_segment"),
    minimum_users_per_arm: int = 100,
) -> pd.DataFrame:
    """Estimate pre-specified heterogeneous CVR effects by segment."""
    rows = []
    for column in segment_columns:
        for segment, group in experiment.groupby(column, observed=True):
            arm_counts = group["arm"].value_counts()
            if (
                arm_counts.get("control", 0) < minimum_users_per_arm
                or arm_counts.get("treatment", 0) < minimum_users_per_arm
            ):
                continue
            result = proportion_test(group)
            control_group = group.loc[group["arm"].eq("control")]
            treatment_group = group.loc[group["arm"].eq("treatment")]
            control_rpu = float(control_group["net_revenue"].mean())
            treatment_rpu = float(treatment_group["net_revenue"].mean())
            control_aov = float(
                control_group["net_revenue"].sum() / control_group["order_proxies"].sum()
            )
            treatment_aov = float(
                treatment_group["net_revenue"].sum() / treatment_group["order_proxies"].sum()
            )
            rows.append(
                {
                    "segment_type": column,
                    "segment": str(segment),
                    "control_users": int(arm_counts["control"]),
                    "treatment_users": int(arm_counts["treatment"]),
                    "control_net_rpu": control_rpu,
                    "treatment_net_rpu": treatment_rpu,
                    "net_rpu_relative_uplift": (
                        (treatment_rpu - control_rpu) / abs(control_rpu)
                        if control_rpu
                        else float("nan")
                    ),
                    "control_net_aov": control_aov,
                    "treatment_net_aov": treatment_aov,
                    "net_aov_relative_uplift": (
                        (treatment_aov - control_aov) / abs(control_aov)
                        if control_aov
                        else float("nan")
                    ),
                    **result,
                }
            )
    result = pd.DataFrame(rows)
    if not result.empty:
        result["adjusted_p_value"] = multipletests(result["p_value"], method="fdr_bh")[1]
    return result


def analyze_scenario(experiment: pd.DataFrame, config: dict) -> dict[str, pd.DataFrame | dict]:
    """Produce the core summary, inference, diagnostics, CUPED, and segments."""
    experiment_config = config["experiment"]
    seed = config["project"]["random_seed"]
    scenario_name = str(experiment["scenario"].iloc[0])
    summary = metric_summary(experiment)
    uplifts = metric_uplifts(summary)
    cvr = proportion_test(experiment)
    rpu_welch = welch_test(experiment, "net_revenue")
    control_revenue = experiment.loc[experiment["arm"].eq("control"), "net_revenue"].to_numpy(
        dtype=float
    )
    treatment_revenue = experiment.loc[experiment["arm"].eq("treatment"), "net_revenue"].to_numpy(
        dtype=float
    )
    rpu_bootstrap = poisson_bootstrap_mean_difference(
        control_revenue,
        treatment_revenue,
        iterations=experiment_config["bootstrap_iterations"],
        seed=seed,
        batch_size=experiment_config["bootstrap_batch_size"],
    )
    control_frame = experiment.loc[experiment["arm"].eq("control")]
    treatment_frame = experiment.loc[experiment["arm"].eq("treatment")]
    aov_bootstrap = poisson_bootstrap_ratio_difference(
        control_frame["net_revenue"].to_numpy(dtype=float),
        control_frame["order_proxies"].to_numpy(dtype=float),
        treatment_frame["net_revenue"].to_numpy(dtype=float),
        treatment_frame["order_proxies"].to_numpy(dtype=float),
        iterations=experiment_config["bootstrap_iterations"],
        seed=seed + 1,
        batch_size=experiment_config["bootstrap_batch_size"],
    )
    buyer_frame = experiment.loc[experiment["order_proxies"].gt(0)].copy()
    buyer_frame["net_order_proxy_value"] = buyer_frame["net_revenue"] / buyer_frame["order_proxies"]
    aov_welch = welch_test(buyer_frame, "net_order_proxy_value")
    control_aov = float(control_frame["net_revenue"].sum() / control_frame["order_proxies"].sum())
    treatment_aov = float(
        treatment_frame["net_revenue"].sum() / treatment_frame["order_proxies"].sum()
    )
    aov_difference = treatment_aov - control_aov
    aov_inference = {
        "control": control_aov,
        "treatment": treatment_aov,
        "absolute_uplift": aov_difference,
        "relative_uplift": aov_difference / abs(control_aov),
        "statistic": aov_welch["statistic"],
        "p_value": aov_welch["p_value"],
        "welch_sensitivity_control": aov_welch["control"],
        "welch_sensitivity_treatment": aov_welch["treatment"],
        **aov_bootstrap,
    }
    cuped_frame, cuped_metadata = cuped_adjust(experiment)
    cuped_test = welch_test(cuped_frame, "net_revenue_cuped")
    return {
        "scenario": scenario_name,
        "summary": summary,
        "uplifts": uplifts,
        "cvr_test": cvr,
        "rpu_test": {**rpu_welch, **rpu_bootstrap},
        "aov_test": aov_inference,
        "cuped": {**cuped_metadata, **{f"test_{k}": v for k, v in cuped_test.items()}},
        "segments": segment_effects(experiment),
    }
