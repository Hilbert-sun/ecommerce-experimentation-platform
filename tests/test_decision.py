"""Tests for the user-configurable dashboard launch contract."""

from ecommerce_experiment.metrics import interactive_decision_status


def evaluate(**overrides: float | bool) -> tuple[str, str]:
    inputs: dict[str, float | bool] = {
        "cvr_p_value": 0.01,
        "cvr_absolute_uplift": 0.01,
        "net_rpu_relative_uplift": 0.03,
        "net_aov_relative_uplift": -0.02,
        "net_rpu_control": 50.0,
        "net_rpu_ci_low": -1.0,
        "net_rpu_ci_high": 4.0,
        "net_aov_control": 400.0,
        "net_aov_ci_low": -30.0,
        "net_aov_ci_high": 10.0,
        "net_rpu_relative_floor": -0.05,
        "net_aov_relative_floor": -0.05,
        "alpha": 0.05,
        "quality_pass": True,
    }
    inputs.update(overrides)
    return interactive_decision_status(**inputs)  # type: ignore[arg-type]


def test_interactive_decision_limits_rollout_when_guardrail_is_uncertain() -> None:
    status, rationale = evaluate()
    assert status == "LIMITED ROLLOUT"
    assert "uncertainty" in rationale


def test_interactive_decision_launches_when_lower_bounds_clear_tolerances() -> None:
    status, _ = evaluate(net_rpu_ci_low=-2.0, net_aov_ci_low=-19.0)
    assert status == "LAUNCH"


def test_interactive_decision_stops_when_harm_is_statistically_clear() -> None:
    status, rationale = evaluate(net_aov_ci_high=-25.0)
    assert status == "DO NOT LAUNCH"
    assert "wholly below" in rationale


def test_interactive_decision_stops_on_quality_failure() -> None:
    status, rationale = evaluate(quality_pass=False)
    assert status == "DO NOT LAUNCH"
    assert "quality" in rationale.lower()
