"""Streamlit decision dashboard for the semi-synthetic experiments."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "dashboard"
COLORS = {"control": "#8291A6", "treatment": "#12B886"}


st.set_page_config(
    page_title="Experiment Decision Center",
    page_icon="◫",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {background: #F5F7FA; color: #172B4D;}
    [data-testid="stSidebar"] {background: #12263A;}
    [data-testid="stSidebar"] * {color: #F7FAFC !important;}
    [data-testid="stSidebar"] [data-baseweb="select"] * {color: #12263A !important;}
    [data-testid="stSidebar"] [data-baseweb="select"] svg {fill: #52616B !important;}
    [data-testid="stSidebar"] input[role="combobox"] {
        color: #12263A !important;
        -webkit-text-fill-color: #12263A !important;
    }
    .block-container {padding-top: 3.5rem; max-width: 1440px;}
    .eyebrow {color: #12B886; font-size: 0.78rem; font-weight: 800;
              letter-spacing: 0.12em; text-transform: uppercase;}
    .hero-title {font-size: 2.25rem; font-weight: 780; color: #12263A;
                 letter-spacing: -0.035em; margin: 0.25rem 0 0.4rem 0;}
    .hero-copy {color: #5C6B7A; max-width: 780px; margin-bottom: 1.25rem;}
    .decision {border-radius: 12px; padding: 1rem 1.2rem; margin: 0.5rem 0 1.25rem 0;
               border: 1px solid #D9E2EC; background: white;}
    .decision-title {margin: 0 0 0.25rem 0; color: #12263A; font-size: 1.45rem;
                     font-weight: 760;}
    .decision p {margin: 0; color: #52616B;}
    [data-testid="stMetric"] {background: white; border: 1px solid #E4EAF0;
                              border-radius: 12px; padding: 1rem;}
    [data-testid="stMetricLabel"] {color: #607080;}
    [data-testid="stMetricValue"] {color: #12263A;}
    .method-note {font-size: 0.82rem; color: #6B7B8C; background: #EEF3F7;
                  border-radius: 8px; padding: 0.75rem 0.9rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / name)


@st.cache_data
def load_json(name: str) -> dict:
    with (DATA_DIR / name).open(encoding="utf-8") as file:
        return json.load(file)


def require_exports() -> None:
    required = [
        "metric_summary.csv",
        "metric_uplifts.csv",
        "inference.csv",
        "decisions.csv",
        "segment_effects.csv",
    ]
    missing = [name for name in required if not (DATA_DIR / name).exists()]
    if missing:
        st.error("Dashboard exports are missing. Run the ETL and analysis commands in the README.")
        st.code("python spark/pyspark_pipeline.py\npython scripts/run_analysis.py")
        st.stop()


def format_value(metric: str, value: float) -> str:
    if metric in {"cvr", "cart_rate"}:
        return f"{value:.2%}"
    if metric == "avg_session_duration_seconds":
        return f"{value:,.0f}s"
    return f"{value:,.2f}"


def effect_ci_chart(inference: pd.DataFrame) -> go.Figure:
    labels = {"cvr": "CVR", "net_rpu": "Net RPU", "net_aov": "Net order value"}
    frame = inference.copy()
    frame["label"] = frame["test"].map(labels)
    frame["low"] = frame.apply(
        lambda row: row.get("ci_low") if row["test"] == "cvr" else row.get("bootstrap_ci_low"),
        axis=1,
    )
    frame["high"] = frame.apply(
        lambda row: row.get("ci_high") if row["test"] == "cvr" else row.get("bootstrap_ci_high"),
        axis=1,
    )
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=frame["absolute_uplift"],
            y=frame["label"],
            mode="markers",
            marker={"size": 11, "color": "#12B886"},
            error_x={
                "type": "data",
                "symmetric": False,
                "array": frame["high"] - frame["absolute_uplift"],
                "arrayminus": frame["absolute_uplift"] - frame["low"],
                "color": "#12B886",
                "thickness": 2,
            },
            hovertemplate="%{y}<br>Difference: %{x:.4f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_dash="dash", line_color="#8291A6")
    fig.update_layout(
        title="95% confidence intervals",
        xaxis_title="Treatment − control",
        yaxis_title=None,
        height=320,
        margin={"l": 10, "r": 20, "t": 55, "b": 30},
        plot_bgcolor="white",
        paper_bgcolor="white",
        showlegend=False,
    )
    return fig


require_exports()

summary = load_csv("metric_summary.csv")
uplifts = load_csv("metric_uplifts.csv")
inference = load_csv("inference.csv")
decisions = load_csv("decisions.csv")
segments = load_csv("segment_effects.csv")
balance = load_csv("covariate_balance.csv")
cuped = load_csv("cuped.csv")
daily = load_csv("daily_metrics.csv")
monitoring = load_csv("monitoring.csv")
power = load_json("power_analysis.json")
srm = load_json("srm.json")
aa = load_json("aa_test.json")

scenario_options = list(summary["scenario"].unique())
with st.sidebar:
    st.markdown("### EXPERIMENT CONTROL")
    scenario = st.selectbox(
        "Scenario", scenario_options, format_func=lambda x: x.replace("_", " ").title()
    )
    st.markdown("---")
    st.markdown("**Design**")
    st.caption("Randomization unit: user_id")
    st.caption("Allocation: 50% / 50%")
    st.caption("Primary metric: user CVR")
    st.caption("Inference: two-sided, α = 0.05")
    st.markdown("---")
    st.caption("Real behavior data · Simulated assignment and effects")

scenario_summary = summary.loc[summary["scenario"].eq(scenario)].set_index("arm")
scenario_uplifts = uplifts.loc[uplifts["scenario"].eq(scenario)].set_index("metric")
scenario_inference = inference.loc[inference["scenario"].eq(scenario)]
decision = decisions.loc[decisions["scenario"].eq(scenario)].iloc[0]

st.markdown(
    '<div class="eyebrow">Growth analytics · decision workspace</div>',
    unsafe_allow_html=True,
)
st.markdown('<div class="hero-title">Personalized Coupon Experiment</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-copy">A decision-first view of experiment validity, incremental growth, '
    "commercial guardrails, heterogeneous effects, and operating health.</div>",
    unsafe_allow_html=True,
)

st.markdown(
    f'<div class="decision"><div class="decision-title">{decision["decision"]}</div>'
    f"<p>{decision['rationale']}</p></div>",
    unsafe_allow_html=True,
)

overview_tab, effects_tab, segments_tab, quality_tab, monitoring_tab = st.tabs(
    ["Executive overview", "Effects", "Segments", "Experiment quality", "Monitoring"]
)

with overview_tab:
    control = scenario_summary.loc["control"]
    treatment = scenario_summary.loc["treatment"]
    cvr_delta = scenario_uplifts.loc["cvr", "relative_uplift"]
    net_rpu_delta = scenario_uplifts.loc["net_rpu", "relative_uplift"]
    net_aov_delta = scenario_uplifts.loc["net_aov", "relative_uplift"]
    discount = treatment["discount_per_user"]

    columns = st.columns(4)
    columns[0].metric("Treatment CVR", f"{treatment['cvr']:.2%}", f"{cvr_delta:+.2%} relative")
    columns[1].metric("Treatment net RPU", f"{treatment['net_rpu']:.2f}", f"{net_rpu_delta:+.2%}")
    columns[2].metric("Net order value", f"{treatment['net_aov']:.2f}", f"{net_aov_delta:+.2%}")
    columns[3].metric("Discount / user", f"{discount:.2f}")

    left, right = st.columns([1.35, 1])
    with left:
        relative_chart = scenario_uplifts.loc[
            scenario_uplifts.index.isin(["cvr", "gross_rpu", "net_rpu", "net_aov"])
        ].reset_index()
        relative_chart["relative_percent"] = relative_chart["relative_uplift"] * 100
        fig = px.bar(
            relative_chart,
            x="relative_percent",
            y="metric_label",
            orientation="h",
            color="relative_percent",
            color_continuous_scale=["#D9485F", "#E7EDF2", "#12B886"],
            color_continuous_midpoint=0,
            text=relative_chart["relative_percent"].map(lambda x: f"{x:+.2f}%"),
        )
        fig.update_layout(
            title="Relative effect by decision metric",
            xaxis_title="Relative uplift (%)",
            yaxis_title=None,
            coloraxis_showscale=False,
            height=360,
            margin={"l": 10, "r": 20, "t": 55, "b": 30},
            plot_bgcolor="white",
            paper_bgcolor="white",
        )
        st.plotly_chart(fig, width="stretch")
    with right:
        st.plotly_chart(effect_ci_chart(scenario_inference), width="stretch")

    st.markdown(
        '<div class="method-note"><b>Decision contract:</b> CVR must improve significantly. '
        "Global rollout also requires both 95% bootstrap lower bounds to clear their -5% "
        "non-inferiority floors; otherwise the result supports only a limited rollout.</div>",
        unsafe_allow_html=True,
    )

with effects_tab:
    st.subheader("Arm-level metric table")
    display_metrics = [
        "users",
        "cvr",
        "cart_rate",
        "gross_rpu",
        "net_rpu",
        "gross_aov",
        "net_aov",
        "discount_per_user",
    ]
    table = scenario_summary[display_metrics].T
    table["absolute_uplift"] = table["treatment"] - table["control"]
    table["relative_uplift"] = table["absolute_uplift"] / table["control"].abs()
    st.dataframe(table, width="stretch")

    cvr_row = scenario_inference.loc[scenario_inference["test"].eq("cvr")].iloc[0]
    rpu_row = scenario_inference.loc[scenario_inference["test"].eq("net_rpu")].iloc[0]
    aov_row = scenario_inference.loc[scenario_inference["test"].eq("net_aov")].iloc[0]
    col1, col2, col3 = st.columns(3)
    col1.metric("CVR p-value", f"{cvr_row['p_value']:.4g}")
    col2.metric(
        "Net RPU bootstrap CI",
        f"[{rpu_row['bootstrap_ci_low']:.3f}, {rpu_row['bootstrap_ci_high']:.3f}]",
    )
    col3.metric(
        "Net order value bootstrap CI",
        f"[{aov_row['bootstrap_ci_low']:.3f}, {aov_row['bootstrap_ci_high']:.3f}]",
    )

    scenario_cuped = cuped.loc[cuped["scenario"].eq(scenario)].iloc[0]
    st.subheader("CUPED variance reduction")
    col1, col2, col3 = st.columns(3)
    col1.metric("Raw variance", f"{scenario_cuped['raw_variance']:,.2f}")
    col2.metric("CUPED variance", f"{scenario_cuped['cuped_variance']:,.2f}")
    col3.metric("Variance reduction", f"{scenario_cuped['variance_reduction']:.2%}")

with segments_tab:
    segment_type = st.radio(
        "Segment definition",
        ["customer_type", "value_segment", "activity_segment"],
        horizontal=True,
        format_func=lambda value: value.replace("_", " ").title(),
    )
    segment_frame = segments.loc[
        segments["scenario"].eq(scenario) & segments["segment_type"].eq(segment_type)
    ].copy()
    segment_frame["relative_percent"] = segment_frame["relative_uplift"] * 100
    fig = px.bar(
        segment_frame,
        x="segment",
        y="relative_percent",
        color="relative_percent",
        color_continuous_scale=["#D9485F", "#E7EDF2", "#12B886"],
        color_continuous_midpoint=0,
        text=segment_frame["relative_percent"].map(lambda x: f"{x:+.2f}%"),
    )
    fig.update_layout(
        title="CVR treatment effect by pre-specified segment",
        xaxis_title=None,
        yaxis_title="Relative uplift (%)",
        coloraxis_showscale=False,
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    st.plotly_chart(fig, width="stretch")
    st.dataframe(
        segment_frame[
            [
                "segment",
                "control_users",
                "treatment_users",
                "control",
                "treatment",
                "relative_uplift",
                "net_rpu_relative_uplift",
                "net_aov_relative_uplift",
                "ci_low",
                "ci_high",
                "adjusted_p_value",
            ]
        ],
        width="stretch",
    )

with quality_tab:
    st.subheader("Trust gates")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("SRM status", srm["status"])
    col2.metric("SRM p-value", f"{srm['p_value']:.4f}")
    col3.metric(
        "A/A false-positive rate",
        f"{aa['false_positive_rate']:.1%}",
        aa["status"],
    )
    col4.metric(
        "Sample adequacy",
        power["sample_adequacy"],
        f"{power['actual_total_users']:,} / {power['required_total_users']:,}",
    )

    balance_chart = balance.copy()
    balance_chart["absolute_smd"] = balance_chart["standardized_mean_difference"].abs()
    fig = px.bar(
        balance_chart,
        x="absolute_smd",
        y="covariate",
        orientation="h",
        color="status",
        color_discrete_map={"PASS": "#12B886", "REVIEW": "#D9485F"},
    )
    fig.add_vline(x=0.10, line_dash="dash", line_color="#D9485F")
    fig.update_layout(
        title="Pre-experiment covariate balance",
        xaxis_title="Absolute standardized mean difference",
        yaxis_title=None,
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    st.plotly_chart(fig, width="stretch")

with monitoring_tab:
    metric = st.selectbox("Daily metric", ["cvr", "rpu", "revenue", "dau", "cart_rate"])
    daily["event_date"] = pd.to_datetime(daily["event_date"])
    fig = px.line(daily, x="event_date", y=metric, markers=True)
    fig.update_traces(line_color="#12B886")
    fig.update_layout(
        title=f"Daily {metric.upper()}",
        xaxis_title=None,
        yaxis_title=metric.upper(),
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    st.plotly_chart(fig, width="stretch")
    alerts = monitoring.loc[monitoring["alert"].astype(bool)]
    st.subheader("Anomaly alerts")
    if alerts.empty:
        st.success("No KPI breached the configured |z| ≥ 3 threshold.")
    else:
        st.dataframe(alerts, width="stretch")

st.caption(
    "Methodological demonstration only. Assignment, treatment effects, and coupon costs are "
    "simulated; "
    "the underlying events are from a public e-commerce behavior dataset."
)
