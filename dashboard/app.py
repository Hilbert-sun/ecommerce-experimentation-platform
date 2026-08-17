"""Streamlit decision dashboard for the semi-synthetic experiments."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ecommerce_experiment.metrics import interactive_decision_status

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "dashboard"
POSITIVE = "#168B6B"
NEGATIVE = "#C93F4D"
NEUTRAL = "#778597"
COLORS = {"control": NEUTRAL, "treatment": POSITIVE}
METRIC_LABELS = {
    "cvr": "CVR",
    "cart_rate": "Cart Rate",
    "gross_rpu": "Gross RPU",
    "net_rpu": "Net RPU",
    "gross_aov": "Gross AOV",
    "net_aov": "Net AOV",
}


st.set_page_config(
    page_title="Experiment Decision Center",
    page_icon="◫",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
    <style>
    .stApp {{background: #F5F7FA; color: #172B4D;}}
    [data-testid="stSidebar"] {{background: #12263A;}}
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] p {{color: #F7FAFC !important;}}
    [data-testid="stSidebar"] [data-baseweb="select"] * {{color: #12263A !important;}}
    [data-testid="stSidebar"] [data-baseweb="select"] svg {{fill: #52616B !important;}}
    [data-testid="stSidebar"] input[role="combobox"] {{
        color: #12263A !important; -webkit-text-fill-color: #12263A !important;
    }}
    .block-container {{padding-top: 3.2rem; max-width: 1440px;}}
    .eyebrow {{color: {POSITIVE}; font-size: 0.78rem; font-weight: 800;
              letter-spacing: 0.12em; text-transform: uppercase;}}
    .hero-title {{font-size: 2.25rem; font-weight: 780; color: #12263A;
                 letter-spacing: -0.035em; margin: 0.25rem 0 0.4rem 0;}}
    .hero-copy {{color: #5C6B7A; max-width: 820px; margin-bottom: 1.25rem;}}
    .decision {{border-radius: 14px; padding: 1.05rem 1.25rem; margin: 0.5rem 0 1.25rem;
               border: 1px solid #D9E2EC; background: white; border-left-width: 6px;}}
    .decision.launch {{border-left-color: {POSITIVE};}}
    .decision.limited {{border-left-color: {NEUTRAL};}}
    .decision.stop {{border-left-color: {NEGATIVE};}}
    .decision-kicker {{font-size: 0.72rem; font-weight: 800; letter-spacing: .1em;
                      text-transform: uppercase; color: #718096;}}
    .decision-title {{margin: 0.12rem 0 0.25rem; color: #12263A; font-size: 1.45rem;
                     font-weight: 780;}}
    .decision p {{margin: 0; color: #52616B;}}
    .decision-evidence {{font-size: .84rem; margin-top: .45rem !important;
                        color: #718096 !important;}}
    [data-testid="stMetric"] {{background: white; border: 1px solid #E4EAF0;
                              border-radius: 12px; padding: 1rem;}}
    [data-testid="stMetricLabel"] {{color: #607080;}}
    [data-testid="stMetricValue"] {{color: #12263A;}}
    .signal-card {{background: white; border: 1px solid #E4EAF0; border-radius: 12px;
                  padding: .95rem 1rem; min-height: 142px; border-top-width: 4px;}}
    .signal-card.positive {{border-top-color: {POSITIVE};}}
    .signal-card.negative {{border-top-color: {NEGATIVE};}}
    .signal-card.neutral {{border-top-color: {NEUTRAL};}}
    .signal-title {{font-size: .78rem; font-weight: 760; color: #607080;}}
    .signal-value {{font-size: 1.35rem; font-weight: 780; color: #12263A; margin: .28rem 0;}}
    .signal-verdict {{font-size: .78rem; font-weight: 800; text-transform: uppercase;}}
    .signal-card.positive .signal-verdict {{color: {POSITIVE};}}
    .signal-card.negative .signal-verdict {{color: {NEGATIVE};}}
    .signal-card.neutral .signal-verdict {{color: {NEUTRAL};}}
    .signal-detail {{font-size: .77rem; color: #718096; margin-top: .18rem;}}
    .method-note {{font-size: 0.82rem; color: #5F6F7F; background: #EAF0F4;
                  border-radius: 8px; padding: 0.78rem 0.9rem;}}
    .quality-pass {{font-size: .9rem; color: #176B57; background: #E7F5EF;
                   border: 1px solid #BDE5D7; border-radius: 10px; padding: .85rem 1rem;}}
    .alert-card {{background: #FFF5F5; border: 1px solid #F2C8CD; border-left: 5px solid {NEGATIVE};
                 border-radius: 10px; padding: .95rem 1.05rem;}}
    .alert-card h4 {{color: #8B2635; margin: 0 0 .3rem;}}
    .alert-card p {{color: #65454A; margin: .18rem 0;}}
    .sidebar-label {{font-size: .68rem; color: #9FB3C8; letter-spacing: .12em;
                    text-transform: uppercase; font-weight: 800; margin-top: .15rem;}}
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
        "segment_effects.csv",
        "covariate_balance.csv",
        "cuped.csv",
        "daily_arm_metrics.csv",
        "monitoring.csv",
        "power_analysis.json",
        "srm.json",
        "aa_test.json",
    ]
    missing = [name for name in required if not (DATA_DIR / name).exists()]
    if missing:
        st.error("Dashboard exports are missing. Run the ETL and analysis commands in the README.")
        st.code("python spark/pyspark_pipeline.py\npython scripts/run_analysis.py")
        st.stop()


def scenario_label(value: str) -> str:
    return value.replace("_", " ").title()


def format_value(metric: str, value: float) -> str:
    if metric in {"cvr", "cart_rate"}:
        return f"{value:.2%}"
    if metric == "users":
        return f"{value:,.0f}"
    return f"{value:,.2f}"


def signal_card(title: str, value: str, verdict: str, detail: str, tone: str) -> None:
    st.markdown(
        f'<div class="signal-card {tone}"><div class="signal-title">{title}</div>'
        f'<div class="signal-value">{value}</div><div class="signal-verdict">{verdict}</div>'
        f'<div class="signal-detail">{detail}</div></div>',
        unsafe_allow_html=True,
    )


def effect_ci_chart(frame: pd.DataFrame) -> go.Figure:
    labels = {"cvr": "CVR", "net_rpu": "Net RPU", "net_aov": "Net AOV"}
    chart = frame.copy()
    chart["label"] = chart["test"].map(labels)
    chart["low"] = chart.apply(
        lambda row: row.get("ci_low") if row["test"] == "cvr" else row.get("bootstrap_ci_low"),
        axis=1,
    )
    chart["high"] = chart.apply(
        lambda row: row.get("ci_high") if row["test"] == "cvr" else row.get("bootstrap_ci_high"),
        axis=1,
    )
    chart["tone"] = chart["absolute_uplift"].map(
        lambda value: POSITIVE if value > 0 else NEGATIVE if value < 0 else NEUTRAL
    )
    fig = go.Figure()
    for _, row in chart.iterrows():
        fig.add_trace(
            go.Scatter(
                x=[row["absolute_uplift"]],
                y=[row["label"]],
                mode="markers",
                marker={"size": 11, "color": row["tone"]},
                error_x={
                    "type": "data",
                    "symmetric": False,
                    "array": [row["high"] - row["absolute_uplift"]],
                    "arrayminus": [row["absolute_uplift"] - row["low"]],
                    "color": row["tone"],
                    "thickness": 2,
                },
                hovertemplate=f"{row['label']}<br>Difference: %{{x:.4f}}<extra></extra>",
                showlegend=False,
            )
        )
    fig.add_vline(x=0, line_dash="dash", line_color=NEUTRAL)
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


def guardrail_signal(row: pd.Series, floor: float) -> tuple[str, str, str]:
    margin = float(row["control"]) * floor
    if float(row["bootstrap_ci_high"]) < margin:
        return "FAIL", "95% CI is wholly below the tolerance", "negative"
    if float(row["relative_uplift"]) < floor:
        return "FAIL", "Point estimate is below the tolerance", "negative"
    if float(row["bootstrap_ci_low"]) >= margin:
        return "PASS", "95% CI clears the tolerance", "positive"
    return "UNCERTAIN", "Point estimate passes; 95% CI crosses the tolerance", "neutral"


def anomaly_value(metric: str, value: float) -> str:
    if metric in {"cvr", "cart_rate"}:
        return f"{value:.2%}"
    if metric == "dau":
        return f"{value:,.0f}"
    return f"{value:,.2f}"


require_exports()

summary = load_csv("metric_summary.csv")
uplifts = load_csv("metric_uplifts.csv")
inference = load_csv("inference.csv")
segments = load_csv("segment_effects.csv")
balance = load_csv("covariate_balance.csv")
cuped = load_csv("cuped.csv")
daily_arm = load_csv("daily_arm_metrics.csv")
monitoring = load_csv("monitoring.csv")
power = load_json("power_analysis.json")
srm = load_json("srm.json")
aa = load_json("aa_test.json")

scenario_options = list(summary["scenario"].unique())
default_scenario_index = (
    scenario_options.index("personalized_coupon")
    if "personalized_coupon" in scenario_options
    else 0
)
with st.sidebar:
    st.markdown("## Experiment Control")
    st.markdown('<div class="sidebar-label">Scenario</div>', unsafe_allow_html=True)
    scenario = st.selectbox(
        "Scenario",
        scenario_options,
        index=default_scenario_index,
        format_func=scenario_label,
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown('<div class="sidebar-label">Decision rules</div>', unsafe_allow_html=True)
    alpha = st.selectbox(
        "Significance level (α)",
        [0.01, 0.05, 0.10],
        index=1,
        format_func=lambda value: f"{value:.0%}",
    )
    net_rpu_floor_pct = st.slider("Net RPU tolerance", -25, 0, -5, 1, format="%d%%")
    net_aov_floor_pct = st.slider("Net AOV tolerance", -30, 0, -5, 1, format="%d%%")
    net_rpu_floor = net_rpu_floor_pct / 100
    net_aov_floor = net_aov_floor_pct / 100
    st.caption("Tolerances are the largest acceptable relative declines versus control.")
    st.divider()
    st.markdown('<div class="sidebar-label">Design</div>', unsafe_allow_html=True)
    st.caption("Randomization unit · user_id")
    st.caption("Allocation · 50% / 50%")
    st.caption("Primary metric · CVR")
    st.caption(f"Inference · two-sided, α = {alpha:.0%}")
    st.divider()
    st.markdown('<div class="sidebar-label">Data</div>', unsafe_allow_html=True)
    st.caption("Public behavioral events")
    st.caption("Simulated assignment, coupon effects, and costs")

scenario_summary = summary.loc[summary["scenario"].eq(scenario)].set_index("arm")
scenario_uplifts = uplifts.loc[uplifts["scenario"].eq(scenario)].set_index("metric")
scenario_inference = inference.loc[inference["scenario"].eq(scenario)]
cvr_row = scenario_inference.loc[scenario_inference["test"].eq("cvr")].iloc[0]
rpu_row = scenario_inference.loc[scenario_inference["test"].eq("net_rpu")].iloc[0]
aov_row = scenario_inference.loc[scenario_inference["test"].eq("net_aov")].iloc[0]
quality_pass = (
    srm["status"] == "PASS"
    and aa["status"] == "PASS"
    and power["sample_adequacy"] == "PASS"
    and balance["status"].eq("PASS").all()
)
decision_status, decision_rationale = interactive_decision_status(
    cvr_p_value=float(cvr_row["p_value"]),
    cvr_absolute_uplift=float(cvr_row["absolute_uplift"]),
    net_rpu_relative_uplift=float(rpu_row["relative_uplift"]),
    net_aov_relative_uplift=float(aov_row["relative_uplift"]),
    net_rpu_control=float(rpu_row["control"]),
    net_rpu_ci_low=float(rpu_row["bootstrap_ci_low"]),
    net_rpu_ci_high=float(rpu_row["bootstrap_ci_high"]),
    net_aov_control=float(aov_row["control"]),
    net_aov_ci_low=float(aov_row["bootstrap_ci_low"]),
    net_aov_ci_high=float(aov_row["bootstrap_ci_high"]),
    net_rpu_relative_floor=net_rpu_floor,
    net_aov_relative_floor=net_aov_floor,
    alpha=alpha,
    quality_pass=quality_pass,
)
decision_class = {
    "LAUNCH": "launch",
    "LIMITED ROLLOUT": "limited",
    "DO NOT LAUNCH": "stop",
}[decision_status]

st.markdown(
    '<div class="eyebrow">Growth analytics · decision workspace</div>',
    unsafe_allow_html=True,
)
st.markdown(
    f'<div class="hero-title">{scenario_label(scenario)} Experiment</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="hero-copy">A decision-first view of experiment validity, incremental growth, '
    "commercial guardrails, heterogeneous effects, and operating health.</div>",
    unsafe_allow_html=True,
)
st.markdown(
    f'<div class="decision {decision_class}"><div class="decision-kicker">Recommended action</div>'
    f'<div class="decision-title">{decision_status}</div><p>{decision_rationale}</p>'
    f'<p class="decision-evidence">CVR {float(cvr_row["relative_uplift"]):+.2%} '
    f"(p={float(cvr_row['p_value']):.3g}) · Net RPU {float(rpu_row['relative_uplift']):+.2%} "
    f"vs {net_rpu_floor:+.0%} floor · Net AOV {float(aov_row['relative_uplift']):+.2%} "
    f"vs {net_aov_floor:+.0%} floor</p></div>",
    unsafe_allow_html=True,
)

overview_tab, effects_tab, segments_tab, quality_tab, monitoring_tab = st.tabs(
    ["Executive overview", "Effects", "Segments", "Experiment quality", "Monitoring"]
)

with overview_tab:
    control = scenario_summary.loc["control"]
    treatment = scenario_summary.loc["treatment"]
    cvr_delta = float(scenario_uplifts.loc["cvr", "relative_uplift"])
    net_rpu_delta = float(scenario_uplifts.loc["net_rpu", "relative_uplift"])
    net_aov_delta = float(scenario_uplifts.loc["net_aov", "relative_uplift"])
    discount = float(treatment["discount_per_user"])

    columns = st.columns(4)
    columns[0].metric("Treatment CVR", f"{treatment['cvr']:.2%}", f"{cvr_delta:+.2%} relative")
    columns[1].metric("Treatment Net RPU", f"{treatment['net_rpu']:.2f}", f"{net_rpu_delta:+.2%}")
    columns[2].metric("Treatment Net AOV", f"{treatment['net_aov']:.2f}", f"{net_aov_delta:+.2%}")
    columns[3].metric("Discount / User", f"{discount:.2f}")

    left, right = st.columns([1.35, 1])
    with left:
        relative_chart = scenario_uplifts.loc[
            scenario_uplifts.index.isin(["cvr", "gross_rpu", "net_rpu", "net_aov"])
        ].reset_index()
        relative_chart["relative_percent"] = relative_chart["relative_uplift"] * 100
        relative_chart["direction"] = relative_chart["relative_uplift"].map(
            lambda value: "Positive" if value > 0 else "Harmful" if value < 0 else "Neutral"
        )
        relative_chart["metric_label"] = relative_chart["metric"].map(METRIC_LABELS)
        fig = px.bar(
            relative_chart,
            x="relative_percent",
            y="metric_label",
            orientation="h",
            color="direction",
            color_discrete_map={"Positive": POSITIVE, "Harmful": NEGATIVE, "Neutral": NEUTRAL},
            text=relative_chart["relative_percent"].map(lambda value: f"{value:+.2f}%"),
            category_orders={"metric_label": ["Net AOV", "Net RPU", "Gross RPU", "CVR"]},
        )
        fig.update_layout(
            title="Relative effect by decision metric",
            xaxis_title="Relative uplift (%)",
            yaxis_title=None,
            showlegend=False,
            height=360,
            margin={"l": 10, "r": 20, "t": 55, "b": 30},
            plot_bgcolor="white",
            paper_bgcolor="white",
        )
        st.plotly_chart(fig, width="stretch")
    with right:
        st.plotly_chart(effect_ci_chart(scenario_inference), width="stretch")

    st.markdown(
        f'<div class="method-note"><b>Dynamic decision contract:</b> CVR must improve at '
        f"α = {alpha:.0%}. Net RPU and Net AOV point estimates must stay above their selected "
        "tolerances. LAUNCH also requires both 95% bootstrap lower bounds to clear those floors; "
        "otherwise the recommendation is LIMITED ROLLOUT.</div>",
        unsafe_allow_html=True,
    )

with effects_tab:
    st.subheader("Business Metric Decision Summary")
    effect_columns = st.columns(4)
    with effect_columns[0]:
        cvr_positive = float(cvr_row["absolute_uplift"]) > 0 and float(cvr_row["p_value"]) < alpha
        signal_card(
            "CVR",
            f"{float(cvr_row['relative_uplift']):+.2%}",
            "PASS" if cvr_positive else "FAIL",
            f"p={float(cvr_row['p_value']):.3g} vs α={alpha:.0%}",
            "positive" if cvr_positive else "negative",
        )
    with effect_columns[1]:
        gross_delta = float(scenario_uplifts.loc["gross_rpu", "relative_uplift"])
        signal_card(
            "Gross RPU",
            f"{gross_delta:+.2%}",
            "POSITIVE" if gross_delta > 0 else "HARMFUL",
            "Supporting business metric; no launch gate",
            "positive" if gross_delta > 0 else "negative",
        )
    with effect_columns[2]:
        verdict, detail, tone = guardrail_signal(rpu_row, net_rpu_floor)
        signal_card("Net RPU", f"{float(rpu_row['relative_uplift']):+.2%}", verdict, detail, tone)
    with effect_columns[3]:
        verdict, detail, tone = guardrail_signal(aov_row, net_aov_floor)
        signal_card("Net AOV", f"{float(aov_row['relative_uplift']):+.2%}", verdict, detail, tone)

    st.subheader("Arm-level metrics")
    display_metrics = ["users", "cvr", "cart_rate", "gross_rpu", "net_rpu", "gross_aov", "net_aov"]
    metric_rows = []
    for metric_name in display_metrics:
        control_value = float(scenario_summary.loc["control", metric_name])
        treatment_value = float(scenario_summary.loc["treatment", metric_name])
        metric_rows.append(
            {
                "Metric": METRIC_LABELS.get(metric_name, metric_name.title()),
                "Control": format_value(metric_name, control_value),
                "Treatment": format_value(metric_name, treatment_value),
                "Absolute Uplift": format_value(metric_name, treatment_value - control_value),
                "Relative Uplift": (
                    "—"
                    if metric_name == "users"
                    else f"{(treatment_value - control_value) / abs(control_value):+.2%}"
                ),
            }
        )
    st.dataframe(pd.DataFrame(metric_rows), width="stretch", hide_index=True)

    col1, col2, col3 = st.columns(3)
    col1.metric("CVR p-value", f"{float(cvr_row['p_value']):.4g}")
    col2.metric(
        "Net RPU bootstrap CI",
        f"[{float(rpu_row['bootstrap_ci_low']):.3f}, {float(rpu_row['bootstrap_ci_high']):.3f}]",
    )
    col3.metric(
        "Net AOV bootstrap CI",
        f"[{float(aov_row['bootstrap_ci_low']):.3f}, {float(aov_row['bootstrap_ci_high']):.3f}]",
    )

    scenario_cuped = cuped.loc[cuped["scenario"].eq(scenario)].iloc[0]
    st.subheader("CUPED variance reduction")
    col1, col2, col3 = st.columns(3)
    col1.metric("Raw variance", f"{scenario_cuped['raw_variance']:,.2f}")
    col2.metric("CUPED variance", f"{scenario_cuped['cuped_variance']:,.2f}")
    col3.metric("Variance reduction", f"{scenario_cuped['variance_reduction']:.2%}")
    st.markdown(
        '<div class="method-note">CUPED uses pre-period revenue to reduce Net RPU variance. '
        "The adjusted estimate is a precision check; it does not replace the primary CVR "
        "test.</div>",
        unsafe_allow_html=True,
    )

with segments_tab:
    segment_type = st.radio(
        "Segment definition",
        ["customer_type", "value_segment", "activity_segment"],
        horizontal=True,
        format_func=scenario_label,
    )
    segment_frame = segments.loc[
        segments["scenario"].eq(scenario) & segments["segment_type"].eq(segment_type)
    ].copy()
    segment_frame["relative_percent"] = segment_frame["relative_uplift"] * 100
    segment_frame["direction"] = segment_frame["relative_uplift"].map(
        lambda value: "Positive" if value > 0 else "Harmful" if value < 0 else "Neutral"
    )
    fig = px.bar(
        segment_frame,
        x="segment",
        y="relative_percent",
        color="direction",
        color_discrete_map={"Positive": POSITIVE, "Harmful": NEGATIVE, "Neutral": NEUTRAL},
        text=segment_frame["relative_percent"].map(lambda value: f"{value:+.2f}%"),
    )
    fig.update_layout(
        title="CVR treatment effect by pre-specified segment",
        xaxis_title=None,
        yaxis_title="Relative uplift (%)",
        showlegend=False,
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    st.plotly_chart(fig, width="stretch")

    st.subheader("Key insights")
    strongest = segment_frame.loc[segment_frame["relative_uplift"].idxmax()]
    weakest = segment_frame.loc[segment_frame["relative_uplift"].idxmin()]
    constrained = segment_frame.loc[
        (segment_frame["net_rpu_relative_uplift"] < net_rpu_floor)
        | (segment_frame["net_aov_relative_uplift"] < net_aov_floor)
    ]
    insight_columns = st.columns(3)
    with insight_columns[0]:
        signal_card(
            "Strongest CVR response",
            scenario_label(str(strongest["segment"])),
            f"{float(strongest['relative_uplift']):+.2%}",
            f"Adjusted p={float(strongest['adjusted_p_value']):.3g}",
            "positive" if float(strongest["relative_uplift"]) > 0 else "neutral",
        )
    with insight_columns[1]:
        weakest_tone = "negative" if float(weakest["relative_uplift"]) < 0 else "neutral"
        signal_card(
            "Weakest CVR response",
            scenario_label(str(weakest["segment"])),
            f"{float(weakest['relative_uplift']):+.2%}",
            "Use caution when targeting this cohort",
            weakest_tone,
        )
    with insight_columns[2]:
        constraint_tone = "negative" if len(constrained) else "positive"
        signal_card(
            "Commercial constraints",
            f"{len(constrained)} of {len(segment_frame)} segments",
            "REVIEW" if len(constrained) else "PASS",
            "Net RPU or Net AOV point estimate below a selected tolerance",
            constraint_tone,
        )

    compact = segment_frame[
        [
            "segment",
            "control_users",
            "treatment_users",
            "control",
            "treatment",
            "relative_uplift",
            "ci_low",
            "ci_high",
            "net_rpu_relative_uplift",
        ]
    ].rename(
        columns={
            "segment": "Segment",
            "control_users": "Control Users",
            "treatment_users": "Treatment Users",
            "control": "Control CVR",
            "treatment": "Treatment CVR",
            "relative_uplift": "Relative Uplift",
            "ci_low": "95% CI Low",
            "ci_high": "95% CI High",
            "net_rpu_relative_uplift": "Net RPU Uplift",
        }
    )
    percentage_columns = [
        "Control CVR",
        "Treatment CVR",
        "Relative Uplift",
        "95% CI Low",
        "95% CI High",
        "Net RPU Uplift",
    ]
    st.dataframe(
        compact.style.format({column: "{:.2%}" for column in percentage_columns}),
        width="stretch",
        hide_index=True,
    )
    with st.expander("View detailed segment statistics"):
        st.dataframe(
            segment_frame.drop(columns=["relative_percent", "direction"]),
            width="stretch",
            hide_index=True,
        )

with quality_tab:
    st.subheader("Trust gates")
    quality_columns = st.columns(4)
    quality_items = [
        ("SRM", f"p={srm['p_value']:.4f}", srm["status"], "Observed allocation vs 50 / 50"),
        (
            "A/A simulation",
            f"{aa['false_positive_rate']:.1%}",
            aa["status"],
            "False-positive rate within the 2%–8% acceptance interval",
        ),
        (
            "Sample adequacy",
            f"{power['actual_total_users']:,} users",
            power["sample_adequacy"],
            f"{power['required_total_users']:,} required for the configured MDE",
        ),
        (
            "Overall validity",
            "4 / 4 gates" if quality_pass else "Review required",
            "PASS" if quality_pass else "FAIL",
            "SRM, A/A, sample adequacy, and covariate balance",
        ),
    ]
    for column, (title, value, status, detail) in zip(quality_columns, quality_items, strict=True):
        with column:
            signal_card(
                title, value, status, detail, "positive" if status == "PASS" else "negative"
            )

    balance_table = balance.copy()
    balance_table["Absolute SMD"] = balance_table["standardized_mean_difference"].abs()
    all_balanced = bool(balance_table["Absolute SMD"].lt(0.10).all())
    st.markdown(
        f'<div class="quality-pass"><b>Pre-experiment Covariate Balance: '
        f"{'PASS' if all_balanced else 'REVIEW'}.</b> "
        f"{'All' if all_balanced else 'Not all'} absolute standardized mean differences are "
        "below 0.10.</div>",
        unsafe_allow_html=True,
    )
    compact_balance = balance_table[["covariate", "Absolute SMD", "status"]].rename(
        columns={"covariate": "Covariate", "status": "Status"}
    )
    st.dataframe(
        compact_balance.style.format({"Absolute SMD": "{:.4f}"}),
        width="stretch",
        hide_index=True,
    )

with monitoring_tab:
    metric_options = {"CVR": "cvr", "Cart Rate": "cart_rate", "Gross RPU": "gross_rpu"}
    selected_label = st.selectbox("Daily operational metric", list(metric_options))
    selected_metric = metric_options[selected_label]
    daily_chart = daily_arm.copy()
    daily_chart["event_date"] = pd.to_datetime(daily_chart["event_date"])
    fig = px.line(
        daily_chart,
        x="event_date",
        y=selected_metric,
        color="arm",
        markers=True,
        color_discrete_map=COLORS,
        category_orders={"arm": ["control", "treatment"]},
        labels={"arm": "Randomized arm", selected_metric: selected_label, "event_date": "Date"},
    )
    fig.update_layout(
        title=f"Daily {selected_label}: Control vs Treatment",
        xaxis_title=None,
        yaxis_title=selected_label,
        legend_title_text=None,
        plot_bgcolor="white",
        paper_bgcolor="white",
        hovermode="x unified",
    )
    if selected_metric in {"cvr", "cart_rate"}:
        fig.update_yaxes(tickformat=".1%")
    st.plotly_chart(fig, width="stretch")
    st.markdown(
        '<div class="method-note"><b>Interpretation:</b> these lines use observed events joined '
        "to randomized assignment and are operational balance diagnostics. Scenario effects and "
        "coupon costs were simulated at user-period level, so they are intentionally not assigned "
        "to individual dates.</div>",
        unsafe_allow_html=True,
    )

    alerts = monitoring.loc[monitoring["alert"].astype(bool)].copy()
    st.subheader("Anomaly alerts")
    if alerts.empty:
        st.success("No KPI breached the configured |z| ≥ 3 threshold.")
    else:
        alert = alerts.iloc[0]
        alert_metric = str(alert["metric"])
        alert_title = METRIC_LABELS.get(alert_metric, alert_metric.upper())
        st.markdown(
            f'<div class="alert-card"><h4>{alert_title} anomaly · {alert["date"]}</h4>'
            f"<p><b>Actual:</b> {anomaly_value(alert_metric, float(alert['actual_value']))} · "
            f"<b>Expected:</b> {anomaly_value(alert_metric, float(alert['expected_value']))} · "
            f"<b>z-score:</b> {float(alert['z_score']):+.2f}</p>"
            "<p>This is an operational investigation signal, not evidence of a treatment "
            "effect.</p></div>",
            unsafe_allow_html=True,
        )
        with st.expander("View alert details"):
            st.dataframe(alerts, width="stretch", hide_index=True)

st.caption(
    "Methodological demonstration only. Assignment, treatment effects, and coupon costs are "
    "simulated; the underlying events are from a public e-commerce behavior dataset. Gross AOV "
    "and Net AOV use purchase sessions as order proxies."
)
