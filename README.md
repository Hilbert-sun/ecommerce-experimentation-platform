# Personalized Coupon Experimentation & Growth Analytics Platform

An end-to-end portfolio project that turns raw e-commerce events into an auditable product
experiment and an evidence-based rollout decision. The repository combines memory-conscious
PySpark ETL, SQL metric contracts, frequentist inference, CUPED variance reduction,
pre-specified segment analysis, KPI monitoring, and a Streamlit decision dashboard.

> **Transparency statement**
> The underlying behavior data is real public data from the REES46 multi-category store
> dataset. Treatment assignment, treatment effects, and coupon costs are simulated for
> methodological demonstration. This is not presented as a production experiment.

## Business question

Should an e-commerce platform launch a personalized coupon strategy when it may increase
purchase conversion but also create discount cost and reduce the value of each purchase?

The analysis compares two scenarios:

1. **Personalized coupon** — a targeted intervention with heterogeneous effects and coupon
   cost limited to incremental purchases.
2. **Aggressive discount** — a deliberate failed experiment that raises conversion while
   discounting existing purchases, demonstrating why statistical significance is not enough.

## Decision framework

| Role | Metric | Definition |
|---|---|---|
| Primary | User CVR | Purchasing exposed users / exposed users |
| Secondary | Gross RPU | Gross purchase revenue / exposed users |
| Secondary | Add-to-cart rate | Users with a cart event / exposed users |
| Guardrail | Net RPU | (Gross revenue − simulated coupon cost) / exposed users |
| Guardrail | Net AOV | Net revenue / purchase-session order proxies |
| Guardrail | Discount cost per user | Simulated coupon cost / exposed users |

The launch rule requires a statistically reliable positive CVR effect and tests net RPU and
Net AOV against a -5% non-inferiority floor. Point estimates that pass while a
bootstrap interval still crosses a guardrail support only a limited rollout. A purchase session
is clearly labelled as an **order proxy** because the source dataset has no `order_id`; therefore,
Gross AOV and Net AOV are purchase-session proxy metrics rather than accounting order metrics.

## Results at a glance

These are realized outputs from the configured semi-synthetic run—not production experiment
results.

| Scenario | CVR relative uplift | Net RPU | Net AOV | Decision |
|---|---:|---:|---:|---|
| Personalized coupon | +9.22% | +4.10% | -2.97% | Limited new-user rollout |
| Aggressive discount | +21.40% | -14.38% | -26.25% | Do not launch |

The personalized-coupon CVR difference is +0.87 percentage points (95% CI: +0.58 to +1.16,
two-sided p < 0.001). Its net RPU bootstrap difference interval is -1.85 to +6.15 monetary
units, and its order-proxy-value interval still crosses the configured guardrail. Pre-specified
segment analysis points to new users (CVR +15.89%, net RPU +12.72%) as the best follow-up cohort.
CUPED reduces net-revenue variance by 20.43% in this scenario. Monitoring also flags the
28 October cart-rate drop (z = -15.22) for instrumentation or operational investigation.

See the polished [`complete Word report`](reports/Ecommerce_Experimentation_Full_Report.docx),
the matching [`PDF report`](reports/Ecommerce_Experimentation_Full_Report.pdf), or
[`reports/experiment_report.md`](reports/experiment_report.md) for the generated concise summary.

![Streamlit experiment decision dashboard](docs/dashboard_preview.png)

The dashboard keeps five decision-focused views and provides interactive significance and
commercial-tolerance controls. It also includes business-signal cards, generated segment
insights, compact validity gates, Control-vs-Treatment daily operational monitoring, and a
single anomaly investigation card.

## Architecture

```mermaid
flowchart LR
    A["Kaggle event CSV"] --> B["PySpark validation and user sampling"]
    B --> C["30-minute session reconstruction"]
    C --> D["Pre-period covariates and experiment outcomes"]
    D --> E["User-level random assignment"]
    E --> F["Semi-synthetic treatment scenarios"]
    F --> G["SRM, balance, A/A and power checks"]
    G --> H["CVR, Welch, bootstrap and CUPED"]
    H --> I["Segment effects and decision rule"]
    I --> J["Streamlit decision dashboard"]
```

## Experiment design

- **Randomization unit:** `user_id`, preventing cross-arm contamination.
- **Allocation:** independent deterministic 50/50 assignment with a fixed seed.
- **Exposure:** at least one product view during the experiment period.
- **Pre-period:** 1–21 October 2019; used only for covariates and segmentation.
- **Experiment period:** 22–31 October 2019.
- **Primary test:** two-sided two-proportion z-test at α = 0.05.
- **Power:** 80%; sample size uses the empirical baseline and a 5% relative MDE.
- **Revenue inference:** Welch's t-test plus a memory-bounded user-cluster Poisson bootstrap.
- **CUPED:** net revenue per user adjusted with pre-period revenue.
- **Segments:** newness, pre-period value, and pre-period activity, defined before outcomes.
- **Multiplicity:** Benjamini-Hochberg adjusted p-values for exploratory segment results.

The same random assignment is used for both scenarios. Observed behavior is the untreated
baseline; only treatment users can receive an incremental synthetic conversion or coupon cost.
All simulation parameters are versioned in [`configs/project.yaml`](configs/project.yaml).

## Data

Source: [**eCommerce behavior data from a multi-category store**](https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store)
on Kaggle, published from the REES46 event stream. The configured pipeline downloads only
`2019-Oct.csv`.

The full month contains tens of millions of events. To run safely on an 8 GB Apple silicon
machine, the pipeline retains users whose stable Spark hash falls in 120 of 1,000 buckets,
yielding roughly five million events while preserving each selected user's journey. Processed
outputs use partitioned Parquet and Spark `DISK_ONLY` persistence.

Raw data is ignored by Git and must not be redistributed through this repository.

## Quick start

### 1. Prerequisites

- Python 3.11
- OpenJDK 17
- macOS example: `brew install openjdk@17`

### 2. Environment

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -e . --no-deps --no-build-isolation
```

### 3. Download and process data

```bash
.venv/bin/python scripts/download_data.py
JAVA_HOME=/opt/homebrew/opt/openjdk@17 .venv/bin/python spark/pyspark_pipeline.py
```

### 4. Analyze and verify SQL parity

```bash
.venv/bin/python scripts/run_analysis.py
.venv/bin/python scripts/run_sql_checks.py
```

### 5. Open the dashboard

```bash
.venv/bin/streamlit run dashboard/app.py
```

Or use the corresponding `make download`, `make etl`, `make analysis`, `make sql`, and
`make dashboard` commands.

## Quality checks

```bash
.venv/bin/ruff check src scripts spark dashboard tests
JAVA_HOME=/opt/homebrew/opt/openjdk@17 .venv/bin/pytest -q
```

The test suite covers deterministic assignment, control-arm immutability, scenario economics,
power analysis, SRM, CUPED, trailing anomaly logic, and a real local PySpark session.

## Repository layout

```text
├── configs/                  # Versioned design and simulation parameters
├── dashboard/                # Streamlit decision application
├── data/                     # Ignored raw, processed, and dashboard artifacts
├── docs/                     # Data contract and methodological notes
├── notebooks/                # Narrative analysis entry points
├── reports/                  # Measured experiment report
├── scripts/                  # Download, analysis, and SQL verification commands
├── spark/                    # PySpark command-line pipeline
├── sql/                      # Reusable metric and monitoring queries
├── src/ecommerce_experiment/ # Tested ETL, simulation, inference, and monitoring modules
└── tests/                    # Unit and Spark integration tests
```

## Outputs

After a successful run:

- `data/processed/events/` — cleaned, sampled, sessionized events
- `data/processed/experiment_cohort/` — one row per exposed user
- `data/processed/simulated_experiments.parquet` — user-level scenario outcomes
- `data/dashboard/` — compact CSV/JSON dashboard contracts
- `reports/experiment_report.md` — measured results and recommendations
- `reports/Ecommerce_Experimentation_Full_Report.docx` — polished complete analysis report
- `reports/Ecommerce_Experimentation_Full_Report.pdf` — matching fixed-layout report
- `docs/resume_bullets.md` — truthful, quantified resume bullets
- `docs/interview_guide.md` — concise experiment-methodology talking points

This repository includes the measured aggregate outputs used by the dashboard and report. Raw and
user-level data remain excluded from Git and can be regenerated from the documented pipeline.

## Limitations

- This is semi-synthetic; it validates an analysis workflow, not a real coupon's causal effect.
- The source has no exposure logging, order ID, quantity, refund, cost, or margin fields.
- A product view is used as exposure, and a purchase session is used as an order proxy.
- Net revenue subtracts simulated coupon cost but is not contribution margin or accounting profit.
- Segment estimates are exploratory even with false-discovery-rate adjustment.
- A 10-day experiment period is useful for demonstration but would not capture longer-term effects.

## Interview-ready questions

Suggested answers and project-specific examples are in
[`docs/interview_guide.md`](docs/interview_guide.md). Resume-ready project language is in
[`docs/resume_bullets.md`](docs/resume_bullets.md).

1. Why is randomization performed by user rather than event?
2. How does MDE trade off sensitivity against experiment cost and duration?
3. Why can SRM invalidate an otherwise significant result?
4. What does a two-sided p-value below 0.05 mean—and what does it not mean?
5. Why are user-cluster bootstrap intervals useful for skewed revenue and ratio metrics?
6. How can conversion improve while the launch decision remains negative?
7. Why can CUPED reduce variance without changing the estimand?
8. Which project results are real, which are simulated, and why does that distinction matter?

## License

Project code is released under the MIT License. Source data remains subject to the terms of its
Kaggle publisher and is not included here.

## V2 · Offline experiment audit

[Methods, assumptions and reproduction](docs/v2.md) · [Aggregate evidence](reports/v2/)

The original V1 analysis is preserved. V2 reuses its cohort and tests false launches,
heterogeneity, coupon leakage, and a simulated five-arm design. No coupon was served.
Run `make verify-v2` to review the saved outputs without raw data, or `make v2` after V1 ETL.


## V3 · Purchase propensity

[Time-based benchmark and reproduction](docs/v3.md) · [Results](reports/v3/)

At fixed 20% capacity XGBoost captured 43.42% of test-week buyers. This predicts observed purchasing, not incremental response to a coupon.


## V4 · Targeting and uplift

[Protocol, data and reproduction](docs/v4.md) · [Aggregate results](reports/v4/)

Compare a fixed-capacity response rule against five uplift estimators and random targeting.
A selected causal forest beats random targeting on the Criteo benchmark; it does not
establish an advantage over the response baseline. No live coupon was issued.


## V5 · Deep uplift

[Methods and reproduction](docs/v5.md) · [Aggregate evidence](reports/v5/)

A three-seed DragonNet ensemble did not establish a gain over V4's causal forest at the original 20% quota. A follow-up on a disjoint Criteo sample found an advantage for visits at 10% capacity. There is no evidence here of realized coupon profit.


## V6 · Coupon allocation with a hard reservation cap

[Methods and reproduction](docs/v6.md) · [Aggregate results](reports/v6/)

Allocate no coupon or one 5/10/20-unit coupon per visitor. A mixed-integer solution
maximizes a scenario objective under contact and face-value ceilings. A maximin
variant tests exposure to alternative assumptions. This is an offline simulation,
not evidence of realized incremental profit.

