# Resume-ready project entry

## Personalized Coupon Experimentation & Growth Analytics Platform

**Python · SQL · PySpark · Streamlit · A/B Testing**

- Built a memory-conscious PySpark pipeline over 5.10M public e-commerce events, including
  deterministic user sampling, validation, 30-minute session reconstruction, leakage-safe
  pre-period features, and user-level experiment metrics for 163.9K exposed users.
- Developed a reproducible semi-synthetic experimentation framework covering MDE and power
  analysis, user-level randomization, repeated A/A tests, SRM and covariate balance checks,
  two-proportion tests, Welch inference, and 500-run user-cluster bootstrap intervals.
- Evaluated personalized-coupon and aggressive-discount scenarios using CVR, net RPU, coupon
  cost, and order-value guardrails; translated a +9.22% CVR effect into a limited new-user
  rollout while rejecting a +21.40% CVR scenario whose net RPU fell 14.38%.
- Applied CUPED with pre-period revenue to reduce experiment-period net-revenue variance by
  20.43%, and pre-specified newness, value, and activity segments with false-discovery-rate
  adjustment to identify new users as the strongest follow-up cohort.
- Created SQL/Python metric-parity tests, trailing KPI anomaly monitoring, and an interactive
  Streamlit decision dashboard that connects experimental validity and uncertainty to rollout
  recommendations.

## Disclosure for interviews

The behavior events are real public data. Assignment, effects, and coupon cost are simulated and
clearly disclosed. The project demonstrates experimental design and decision analysis; it does
not claim that a real company ran the intervention.
