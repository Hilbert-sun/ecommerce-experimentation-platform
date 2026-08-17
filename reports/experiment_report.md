# Experiment Analysis Report

> Treatment assignment, treatment effects, and coupon costs are simulated on top of
> real public e-commerce behavior data. Results demonstrate methodology and are not
> evidence from a production experiment.

## Data and design

- Clean sampled events: 5,099,262
- Distinct sampled users: 361,797
- Empirical baseline CVR: 9.40%
- MDE: 5.0% relative
- Required total sample: 123,670
- Actual analysis sample: 163,858 (PASS)
- SRM check: PASS (p=0.3738)
- Repeated A/A false-positive rate: 6.5% across 200 runs (PASS)

## Scenario decisions

| Scenario | Decision | Rationale |
|---|---|---|
| aggressive_discount | DO NOT LAUNCH | Net revenue per user deteriorated despite the CVR result. |
| personalized_coupon | LIMITED ROLLOUT | Point estimates pass, but uncertainty does not rule out material guardrail harm. |

## Primary and business effects

### aggressive_discount

- CVR relative uplift: 21.40%
- CVR absolute 95% CI: [1.73%, 2.32%]
- Two-sided p-value: 7.656e-41
- Net RPU relative uplift: -14.38%
- Bootstrap difference CI: [-11.0306, -3.7987]
- Net order-proxy value relative uplift: -26.25%
- Cluster-bootstrap difference CI: [-122.7525, -83.0671]
### personalized_coupon

- CVR relative uplift: 9.22%
- CVR absolute 95% CI: [0.58%, 1.16%]
- Two-sided p-value: 3.294e-09
- Net RPU relative uplift: 4.10%
- Bootstrap difference CI: [-1.8467, 6.1469]
- Net order-proxy value relative uplift: -2.97%
- Cluster-bootstrap difference CI: [-33.6573, 10.1073]

## Pre-specified segment evidence

- **New users:** CVR +15.89%, net RPU +12.72%, and net order-proxy value -0.76% relative to control.
- **Existing users:** CVR +5.10%, net RPU -0.06%, and net order-proxy value -3.88% relative to control.

## Recommendation

- Do not launch the aggressive-discount strategy; its conversion gain does not compensate for the measured net commercial harm.
- Do not roll the personalized coupon out globally. Use a limited new-user rollout with a persistent holdout, because new users show the strongest point estimates while the overall order-value interval still crosses the guardrail.
- Power the follow-up for net RPU and net order-proxy value non-inferiority; treat current segment results as exploratory rather than confirmatory.

## CUPED

- **aggressive_discount:** variance reduction 19.61%; adjusted treatment effect -7.3828.
- **personalized_coupon:** variance reduction 20.43%; adjusted treatment effect 2.0715.

## KPI monitoring

- **2019-10-28 · cart_rate:** actual 0.0466 vs trailing expectation 0.0882 (z=-15.22).
- Treat the alert as a prompt for instrumentation and operational investigation, not proof of a causal incident.

## Interpretation constraints

- A purchase session is used as an order proxy because the source has no order ID.
- Net revenue subtracts simulated coupon cost; it is not accounting profit.
- Segment analyses are pre-specified but remain exploratory; Benjamini-Hochberg adjusted p-values are reported.
- The decision rule requires a positive significant CVR effect without point-estimate guardrail harm; interval uncertainty against the -5% floors limits the rollout scope.
