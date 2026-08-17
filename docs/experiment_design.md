# Pre-analysis experiment design

This document freezes the analytical choices before scenario results are calculated.

## Estimand

The primary estimand is the intention-to-treat difference in user purchase conversion among
users with at least one product view in the experiment period. Secondary estimands include
differences in gross and net revenue per exposed user. Assignment is at user level.

## Hypotheses

- Null: treatment CVR equals control CVR.
- Alternative: treatment CVR differs from control CVR.
- Significance level: 0.05, two-sided.
- Target power: 0.80.
- Minimum detectable effect: 5% relative to the empirical baseline CVR.

A two-sided primary test is used because detecting harm is relevant to the launch decision.

## Trust gates

1. SRM uses a chi-square goodness-of-fit test and fails at p < 0.001.
2. Absolute standardized mean differences below 0.10 indicate acceptable covariate balance.
3. A repeated A/A suite checks whether the implemented test produces an approximately 5%
   false-positive rate under null assignments.
4. Pre-period features are constructed strictly before the experiment start timestamp.

If an assignment trust gate fails, effect estimates are reported as invalid rather than used
for a launch decision.

## Continuous metrics

Revenue is zero-inclusive at user level for RPU. Welch's t-test is reported because it targets
the difference in means and does not assume equal variance. A Poisson-weight user-cluster
bootstrap provides a memory-bounded confidence interval that is robust to skew and preserves
the unit of randomization. Order-proxy value is also bootstrapped as a ratio of user-clustered
sums.

Net RPU and net order-proxy value use a -5% relative non-inferiority floor. A point estimate
inside the floor is insufficient for a global launch when its 95% interval still includes
material harm; that state maps to a limited rollout with a persistent holdout.

## CUPED

The adjusted outcome is:

```text
Y_cuped = Y - theta * (X - mean(X))
theta = cov(Y, X) / var(X)
```

`Y` is experiment-period net revenue and `X` is pre-period revenue. The pooled, pre-treatment
covariate cannot be affected by assignment. Raw and adjusted variances and treatment effects
are both reported.

## Segment analysis

The following segments are defined from pre-period data before result inspection:

- new vs existing users;
- low, medium, and high pre-period value;
- low, medium, and high pre-period activity.

All segment tests are exploratory. Benjamini-Hochberg adjusted p-values are shown, and segment
recommendations require adequate sample size and a plausible mechanism—not p-value selection.

## Scenario contracts

The versioned parameters in `configs/project.yaml` define both simulations. Their values are
inputs, not measured results. Realized effects are calculated only after random assignment and
effect injection.

The aggressive-discount scenario intentionally applies discount cost to treatment users who
would have purchased without the intervention. It is designed to test whether guardrails can
block a strategy that improves conversion but destroys net commercial value.
