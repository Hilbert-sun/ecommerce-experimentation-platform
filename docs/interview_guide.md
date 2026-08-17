# Interview guide

## 1. Why randomize by user instead of event?

The promotion changes a user's experience across a journey. Event-level assignment could expose
one user to both arms, causing interference and correlated observations. User-level assignment
aligns the unit of randomization with the unit of analysis and preserves independent arms.

## 2. Why calculate sample size before the experiment?

Sample size links the baseline rate, minimum effect worth acting on, significance threshold,
and desired power. Without it, a null result may simply reflect insufficient information, while
an oversized experiment wastes traffic and delays learning.

## 3. What is MDE and how does it affect cost?

MDE is the smallest true effect the design aims to detect with the planned power. Detecting a
smaller effect requires more observations and usually a longer or more expensive experiment.
This project uses a 5% relative CVR MDE and the empirical 9.40% baseline, producing a requirement
of 123,670 users.

## 4. Why can SRM invalidate the result?

Sample ratio mismatch means observed allocation is inconsistent with the planned randomization.
It can signal logging loss, eligibility bugs, or assignment failures that are related to user
behavior. In that case the arms may no longer represent comparable randomized populations, so a
small p-value for the outcome is not trustworthy.

## 5. What does p < 0.05 mean?

Under the null hypothesis and the implemented test assumptions, an effect at least as extreme
as the observed one would occur with probability below 5%. It is not the probability that the
null is true, the chance that the result will replicate, or proof that the effect matters to the
business.

## 6. Why bootstrap revenue and order value?

Revenue is zero-inflated and right-skewed, while average order-proxy value is a ratio. A
user-cluster bootstrap preserves the randomization unit and estimates uncertainty without
depending entirely on a normal outcome distribution. The implementation uses Poisson weights in
small batches to remain safe on an 8 GB machine.

## 7. Why can a CVR increase still fail the launch decision?

Conversion ignores discount cost and purchase value. The aggressive-discount scenario raises
CVR 21.40% but lowers net RPU 14.38% and net order-proxy value 26.25%. The primary metric answers
whether behavior changed; guardrails answer whether the change created acceptable value.

## 8. Why does CUPED reduce variance?

Pre-period revenue explains some experiment-period revenue variation but cannot be caused by
treatment. CUPED subtracts the predictable component associated with that centered covariate.
Randomization keeps the covariate balanced in expectation, so the treatment contrast is retained
while residual outcome variance falls; the realized reduction here is 20.43%.

## 9. Why recommend only a limited new-user rollout?

The overall personalized-coupon point estimates pass the guardrails, but the order-value
bootstrap interval still includes harm beyond the -5% non-inferiority floor. New users show the
strongest pre-specified point estimates—CVR +15.89% and net RPU +12.72%—so they are the most
plausible follow-up cohort. These segment results are exploratory, so the recommendation retains
a holdout and powers the next test for financial non-inferiority.
