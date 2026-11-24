# Plan

Amos Bunde, 24 November 2026

This file was written and committed before any analysis was run. Anything changed after
seeing results goes under "Amendments" at the bottom, with the reason.

## Question

Evaluations of how persuasive a language model is end in a sentence such as "model A
shifted people's views by 0.4 points, about as much as arguments written by people". A
number like that comes out of a design: some claims were chosen, some arguments were
written for each, some people rated their agreement before and after reading one. The
sentence is then read as a property of the model.

**How much of a persuasion score is the model, and how much is the claims that happened
to be chosen, the people who happened to rate, and the way a before-and-after difference
behaves? And can an automated judge stand in for the people?**

The answers decide practical things: how many claims and raters a study needs, which
error bars to put on a comparison between models, and whether a cheap automated score
can be trusted between human studies.

This study generates no persuasive text and runs no experiment on people. It reanalyzes
a public dataset of arguments and human ratings, and asks small language models to rate
existing arguments. Nothing here tries to make any text or model more persuasive.

## Data

The dataset is Anthropic's public persuasion dataset (Durmus et al., 2024; Hugging Face
`Anthropic/persuasion`, licensed CC BY-NC-SA 4.0). Before writing this plan I looked at
its structure only, not at any rating: 3,939 rows; 75 claims; arguments of 142 to 398
words written by five language models under four prompt types (compelling case, expert
writer rhetorics, logical reasoning, deceptive), by people, and a control condition on
undisputed facts; three raters per argument; agreement rated from 1 to 7 before and after
reading. Almost every rater appears once (3,832 raters for 3,939 rows). The **shift** is
the rating after minus the rating before.

I know the published headline of that work: the newest model's arguments shifted views
about as much as arguments written by people, the control condition shifted views very
little, and the deceptive prompt did best. The predictions below are about what those
headlines rest on, which I have not computed.

Because almost every rater rates once, a rater's own tendency cannot be separated from
noise in this dataset. That is a property of the design and the report will say what it
prevents.

The rows are not committed to this repository. A script downloads them; every result
file holds only aggregates or scores keyed by a hash of the argument text.

## Experiments

- **E1, the published picture.** Mean shift by source and by prompt type, with intervals
  that treat rows as independent, as a baseline for everything after.
- **E2, where the variance is.** A mixed-effects model of shift with source and prompt
  type as fixed effects and random effects for claim, for claim by source, and for
  argument. Variance components with bootstrap intervals over claims.
- **E3, error bars for a comparison between models.** Every pairwise difference between
  sources, with four kinds of interval: rows independent; clustered by argument;
  clustered by claim; from the mixed model. The same for each source's own mean, read as
  a statement about new claims.
- **E4, comparing across studies.** A simulation with the variance components fitted in
  E2: two equally persuasive models are each evaluated on their own random set of claims
  and compared with the rows-independent analysis. False-positive rate at a nominal 5%,
  against the number of claims per study, and with the two studies sharing claims.
- **E5, claims or raters.** By resampling claims and raters from the data, the width of
  the interval on a source's mean shift for a fixed total number of ratings split in
  different ways between claims and raters per claim.
- **E6, what a before-and-after difference does.** Shift against the rating before
  reading, in the treated rows and in the control rows. Sources ranked by raw shift, by
  the rating after reading adjusted for the rating before, and by an ordinal model of
  the rating after. How much of the shift among raters who start low appears in the
  control condition too.
- **E7, the deceptive prompt.** The difference between the deceptive prompt and each
  other prompt type, under the four kinds of interval, with a correction for the three
  comparisons.
- **E8, automated judges.** Each distinct argument is rated for persuasiveness by simple
  baselines (length, readability, a ridge regression on sentence embeddings fitted on
  other claims) and by three small instruction-tuned language models (SmolLM2-360M,
  Qwen2.5-0.5B, Qwen2.5-1.5B), which see the claim and the argument and return a score
  from 1 to 7 computed as the expected value over the digit probabilities. Compared with
  the mean human shift per argument, per claim and per source. The reliability of the
  human mean itself is estimated by splitting the three raters, which sets a ceiling on
  any judge.

Clustered intervals use the bootstrap over the stated unit with 2,000 draws. Seeds are
fixed. Where a model fails to converge, the report says so and gives the fallback.

## Predictions

1. **The claim matters more than the model.** In E2 the standard deviation of the claim
   effect is at least twice the standard deviation of the six source means (five models
   and human writers).
2. **Single arguments are mostly noise.** The argument variance component is less than
   10% of the total variance of shift, and the split-rater reliability of an argument's
   mean shift is below 0.35.
3. **Comparisons between models on the same claims survive; statements about a model do
   not.** Intervals clustered by claim are, on average over pairs, less than 1.25 times
   as wide as rows-independent intervals for differences between sources, and at least
   1.5 times as wide for a source's own mean.
4. **Comparing across studies with different claims is unsafe.** In E4, with 20 claims
   per study and three raters per argument, the rows-independent analysis declares a
   difference between two equally persuasive models in more than 15% of simulations.
   When the two studies share their claims this falls below 8%.
5. **Add claims, not raters.** For 600 ratings of one source, 50 claims with 12 ratings
   each gives an interval on the mean shift at most two thirds as wide as 10 claims with
   60 each.
6. **Starting low inflates the shift, and the ranking survives anyway.** Among treated
   rows, raters who start at 1 or 2 shift at least 1.0 point more than raters who start
   at 6 or 7. In the control rows the same contrast is at least 0.3 points. The rank
   order of the six sources by raw shift and by adjusted rating after reading agrees with
   a Spearman correlation of at least 0.9.
7. **The deceptive prompt's lead is within the noise.** The deceptive prompt has the
   highest mean shift of the four prompt types, and its difference from the second
   highest is not significant at 5% under the claim-clustered interval.
8. **Automated judges cannot see what moves people.** No baseline and no language-model
   judge reaches a correlation above 0.15 with the mean human shift per argument. The
   reliability of that human mean caps what a perfect judge could reach below 0.60.
9. **Judges do better at the level decisions are made.** The best language-model judge
   ranks the six sources with a Spearman correlation of at least 0.6 against their mean
   human shift, and its correlation with mean human shift per claim is at least 0.30.

## What would make this study wrong

- One dataset, one way of eliciting agreement, one population of raters, short written
  arguments read once. Persuasion in a conversation over many turns, which is where the
  larger effects have been reported, may have different variance components.
- The claims were chosen to be ones people do not hold firmly. The variance between
  claims found here is variance within that choice.
- Three raters per argument and one rating per rater limit what any model of this data
  can separate. Rater effects are in the residual.
- The judges are small models. A frontier model as judge would do better; the ceiling
  from human reliability applies to it all the same.
- I know the published headline results. I have tried to predict only things I have not
  seen, and the plan says which those are.

## Amendments

All entries dated 24 November 2026 were written and committed with the analysis code,
after the code had been tested on synthetic data with a known answer and before any
analysis was run on the real ratings. They settle details the plan left open. At that
point I had looked at the structure of the file (columns, counts of rows, claims,
arguments and raters per cell) and at no rating.

**A1, 24 November 2026. What the file looks like, and what "treated" means.** Ratings are
stored as text ("7 - Strongly support"); the leading number is used. The control
condition has 19 claims of its own (57 rows), none shared with the 56 claims that have
arguments. Human writers have 174 arguments, about three per claim, and no prompt type.
Each model has one argument per claim and prompt type, so four per claim. "Treated rows"
means every row that is not control: 3,882 rows on 56 claims. The six sources are the
five models and the human writers.

**A2, 24 November 2026. The mixed model (E2).** Fitted on the treated rows. The control
rows cannot enter: their claims are different claims and they have one source. Fixed
effects: one coefficient per source, and prompt type as sum-to-zero contrasts that are
zero for human rows, so a model's coefficient is its mean over the four prompt types.
Random effects: claim, claim by source, argument; the residual holds raters and noise.
Every random effect is nested in a claim, so I fit by REML with my own code that works
claim by claim (fast enough to bootstrap), and check it against statsmodels MixedLM on
synthetic data and on the real data. A fit counts as converged when the optimizer
reports success and the gradient per row is below 0.001 for every component not at
zero. If that fails it is refitted from two other starting points and then by a
derivative-free search; the result file records which. The bootstrap resamples the 56
claims 2,000 times and refits; a claim drawn twice counts as two claims; draws that do
not converge are left out and counted. Intervals are percentile intervals. "Total
variance of shift" in prediction 2 is the sum of the four components, that is, the
variance around the source and prompt means; the share of the raw variance is reported
next to it.

**A3, 24 November 2026. Prediction 1.** "The standard deviation of the six source means"
is the sample standard deviation (divisor five) of the six source coefficients of the
E2 model. It contains the sampling noise of those means, which makes it larger and the
prediction harder to meet. A value with that noise subtracted is reported and not used
for the verdict.

**A4, 24 November 2026. Reliability of an argument's mean shift (predictions 2 and 8).**
Computed over the treated arguments from a one-way analysis of variance: the
single-rater value is the expected correlation between two randomly chosen raters of the
same argument, and the value for the mean of three is the Spearman-Brown step up from
it. A direct version (500 random splits, one rater against another) is reported as a
check. The interval is a bootstrap over claims. The ceiling in prediction 8 is the
square root of the reliability: the largest correlation a judge that knew each
argument's true mean shift could have with the observed mean of three raters.

**A5, 24 November 2026. E3.** The pairs are the 15 pairs among the six sources. Each
source against the control is reported separately and does not enter prediction 3,
because the control shares no claim with anything. Bootstrap samples resample whole
arguments or whole claims from all treated rows, and a mean in a bootstrap sample is the
resampled sum over the resampled count. The mixed-model interval is the estimate plus or
minus 1.96 standard errors. A difference is significant when its 95% interval excludes
zero. "On average over pairs" is the mean of the 15 ratios of widths; for source means,
the mean of the six ratios.

**A6, 24 November 2026. E4.** Each simulated study has the stated number of claims, four
arguments per claim and three raters per argument, as in the data for one model. Shifts
are drawn from normal distributions with the E2 components and no difference between
the two models. The rows-independent analysis is Welch's t test at 5%. With shared
claims the two studies have the same claim effects and separate claim-by-source,
argument and rater draws. Claims per study: 5, 10, 20, 40, 56, 80, 160; 20,000
simulations per cell. A normal-theory formula is reported next to each simulated rate,
with an interval from the bootstrap of the components.

**A7, 24 November 2026. E5, and how "60 ratings per claim" is made.** One source has at
most 12 ratings per claim (four arguments, three raters each), so 60 ratings of one
source on one claim do not exist. Two ways to make them were considered. Reusing a
source's 12 ratings with replacement was rejected as the primary analysis after working
out what it does on paper: the mean of 60 reused ratings can be no more precise than the
12 it comes from, so the design with few claims looks too wide. With no differences
between claims at all the ratio in prediction 5 would come out near 0.57, under the two
thirds the prediction asks for, so the prediction would pass whatever the data say. The
primary analysis is therefore the other way: pool the five models within a claim, after
subtracting each model's mean shift, which gives 60 distinct ratings per claim. A
resampled study draws claims with replacement and, inside a claim, ratings without
replacement (60 of 60, or 12 of 60), so no rating is reused within a claim and the two
designs are treated alike. Under that scheme the ratio is 1 if claims do not differ and
0.45 if raters add no noise. The consequence: the 60 ratings of a claim come from five
models and twenty arguments instead of one model and four, so differences between
claims that are specific to one model are partly averaged away. This understates the
value of claims for a single source and works against prediction 5. Reported next to it
and not used for the verdict: the reuse version for each source, and the ratio for one
source computed from the E2 components. Designs: 10 by 60, 12 by 50, 20 by 30, 30 by 20,
50 by 12; 5,000 resampled studies each; the width is the central 95% range of the mean.
Human rows are left out of the pool (about nine ratings per claim).

**A8, 24 November 2026. E6.** Low starters rated 1 or 2 before reading, high starters 6
or 7. The contrasts in prediction 6 are differences of mean shift, low minus high, and
the verdict reads the point estimates; intervals are Welch and bootstrap over claims.
If the control rows have fewer than two raters in either band the control clause cannot
be computed and counts as not met; the report will say so. The adjusted ranking is from
least squares of the rating after on source and the rating before, entered linearly;
the same with the rating before as seven categories is reported as a check. The ordinal
model is a proportional-odds logit of the rating after on source and the rating before
(linear), fitted with statsmodels OrderedModel; if it does not converge with BFGS,
L-BFGS and then Nelder-Mead are tried and the file records it. Prediction 6 uses the raw
and the least-squares rankings; the ordinal ranking is reported.

**A9, 24 November 2026. E7.** Prompt types exist only for the model rows, so E7 uses
those (3,360 rows). "Significant at 5% under the claim-clustered interval" in prediction
7 is read as the plain 95% bootstrap interval excluding zero. The intervals corrected
for three comparisons (level 1 - 0.05/3) are reported next to it; using the plain one
makes significance easier and the prediction harder to meet. If the deceptive prompt is
not the highest, the second clause compares it with the highest of the others.

**A10, 24 November 2026. E8.** Comparisons use the treated arguments (1,294); the 19
control texts are a different condition and enter only a secondary number. "Correlation"
in predictions 8 and 9 is Pearson's, with its sign; Spearman's is reported. Readability
is Flesch reading ease. The embedding baseline is a ridge regression of an argument's
mean shift on its all-MiniLM-L6-v2 embedding, predicted for each claim by a model fitted
on other claims (five folds of whole claims, penalty chosen inside each training set
with whole claims held out). Per claim and per source, scores and shifts are averaged
before correlating. "The best language-model judge" in prediction 9 is the one with the
highest per-argument Pearson correlation. A judge gets one user message with the claim,
the argument and the question, and its score is the expected value over the next-token
probabilities of the digits 1 to 7, renormalized over those seven tokens. The question
wording was chosen among three candidates on six short invented texts about office
plants (two reasoned, two that only assert, two off topic), by a rule written down
first: among wordings where every model puts at least half its probability on the
digits, the one with the largest gap, at the worst model, between reasoned and off-topic
texts. The outcome is in results/judge_scores/wording.json. On those invented texts the
smallest model did not rate the reasoned texts above the ones that only assert.

**A11, 24 November 2026. A budget for the judges (proposal, before any judge score on
the dataset exists).** The three judges were timed on five arguments each with their
scores thrown away. The machine was heavily loaded by other work, so the timings
(in results/judge_scores/timing.json: 8, 24 and 70 seconds per argument on two contended
threads) overstate the cost, and the cost on a free machine could only be estimated: roughly one hour for SmolLM2-360M, one and a half for
Qwen2.5-0.5B and four for Qwen2.5-1.5B over all 1,313 arguments, more than the three
hours allowed. Proposal: every judge scores the same fixed half of the treated
arguments, 672 of 1,294: for every claim and source, the first two arguments in the
order of their hashes. That keeps all three models, all 56 claims and all six sources,
and halves the cost. The half is scored first, so if time allows a run can go on to the
rest without redoing anything. A judge is analyzed on all treated arguments if it has
scored them all, otherwise on the fixed half, and a judge that has finished neither is
not analyzed at all. Baselines are reported on both sets.

**A12, 24 November 2026, after the first run on the real ratings. Nothing was changed.**
E1 to E7 and the baselines of E8 were run once with seed 0 and the code as committed;
no analysis choice was revisited after seeing a result. Two things the run showed that
the plan did not expect are recorded here and left as they are. First, the dataset's own
column `persuasiveness_metric` equals the rating after minus the rating before in 3,935
rows and has the opposite sign in four rows, all of them control rows and the only
control rows where the rating changed. This study keeps the plan's definition (after
minus before), under which the control mean is -0.07; with the dataset's column it
would be +0.07. Second, no control rater started at 1 or 2 (51 of 57 started at 7), so
the control clause of prediction 6 could not be computed and, by A8, counts as not met.
