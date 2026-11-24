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

None yet.
