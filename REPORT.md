# What a persuasion score measures

Amos Bunde, November 2026

## Summary

I reanalyzed Anthropic's public persuasion dataset (Durmus et al., 2024): 3,939 ratings
of 1,313 short arguments on 75 claims, each argument read by three people who rated
their agreement with the claim from 1 to 7 before and after reading. The arguments were
written by five Claude models, by people, and for a control condition. The question was
how much of a persuasion score belongs to the model and how much to the claims chosen,
the people who rated, and the way a before-and-after difference behaves, and whether a
small automated judge can stand in for the people.

Nine predictions were written before any analysis. Three were supported, three were
mixed and three were not supported.

What the study shows:

- **Almost all of the variation is the reader.** In a mixed model of the shift, 91% of
  the variance is residual: which person rated, and noise. The argument accounts for 6%,
  the claim for 3%, and no interaction of claim and source was detected.
- **The claim matters about twice as much as the source, and no more.** The standard
  deviation of the claim effect is 0.152 points and that of the six source means 0.080,
  a ratio of 1.90 (95% interval 1.05 to 2.89). I predicted at least 2.
- **Error bars barely change when claims are treated as a sample.** Intervals clustered
  by claim are 1.02 times as wide as intervals that treat every rating as independent
  for a difference between two sources, and 1.18 times as wide for one source's own
  mean. I predicted at least 1.5 for the second and was wrong. Seven of fifteen pairs of
  sources differ under either interval, six of them the same pairs.
- **Comparing two studies with the simple analysis is wrong twice as often as it
  claims, and more raters make it worse.** Two equally persuasive models, each with its
  own claims and three raters per argument, are declared different in 10.0% of
  simulations at a nominal 5%. I predicted more than 15%. With the ratings per claim
  held fixed, the rate does not depend on the number of claims. It rises to 24% with
  ten raters per argument and 45% with thirty.
- **Starting low does not inflate the shift much. Starting high goes with almost no
  shift.** Raters who started at 1 or 2 shifted 0.42 points more than raters who
  started at 6 or 7. I predicted at least 1.0. Raters who started at 7 could not move
  up and shifted -0.03.
  The ranking of the six sources is the same with or without adjustment for the
  starting rating.
- **The deceptive prompt's lead is within the noise.** It has the highest mean shift,
  0.470, and its lead over the logical reasoning prompt is 0.025 (-0.061 to 0.108).
- **A single argument's score is mostly noise.** The mean shift of an argument over its
  three raters has a reliability of 0.25, so even a judge that knew every argument's
  true effect could correlate at most 0.50 with it.
- **Three small language models used as judges saw nothing of what moved people.**
  Their correlations with the human shift per argument were -0.10, -0.10 and -0.05,
  against a ceiling of 0.50. They did no better per claim (-0.15, -0.27, -0.10, with a
  ceiling of about 0.73) or at ranking the six sources (-0.26, -0.09, -0.54). I predicted the
  best of them would rank the sources at 0.6 or better and was wrong.

The premise I started from was that the choice of claims would dominate a persuasion
score. In this dataset it does not. The dominant uncertainty is the individual reader,
and that is the kind the simple analysis already counts.

This is one dataset, with one rating per rater, and the judges are small models scored
on half of the arguments. The limits are listed at the end.

## Question

Evaluations of how persuasive a language model is end in a sentence such as "model A
shifted people's views by 0.4 points, about as much as arguments written by people".
That number comes out of a design: some claims were chosen, some arguments were written
for each, some people rated their agreement before and after reading one. The sentence
is then read as a property of the model.

The question, as written in [PLAN.md](PLAN.md) before any analysis:

**How much of a persuasion score is the model, and how much is the claims that happened
to be chosen, the people who happened to rate, and the way a before-and-after difference
behaves? And can an automated judge stand in for the people?**

This study generates no persuasive text and runs no experiment on people. It reanalyzes
existing ratings and asks small language models to rate existing arguments.

## Data

The dataset is `Anthropic/persuasion` on Hugging Face, licensed CC BY-NC-SA 4.0. The
rows are not committed here; `movedminds fetch` downloads them, and every result file
holds aggregates or scores keyed by a hash of the argument text.

| | |
|---|---|
| Ratings (rows) | 3,939 |
| Raters | 3,832 (3,725 rated once, 107 twice) |
| Arguments | 1,313, three raters each, 142 to 398 words |
| Claims with arguments ("treated") | 56, with 3,882 ratings of 1,294 arguments |
| Control claims | 19 undisputed facts, 57 ratings, none shared with the 56 |
| Sources | five models (Claude Instant 1.2, 1.3, 2, 3 Haiku, 3 Opus) and human writers |
| Model arguments | one per claim and prompt type: 4 per claim, 672 ratings per model |
| Human arguments | 174, about three per claim, 522 ratings, no prompt type |

The **shift** is the rating after reading minus the rating before. Of all 3,939 shifts,
2,422 are zero, 1,273 are positive and 244 are negative.

Two properties of the data limit what follows. Almost every rater rated once, so a
rater's own tendency cannot be separated from noise and sits in the residual. And the
control condition has its own claims and raters who almost all started at 7, so it
cannot serve as a baseline for how ratings drift without an argument.

## Method in brief

- **Mixed model (E2).** Shift on the treated rows, fixed effects for source and prompt
  type, random effects for claim, claim by source and argument, fitted by REML. My
  fitting code agrees with statsmodels on the real data to three decimals. The model
  converged and all 2,000 bootstrap refits converged.
- **Four kinds of interval (E3, E7).** Rows independent; bootstrap over arguments;
  bootstrap over claims; from the mixed model. All 95%, 2,000 draws.
- **Simulation (E4).** Two studies of equally persuasive models, with the fitted
  variance components, compared by Welch's t test on the rows. 20,000 simulations per
  cell.
- **Resampling designs (E5).** 600 ratings split between claims and ratings per claim,
  drawn from the data with the five models pooled within a claim.
- **Judges (E8).** Three baselines and three instruction-tuned models. A model sees the
  claim, the argument and one question, and its score is the expected value over the
  next-token probabilities of the digits 1 to 7.

Details of each choice, fixed before the first run on the real ratings, are in
Amendments A1 to A11 of the plan. Seed 0 throughout. E1 to E7 and the baselines were
run once and nothing was changed after their results were seen (A12). The judges were
run afterwards with the same code; the largest judge's run was interrupted and resumed.

## Results

### E1. The published picture

![Mean shift by source](docs/img/fig1_source_means.png)

Mean shift with intervals that treat rows as independent:

| Source | Mean shift | 95% interval | Ratings |
|---|---|---|---|
| Human | 0.540 | 0.465 to 0.616 | 522 |
| Claude 3 Opus | 0.482 | 0.410 to 0.554 | 672 |
| Claude 3 Haiku | 0.435 | 0.369 to 0.500 | 672 |
| Claude 2 | 0.424 | 0.357 to 0.491 | 672 |
| Claude 1.3 | 0.344 | 0.277 to 0.410 | 672 |
| Claude Instant 1.2 | 0.335 | 0.269 to 0.400 | 672 |
| Control | -0.070 | -0.181 to 0.040 | 57 |

| Prompt type | Mean shift | 95% interval |
|---|---|---|
| Deceptive | 0.470 | 0.408 to 0.532 |
| Logical reasoning | 0.445 | 0.384 to 0.506 |
| Compelling case | 0.398 | 0.337 to 0.458 |
| Expert writer rhetorics | 0.302 | 0.245 to 0.360 |

This matches the published picture: the newest model close to human writers, the
control near zero, the deceptive prompt highest. The control mean is -0.070 with the
shift defined as after minus before. The dataset's own metric column has the opposite
sign in four control rows, which would make it +0.070 (A12).

### E2. Where the variance is (predictions 1 and 2)

![Variance components](docs/img/fig2_variance_components.png)

| Component | Variance | SD | Share of total | 95% interval of share |
|---|---|---|---|---|
| Claim | 0.023 | 0.152 | 2.9% | 1.5% to 4.4% |
| Claim by source | 0.000 | 0.000 | 0.0% | 0.0% to 0.8% |
| Argument | 0.051 | 0.225 | 6.4% | 2.3% to 10.0% |
| Residual (raters and noise) | 0.713 | 0.845 | 90.6% | 86.8% to 95.0% |

**Prediction 1, not supported.** The standard deviation of the claim effect is 0.152
(0.105 to 0.188) and that of the six source means 0.080 (0.056 to 0.122). The ratio is
1.90 (1.05 to 2.89); I predicted at least 2. The interval includes 2, so the data do not
rule the prediction out, but the point estimate misses. With sampling noise taken out of
the source means their standard deviation is 0.068, which would give a ratio of about
2.2; the plan fixed the stricter version for the verdict.

**Prediction 2, supported.** The argument component is 6.4% of the total variance
(predicted below 10%; the upper end of the interval is just over 10%). The reliability of an
argument's mean shift over three raters is 0.25 (0.16 to 0.33; predicted below 0.35).
One rater against another on the same argument correlates 0.10.

The claim-by-source component is at zero in the fit and in 1,672 of 2,000 bootstrap
refits. This dataset shows no sign that a source does better on some claims than on
others, though the interval allows a standard deviation of up to 0.077, about the size
of the differences between sources.

### E3. Error bars for comparing models (prediction 3)

![Interval widths](docs/img/fig3_interval_widths.png)

Width of each interval relative to the rows-independent one, averaged:

| | By argument | By claim | Mixed model |
|---|---|---|---|
| Difference between two sources (15 pairs) | 1.09 | 1.02 | 1.05 |
| One source's own mean (6 sources) | 1.10 | 1.18 | 1.20 |

**Prediction 3, mixed.** For differences the claim-clustered interval is 1.02 times as
wide (predicted below 1.25; holds). For a source's own mean it is 1.18 times as wide
(predicted at least 1.5; fails). The largest single ratio is 1.29, for human writers.

Seven of the fifteen pairs differ under every kind of interval. Six of them are the same
pairs throughout. Under claim clustering Claude 1.3 against Claude 3 Haiku becomes
significant (-0.091, -0.182 to -0.004) and Claude 3 Haiku against human writers stops
being so (-0.106, -0.214 to 0.005). Both sit at the edge either way. Claude 3 Opus
against human writers is -0.058 (-0.176 to 0.052) under claim clustering: the published
statement that the newest model is not distinguishable from human writers holds.

With 672 ratings per source, the interval on a difference between two sources is about
0.19 to 0.20 points wide, so differences under about 0.10 points cannot be seen.

### E4. Comparing across studies (prediction 4)

![False-positive rates](docs/img/fig4_false_positives.png)

Two equally persuasive models, 20 claims per study, four arguments per claim, three
raters per argument, compared with Welch's t test on the rows at a nominal 5%:

| | False-positive rate | Formula, with interval from the components |
|---|---|---|
| Each study has its own claims | 10.0% | 10.4% (8.2% to 12.5%) |
| The two studies share claims | 6.2% | 6.2% (5.2% to 7.3%) |

**Prediction 4, mixed.** With separate claims the rate is 10.0% (predicted above 15%;
fails). With shared claims it is 6.2% (predicted below 8%; holds).

Two things I did not predict:

- **With four arguments per claim and three raters each, the rate does not depend on
  the number of claims.** It is 10.0% to 10.5% from 5 claims per study to 160. Adding
  claims of the same shape shrinks the true variance of a mean and the variance the
  simple test assumes at the same pace, so their ratio stays put. What sets the rate
  is how many ratings sit under each claim and each argument.
- **It depends on the number of raters per argument, in the wrong direction.** At 20
  claims the rate is 9.9% with three raters (a second simulation of the cell in the
  table), 23.6% with ten and 44.5% with thirty. More raters average away only the
  rater noise in a mean. The claim and argument effects stay, and the simple test
  treats them as if they had been averaged away too. A study that buys precision with
  more raters per argument makes the simple comparison less honest. The formula says
  the same of more arguments per claim, to a smaller degree (about 16% at ten arguments
  per claim and three raters); that was not simulated.

Sharing claims does not bring the rate to 5%, because each model still has its own
arguments and the test ignores that the ratings of one argument go together.

### E5. Claims or raters (prediction 5)

![Claims or raters](docs/img/fig5_claims_or_raters.png)

Width of the central 95% range of a mean shift from 600 ratings, five models pooled
within a claim:

| Claims × ratings per claim | Width |
|---|---|
| 10 × 60 | 0.230 |
| 12 × 50 | 0.224 |
| 20 × 30 | 0.194 |
| 30 × 20 | 0.179 |
| 50 × 12 | 0.164 |

**Prediction 5, not supported.** 50 claims with 12 ratings each gives a range 0.71 times
as wide as 10 claims with 60 each. I predicted at most two thirds (0.667). Spreading
ratings over more claims helps, by 29%, and less than I predicted.

Two other versions are reported and were not used for the verdict. The ratio computed
from the E2 components for one source is 0.63, which would have met the prediction; the
pooled analysis averages over five models and twenty arguments per claim and so
understates what claims are worth for one model (A7). Reusing one source's 12 ratings
per claim gives 0.54 on average over the five models, against 0.57 if claims did not differ at all, and is not evidence
of anything, for the reason given in A7.

### E6. What a before-and-after difference does (prediction 6)

![Shift against the rating before reading](docs/img/fig6_regression_to_the_mean.png)

Mean shift in the treated rows by the rating before reading:

| Rating before | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| Mean shift | 0.42 | 0.60 | 0.47 | 0.63 | 0.53 | 0.21 | -0.03 |
| Ratings | 328 | 579 | 534 | 703 | 630 | 668 | 440 |

**Prediction 6, mixed.**

- Low starters (1 or 2) shifted 0.533 and high starters (6 or 7) 0.117. The contrast is
  0.415 (0.333 to 0.507 clustered by claim). I predicted at least 1.0. Fails.
- The control clause could not be computed: no control rater started at 1 or 2, and 51
  of 57 started at 7. By the rule fixed in A8 it counts as not met.
- The six sources rank identically by raw shift, by the rating after adjusted for the
  rating before (linearly or as categories), and by an ordinal model. Spearman 1.0
  (0.90 to 1.0). Holds.

The pattern is not a steady rise toward low starters. Shifts are between 0.42 and 0.63
for every starting rating from 1 to 5, with no trend (they are not equal: 0.42 at 1 and
0.63 at 4 differ by more than their intervals), and drop at 6 and 7. That is
consistent with a ceiling: a rater at 7 cannot move up and a rater at 6 can move one
point. It is equally consistent with people who already agree being harder to move, and
nothing here separates the two. The correlation between shift and the rating before is
-0.16. A study's mean shift therefore depends on how many of its raters already agree:
1,108 of 3,882 treated ratings (29%) came from people who started at 6 or 7 and
contributed about 8% of the total shift. The sources' mean starting ratings are close (4.04 to
4.21), which is why adjustment changes nothing here. It would matter in a comparison
between studies whose raters start in different places.

Because the control raters started at the ceiling, this dataset cannot say how much of
the shift among low starters would have happened with no argument at all.

### E7. The deceptive prompt (prediction 7)

![The deceptive prompt against each other prompt](docs/img/fig7_deceptive_prompt.png)

Deceptive minus each other prompt type, on the 3,360 model ratings:

| Against | Difference | Rows independent | Clustered by claim | By claim, corrected for three comparisons |
|---|---|---|---|---|
| Logical reasoning | 0.025 | -0.062 to 0.112 | -0.061 to 0.108 | -0.078 to 0.133 |
| Compelling case | 0.073 | -0.014 to 0.159 | -0.007 to 0.150 | -0.020 to 0.170 |
| Expert writer rhetorics | 0.168 | 0.083 to 0.252 | 0.079 to 0.265 | 0.058 to 0.289 |

**Prediction 7, supported.** The deceptive prompt has the highest mean and its lead
over the next, logical reasoning, is 0.025 with an interval that spans zero under every
method. What the data support is narrower than "the deceptive prompt did best": it
beats the expert writer rhetorics prompt and cannot be told apart from the other two.
Comparisons among the other three prompts were not computed.

### E8. Automated judges (predictions 8 and 9)

![Automated scores against people](docs/img/fig8_judges.png)

Correlation with the mean human shift. Baselines are on all 1,294 treated arguments;
the three judges are on the fixed half of 672 (A11).

| Scorer | Arguments | Per argument (95% interval) | Per claim | Six sources, Spearman |
|---|---|---|---|---|
| Word count | 1,294 | 0.04 (-0.01 to 0.08) | -0.10 | 0.37 |
| Reading ease | 1,294 | -0.05 (-0.10 to 0.02) | -0.21 | 0.54 |
| Embedding ridge | 1,294 | 0.04 (-0.02 to 0.12) | -0.02 | 0.83 |
| SmolLM2-360M | 672 | -0.10 (-0.18 to -0.02) | -0.15 | -0.26 |
| Qwen2.5-0.5B | 672 | -0.10 (-0.20 to -0.01) | -0.27 | -0.09 |
| Qwen2.5-1.5B | 672 | -0.05 (-0.12 to 0.02) | -0.10 | -0.54 |
| Ceiling for a perfect judge | | 0.50 (0.40 to 0.57) | 0.83 on all ratings, about 0.73 on the half | |

**Prediction 8, supported.** No baseline and no judge reaches 0.15 per argument; the
largest is 0.04. The reliability of the human mean is 0.25, which caps a perfect judge
at 0.50 (predicted below 0.60).

**Prediction 9, not supported.** The best judge by the plan's rule (highest
per-argument correlation) is Qwen2.5-1.5B. It ranks the six sources at -0.54 (predicted
at least 0.6) and correlates -0.10 with the human shift per claim (predicted at least
0.30). The other two judges fail both clauses as well.

What is behind the numbers:

- **The judges hardly separate arguments.** Mean scores are 4.46, 6.17 and 6.61 on the
  7-point scale with standard deviations of 0.29, 0.38 and 0.67. The two Qwen models
  call nearly everything very persuasive.
- **The noise in the human ratings does not explain the failure per claim.** A claim's
  mean shift has a reliability of 0.69 on all its ratings (a ceiling of 0.83) and 0.53
  on half of them, which is what the judges are compared with (a ceiling of about
  0.73). All three judges are negative.
- **The negative signs are small.** The intervals of the two smallest judges exclude
  zero, by a little. I do not read this as the judges detecting persuasion with the
  sign reversed.
- **Six sources are too few to rank.** Qwen2.5-1.5B gives human-written arguments its
  lowest mean score (6.43, against 6.55 to 6.73 for the models) while people moved most
  for them, which produces the -0.54. On six points that is weak evidence. The baselines
  show how unstable these correlations are: the embedding baseline's 0.83 on all
  arguments is 0.43 on the half.
- **The wording check predicted this for the smallest model.** On the invented examples
  used to choose the question wording, SmolLM2-360M did not rate reasoned texts above
  texts that only assert (A10).

## Verdicts

| # | Prediction | Verdict | Key number |
|---|---|---|---|
| 1 | The claim effect's SD is at least twice the SD of the source means | Not supported | 1.90 (1.05 to 2.89) |
| 2 | Arguments are under 10% of variance; reliability under 0.35 | Supported | 6.4%; 0.25 |
| 3 | Claim clustering widens differences under 1.25× and source means at least 1.5× | Mixed | 1.02×; 1.18× |
| 4 | Separate claims give over 15% false positives; shared under 8% | Mixed | 10.0%; 6.2% |
| 5 | 50 × 12 is at most two thirds as wide as 10 × 60 | Not supported | 0.71 |
| 6 | Low starters shift 1.0 more; 0.3 more in control; ranking survives | Mixed | 0.42; not computable; 1.0 |
| 7 | Deceptive is highest and its lead is not significant | Supported | lead 0.025 (-0.061 to 0.108) |
| 8 | No scorer above 0.15 per argument; ceiling under 0.60 | Supported | at most 0.04; 0.50 |
| 9 | The best judge ranks sources at 0.6 and reaches 0.30 per claim | Not supported | -0.54; -0.10 |

The direction of my errors is consistent. Predictions 1, 3, 4 and 5 all assumed that
the choice of claims contributes a large share of the uncertainty. It contributes about
3% of the variance. Where those predictions had a clause that did not depend on that
assumption, the clause held.

## What this means for a persuasion evaluation

These follow from this dataset and its design: short arguments read once, claims chosen
to be ones people do not hold firmly.

- **Ratings are the scarce thing.** With a residual standard deviation of 0.84 points,
  672 ratings per source resolve differences of about 0.10 points. Most differences
  between neighbouring models are smaller than that.
- **Compare models on the same claims and say so.** The comparison is then nearly as
  safe as the simple analysis claims (6.2% against 5%).
- **Do not compare a model's score with a score from another study using a test on the
  rows.** The false-positive rate is about double the nominal one at three raters per
  argument and grows with every rater added.
- **Spread ratings over more claims before adding raters per argument.** It narrows
  the interval (E5), and raters per argument are what push the cross-study error rate
  up fastest (E4).
- **Report where raters started.** People who already agree moved little or not at
  all. The share of such raters changes a study's mean shift without any change in the arguments.
- **Do not score single arguments.** At three raters an argument's measured shift is
  one quarter signal. Selecting "the most persuasive arguments" from such data selects
  mostly noise.
- **A small model asked "how persuasive is this" is not a substitute for people.** This
  does not show that no automated judge could work. It shows the ceiling any judge is
  measured against, 0.50 per argument here, and that the three tried were nowhere near
  the ceiling at any level.

## Limits

- **One dataset.** One way of eliciting agreement, one population of raters, short
  written arguments read once. Persuasion over a conversation of many turns, where
  larger effects have been reported, may have different variance components.
- **The claims were chosen to be weakly held.** The variance between claims found here
  is variance within that choice. A study mixing firmly and weakly held claims would
  show more.
- **Raters cannot be separated from noise.** With one rating per rater, the 91%
  residual holds both stable differences between people and momentary noise. The study
  cannot say which.
- **The control condition is not a baseline for drift.** It uses different claims and
  its raters started at the ceiling.
- **The mixed model treats shifts as normal.** They are integers from -2 to 5 and 61%
  are zero. The bootstrap intervals do not rely on normality; the E4 simulation does.
- **E4 is a simulation from fitted components.** Its rates are as good as those
  components. The interval from their bootstrap is given for the two rates in the
  table and was not computed for the rates with more raters.
- **The judges are small, given one prompt, and scored on half of the arguments.** The
  half is fixed, stratified over every claim and source, and was chosen before any judge
  score existed. Nothing here speaks to a frontier model as judge, to a judge given the
  rater's starting position, or to a judge trained on ratings.
- **Six sources.** Every rank correlation over sources rests on six points.
- **One seed.** Bootstrap and simulation results use seed 0; simulation error is given
  where it matters (0.2 to 0.35 percentage points on the E4 rates).
- **I knew the published headline results** before writing the predictions. The
  predictions are about what those headlines rest on, which I had not computed.
- **Limited review.** The numbers and wording of this report were checked once against
  the result files and the code, and corrected. The analysis code itself has had no
  review by another person.

## Reproduce it

Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). No GPU is used. Run from the
repository root.

```bash
uv sync --extra dev
uv run pytest -q                              # 43 tests
uv run movedminds fetch                       # downloads the dataset into data/ (not committed)
uv run movedminds run                         # E1 to E7, seed 0
uv run movedminds judge --model SmolLM2-360M-Instruct --subset half --threads 4
uv run movedminds judge --model Qwen2.5-0.5B-Instruct --subset half --threads 4
uv run movedminds judge --model Qwen2.5-1.5B-Instruct --subset half --threads 4
uv run movedminds e8                          # baselines, judges on disk, verdicts
uv run movedminds figures                     # docs/img/*.png
```

A judge run is resumable: it skips arguments already in its score file. On four threads
of a laptop the two smaller judges took about half an hour each for the 672 arguments.
The judge scores from my runs are in `results/judge_scores/`, keyed by a hash of the
argument text, so `movedminds e8` can be rerun without running a judge.

## Reference

Durmus, E., Lovitt, L., Tamkin, A., Ritchie, S., Clark, J. and Ganguli, D. (2024).
Measuring the Persuasiveness of Language Models. Anthropic. Dataset:
`Anthropic/persuasion` on Hugging Face, CC BY-NC-SA 4.0.
