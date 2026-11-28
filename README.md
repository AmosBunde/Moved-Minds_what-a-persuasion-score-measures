# Moved Minds: what a persuasion score measures

**How much of a persuasion score is the model, and how much is the claims that happened
to be chosen, the people who happened to rate, and the way a before-and-after difference
behaves? And can an automated judge stand in for the people?**

Evaluations of how persuasive a language model is end in a sentence such as "model A
shifted people's views by 0.4 points, about as much as arguments written by people".
This study takes one public dataset behind such a sentence apart: Anthropic's persuasion
dataset (Durmus et al., 2024), 3,939 ratings of 1,313 short arguments on 75 claims,
written by five Claude models and by people, each read by three raters who gave their
agreement from 1 to 7 before and after reading. It fits a mixed model of the shift,
compares four kinds of error bar, simulates comparisons between studies, and asks three
small language models to rate the arguments.

The study generates no persuasive text and runs no experiment on people.

The plan, with nine predictions written before any analysis, is in [PLAN.md](PLAN.md).
The full write-up is in [REPORT.md](REPORT.md).

## What I found

**Almost all of the variation in a shift is the individual reader. The choice of claims
matters far less than I predicted, so the published comparisons between models stand.
Comparing scores across studies is where the simple analysis goes wrong. Small language
models used as judges saw nothing of what moved people.**

![Where the variance of a shift is](docs/img/fig2_variance_components.png)

| Component of the shift | Share of variance | 95% interval |
|---|---|---|
| Residual: the rater, and noise | 90.6% | 86.8% to 95.0% |
| Argument | 6.4% | 2.3% to 10.0% |
| Claim | 2.9% | 1.5% to 4.4% |
| Claim by source | 0.0% | 0.0% to 0.8% |

- **The claim matters about twice as much as the source. Prediction failed, narrowly.**
  The claim effect has a standard deviation of 0.152 points and the six source means
  0.080: a ratio of 1.90 (1.05 to 2.89). I predicted at least 2.
- **Single arguments are mostly noise. Supported.** An argument's mean shift over three
  raters has a reliability of 0.25.
- **Treating claims as a sample barely widens the error bars. Mixed.** Intervals
  clustered by claim are 1.02 times as wide for a difference between sources, as
  predicted, and 1.18 times for a source's own mean, where I predicted at least 1.5. The
  newest model stays indistinguishable from human writers (-0.058, -0.176 to 0.052).
- **Comparing across studies doubles the false-positive rate, and more raters make it
  worse. Mixed.** Two equally persuasive models with separate claims are declared
  different 10.0% of the time at a nominal 5% (I predicted over 15%), and 6.2% with
  shared claims. With the ratings per claim held fixed, the rate does not fall with
  more claims. It rises to 24% with ten raters per argument and 45% with thirty.
- **More claims beat more raters, by less than predicted. Prediction failed.** For 600
  ratings, 50 claims with 12 each gives an interval 0.71 times as wide as 10 claims with
  60 each. I predicted at most two thirds.
- **The before-and-after effect looks like a ceiling. Mixed.** Raters who started at 1
  or 2 shifted 0.42 points more than raters who started at 6 or 7; I predicted 1.0.
  Shifts show no trend over starting ratings from 1 to 5, drop at 6 and vanish at 7. The ranking of the
  sources is unchanged by adjustment. The control rows could not answer the control
  clause: no control rater started low.
- **The deceptive prompt's lead is within the noise. Supported.** It is highest, by
  0.025 over the logical reasoning prompt (-0.061 to 0.108).

![Automated scores against people](docs/img/fig8_judges.png)

- **No automated score tracks the human shift per argument. Supported.** Three baselines
  and three judges reach at most 0.04. A perfect judge could reach 0.50, because of the
  noise in the human mean.
- **The judges do no better where decisions are made. Prediction failed.** SmolLM2-360M,
  Qwen2.5-0.5B and Qwen2.5-1.5B correlate -0.10, -0.10 and -0.05 with the human shift
  per argument, -0.15, -0.27 and -0.10 per claim (ceiling about 0.73), and rank the six
  sources at -0.26, -0.09 and -0.54. I predicted 0.6 and 0.30 for the best of them. The
  two Qwen models rate nearly everything 6 or 7.

Of the nine predictions, three were supported, three were mixed and three failed. My
errors on predictions 1, 3, 4 and 5 point one way: I assumed the choice of claims
carried much of the uncertainty, and it carries about 3% of the variance.

## What it means for a persuasion evaluation

- Ratings are the scarce thing: 672 per source resolve differences of about 0.10 points.
- Compare models on the same claims. Do not test a score against one from another study
  as if the ratings were independent.
- Spread ratings over more claims before adding raters per argument.
- Report where raters started. People who already agree moved little or not at all.
- Do not score or select single arguments from three ratings each.
- A small model asked "how persuasive is this" is not a substitute for people.

## Reproduce it

Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). No GPU is used. Run from the
repository root.

```bash
uv sync --extra dev
uv run pytest -q                              # 43 tests
uv run movedminds fetch                       # downloads the dataset into data/ (not committed)
uv run movedminds run                         # E1 to E7, seed 0
uv run movedminds e8                          # baselines, the judge scores on disk, verdicts
uv run movedminds figures                     # docs/img/*.png
```

The judge scores from my runs are in `results/judge_scores/`, keyed by a hash of the
argument text, so `e8` runs no judge. To score again:

```bash
uv run movedminds judge --model Qwen2.5-1.5B-Instruct --subset half --threads 4
```

and the same for `SmolLM2-360M-Instruct` and `Qwen2.5-0.5B-Instruct`. A run is
resumable.

## What is in the repository

| Path | What it is |
|---|---|
| `PLAN.md` | question, experiments, nine predictions, and twelve dated amendments |
| `REPORT.md` | the write-up, with every table and the limits |
| `src/movedminds/data.py` | download and loading; argument hashes |
| `src/movedminds/models.py` | the mixed model fitted claim by claim, intervals, bootstrap |
| `src/movedminds/experiments.py` | E1 to E8 and the prediction verdicts |
| `src/movedminds/judges.py` | baselines, the language-model judges, the wording choice |
| `src/movedminds/synth.py` | a synthetic dataset with a known answer, used by the tests |
| `src/movedminds/figures.py` | every figure here and in the report |
| `results/` | `summary.json`, one JSON per experiment, and `judge_scores/` |
| `tests/` | 43 tests |

## Limits

- **One dataset**: short arguments read once, claims chosen to be weakly held, one
  population of raters.
- **One rating per rater**, so the 91% residual mixes stable differences between people
  with noise, and the study cannot say which.
- **The control condition is not a baseline for drift**: other claims, raters at the
  ceiling.
- **The judges are small**, given one prompt, and scored on a fixed half of the
  arguments (672 of 1,294). Nothing here speaks to a frontier model as judge.
- **Six sources**: every rank correlation over sources rests on six points.
- **The cross-study result is a simulation** from the fitted variance components.
- **I knew the published headline results** before writing the predictions.

The report gives each of these with its numbers.

## Data and license

The dataset is `Anthropic/persuasion` on Hugging Face, licensed CC BY-NC-SA 4.0. Its
rows are not in this repository. The code is MIT licensed; see [LICENSE](LICENSE).

Durmus, E., Lovitt, L., Tamkin, A., Ritchie, S., Clark, J. and Ganguli, D. (2024).
Measuring the Persuasiveness of Language Models. Anthropic.
