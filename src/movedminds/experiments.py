"""Experiments E1 to E8, as set out in PLAN.md, and the verdicts on the predictions.

Each experiment takes the cleaned rows and returns a dictionary of aggregates that is
written to ``results/eN.json``. Nothing here looks at a text; E8 receives scores that
were computed elsewhere and are keyed by the argument hash.
"""

from __future__ import annotations

import json
import math
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import data, models
from .models import (cluster_boot_means, excludes_zero, percentile_interval, t_interval,
                     welch_interval, width)

DRAWS = 2000
SIMS = 20000
KINDS = ["rows_independent", "cluster_argument", "cluster_claim", "mixed_model"]
VERDICT_RULE = ("supported if every clause holds, not supported if none holds, mixed "
                "otherwise; pending if a clause cannot be evaluated yet")
E4_CLAIMS = [5, 10, 20, 40, 56, 80, 160]
E5_DESIGNS = [(10, 60), (12, 50), (20, 30), (30, 20), (50, 12)]
E5_REPLICATES = 5000


class Context:
    """The rows, the fixed choices, and the mixed-model fit shared by E2, E3, E4, E7."""

    def __init__(self, df: pd.DataFrame, seed: int = 0, draws: int = DRAWS, sims: int = SIMS,
                 check: bool = True):
        self.df = df
        self.tr = data.treated(df)
        self.sources = data.six_sources(df)
        self.models = data.model_sources(df)
        self.prompts = sorted(self.tr.loc[self.tr["source"].isin(self.models),
                                          "prompt_type"].unique())
        self.seed, self.draws, self.sims = seed, draws, sims
        self.check = check      # also fit the mixed model in statsmodels, as a check
        self._fit = self._boot = self._blocks = None

    def rng(self, *tags: int) -> np.random.Generator:
        return np.random.default_rng([self.seed, *tags])

    @property
    def blocks(self) -> models.Blocks:
        if self._blocks is None:
            tr = self.tr
            x, self.names = models.fixed_design(tr, self.sources, self.prompts)
            self._blocks = models.build_blocks(tr["shift"], x, tr["claim_id"],
                                               tr["claim_id"] + "|" + tr["source"], tr["arg_id"])
        return self._blocks

    @property
    def fit(self) -> models.MixedFit:
        if self._fit is None:
            blocks = self.blocks
            self._fit = models.reml_fit(blocks, self.names)
        return self._fit

    @property
    def boot(self):
        """Bootstrap over claims of the variance components and fixed effects."""
        if self._boot is None:
            self._boot = models.bootstrap_fits(self.blocks, self.fit, self.draws, self.rng(2))
        return self._boot


# ------------------------------------------------------------------------------- E1

def e1(ctx: Context) -> dict:
    df, tr = ctx.df, ctx.tr
    model_rows = tr[tr["source"].isin(ctx.models)]
    by_source = {s: t_interval(df.loc[df["source"] == s, "shift"])
                 for s in ctx.sources + [data.CONTROL_SOURCE] if (df["source"] == s).any()}
    by_prompt = {p: t_interval(model_rows.loc[model_rows["prompt_type"] == p, "shift"])
                 for p in ctx.prompts}
    cells = [{"source": s, "prompt_type": p,
              **t_interval(model_rows.loc[(model_rows["source"] == s)
                                          & (model_rows["prompt_type"] == p), "shift"])}
             for s in ctx.models for p in ctx.prompts]
    return {
        "note": "Mean shift with t intervals that treat every row as independent. Prompt "
                "types are over rows written by the models; human rows have no prompt type.",
        "by_source": by_source,
        "by_prompt_type": by_prompt,
        "by_source_and_prompt_type": cells,
        "all_treated_rows": t_interval(tr["shift"]),
        "model_rows": t_interval(model_rows["shift"]),
        "human_rows": t_interval(tr.loc[tr["is_human"], "shift"]),
    }


# ------------------------------------------------------------------------------- E2

def _sd_of_source_means(beta: np.ndarray, n_sources: int):
    return np.std(beta[..., :n_sources], ddof=1, axis=-1)


def statsmodels_check(ctx: Context) -> dict:
    """The same model in statsmodels, as an independent check of the fit used here."""
    import statsmodels.api as sm

    tr = ctx.tr
    x, names = models.fixed_design(tr, ctx.sources, ctx.prompts)
    frame = pd.DataFrame(x, columns=[f"x{i}" for i in range(x.shape[1])])
    frame["y"] = tr["shift"].to_numpy(float)
    frame["claim"] = tr["claim_id"].to_numpy()
    frame["cs"] = (tr["claim_id"] + "|" + tr["source"]).to_numpy()
    frame["arg"] = tr["arg_id"].to_numpy()
    formula = "y ~ 0 + " + " + ".join(f"x{i}" for i in range(x.shape[1]))
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = sm.MixedLM.from_formula(
                formula, groups="claim", re_formula="1",
                vc_formula={"cs": "0 + C(cs)", "arg": "0 + C(arg)"}, data=frame)
            result = model.fit(reml=True, method=["lbfgs"])
        vcomp = dict(zip(model.exog_vc.names, (float(v) for v in result.vcomp)))
        return {"converged": bool(result.converged),
                "warnings": sorted({str(w.message)[:200] for w in caught}),
                "components": {"claim": float(np.asarray(result.cov_re)[0, 0]),
                               "claim_source": vcomp.get("cs"), "argument": vcomp.get("arg"),
                               "residual": float(result.scale)},
                "fixed_effects": dict(zip(names, (float(b) for b in result.fe_params)))}
    except Exception as error:  # reported, never hidden
        return {"converged": False, "error": f"{type(error).__name__}: {error}"[:300]}


def e2(ctx: Context) -> dict:
    fit = ctx.fit
    thetas, betas, converged = ctx.boot
    ok = converged & np.isfinite(thetas).all(1)
    thetas_ok, betas_ok = thetas[ok], betas[ok]
    total = float(fit.theta.sum())
    n_src = len(ctx.sources)
    components = {}
    for k, name in enumerate(models.COMPONENTS):
        components[name] = {
            "variance": percentile_interval(thetas_ok[:, k], fit.theta[k]),
            "sd": percentile_interval(np.sqrt(thetas_ok[:, k]), math.sqrt(fit.theta[k])),
            "share_of_total": percentile_interval(thetas_ok[:, k] / thetas_ok.sum(1),
                                                  fit.theta[k] / total),
            "bootstrap_draws_at_zero": int((thetas_ok[:, k] <= models.ZERO_TOLERANCE).sum()),
        }
    sd_sources = float(_sd_of_source_means(fit.beta, n_src))
    sd_sources_boot = _sd_of_source_means(betas_ok, n_src)
    sd_claim = math.sqrt(fit.theta[0])
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio_boot = np.sqrt(thetas_ok[:, 0]) / sd_sources_boot
    mean_se2 = float(np.mean(np.diag(fit.cov_beta)[:n_src]))
    corrected = math.sqrt(max(sd_sources ** 2 - mean_se2, 0.0))
    raw_var = float(ctx.tr["shift"].var(ddof=1))
    fixed = {name: fit.estimate(np.eye(len(fit.beta))[i]) for i, name in enumerate(fit.names)}
    prompt_effects = {p: fit.estimate(models.prompt_vector(fit.names, ctx.prompts, p))
                      for p in ctx.prompts}
    out = {
        "note": "Linear mixed model of shift on the treated rows (control excluded): "
                "fixed effects for source and prompt type, random effects for claim, "
                "claim by source and argument, fitted by REML. Intervals are percentile "
                "bootstrap intervals over claims.",
        "rows": fit.n_rows, "claims": fit.n_claims, "sources": ctx.sources,
        "prompt_types": ctx.prompts,
        "fit": {"converged": fit.converged, "message": fit.message,
                "gradient_per_row": fit.grad_norm, "components_at_zero": fit.at_zero,
                "fallback_used": fit.fallback_used},
        "bootstrap": {"draws": int(len(ok)), "converged": int(ok.sum()),
                      "not_converged_and_excluded": int((~ok).sum())},
        "components": components,
        "total_variance_of_components": total,
        "raw_variance_of_shift_treated_rows": raw_var,
        "argument_share_of_raw_variance": float(fit.theta[2] / raw_var),
        "fixed_effects": fixed,
        "prompt_effects": prompt_effects,
        "source_means": {s: fit.estimate(models.source_vector(fit.names, s))
                         for s in ctx.sources},
        "sd_of_source_means": percentile_interval(sd_sources_boot, sd_sources),
        "sd_of_source_means_minus_sampling_noise": corrected,
        "sd_claim_over_sd_of_source_means": percentile_interval(ratio_boot,
                                                                sd_claim / sd_sources),
        "claim_level_sd_for_one_source": math.sqrt(fit.theta[0] + fit.theta[1]),
    }
    out["argument_mean_reliability"] = argument_reliability(ctx)
    if ctx.check:
        out["statsmodels_check"] = statsmodels_check(ctx)
    return out


# ------------------------------------------------------------------------------- E3

def _four(x, y, arg_boot, claim_boot, a, b, mixed, level=0.95) -> dict:
    out = {
        "rows_independent": welch_interval(x, y, level),
        "cluster_argument": arg_boot.diff(a, b, level),
        "cluster_claim": claim_boot.diff(a, b, level),
    }
    if mixed is not None:
        out["mixed_model"] = mixed
    return _with_summaries(out)


def _with_summaries(intervals: dict) -> dict:
    base = width(intervals["rows_independent"])
    intervals["width"] = {k: width(v) for k, v in list(intervals.items())}
    intervals["width_ratio_to_rows_independent"] = {
        k: (v / base if base > 0 else float("nan")) for k, v in intervals["width"].items()}
    intervals["significant"] = {k: excludes_zero(intervals[k]) for k in intervals["width"]}
    return intervals


def _average_ratios(entries: list[dict]) -> dict:
    kinds = [k for k in KINDS if all(k in e["width"] for e in entries)]
    return {k: float(np.mean([e["width_ratio_to_rows_independent"][k] for e in entries]))
            for k in kinds}


def e3(ctx: Context) -> dict:
    tr, df, fit = ctx.tr, ctx.df, ctx.fit
    arg_boot = cluster_boot_means(tr["shift"], tr["source"], tr["arg_id"], ctx.draws,
                                  ctx.rng(3, 1), ctx.sources)
    claim_boot = cluster_boot_means(tr["shift"], tr["source"], tr["claim_id"], ctx.draws,
                                    ctx.rng(3, 2), ctx.sources)
    shifts = {s: tr.loc[tr["source"] == s, "shift"].to_numpy() for s in ctx.sources}
    pairs = []
    for a, b in combinations(ctx.sources, 2):
        vector = models.source_vector(fit.names, a) - models.source_vector(fit.names, b)
        entry = _four(shifts[a], shifts[b], arg_boot, claim_boot, a, b, fit.estimate(vector))
        pairs.append({"a": a, "b": b, **entry})
    means = []
    for s in ctx.sources:
        entry = _with_summaries({
            "rows_independent": t_interval(shifts[s]),
            "cluster_argument": arg_boot.mean(s),
            "cluster_claim": claim_boot.mean(s),
            "mixed_model": fit.estimate(models.source_vector(fit.names, s)),
        })
        means.append({"source": s, **entry})

    # Supplementary: each source against the control, whose claims are different claims.
    control = []
    if df["is_control"].any():
        all_sources = ctx.sources + [data.CONTROL_SOURCE]
        arg_all = cluster_boot_means(df["shift"], df["source"], df["arg_id"], ctx.draws,
                                     ctx.rng(3, 3), all_sources)
        claim_all = cluster_boot_means(df["shift"], df["source"], df["claim_id"], ctx.draws,
                                       ctx.rng(3, 4), all_sources)
        control_shift = df.loc[df["is_control"], "shift"].to_numpy()
        for s in ctx.sources:
            entry = _four(shifts[s], control_shift, arg_all, claim_all, s,
                          data.CONTROL_SOURCE, None)
            control.append({"a": s, "b": data.CONTROL_SOURCE, **entry})
        control_mean = _with_summaries({
            "rows_independent": t_interval(control_shift),
            "cluster_argument": arg_all.mean(data.CONTROL_SOURCE),
            "cluster_claim": claim_all.mean(data.CONTROL_SOURCE)})
    else:
        control_mean = None
    return {
        "note": "95% intervals. Clustered intervals are percentile bootstrap intervals "
                "with whole arguments or whole claims resampled; the mixed-model interval "
                "is the estimate plus or minus 1.96 standard errors. A difference is "
                "called significant when its interval excludes zero.",
        "pairs": pairs,
        "source_means": means,
        "average_width_ratio_pairs": _average_ratios(pairs),
        "average_width_ratio_source_means": _average_ratios(means),
        "pairs_significant": {k: int(sum(p["significant"][k] for p in pairs)) for k in KINDS},
        "n_pairs": len(pairs),
        "source_means_significantly_above_zero": {
            k: int(sum(m["significant"][k] for m in means)) for k in KINDS},
        "versus_control": control,
        "control_mean": control_mean,
    }


# ------------------------------------------------------------------------------- E4

def analytic_fpr(theta, n_claims: int, args_per_claim: int, raters: int, shared: bool,
                 alpha: float = 0.05) -> float:
    """Normal-theory false-positive rate of the rows-independent test."""
    theta = np.asarray(theta, dtype=float)
    vc, vcs, va, ve = (theta[..., i] for i in range(4))
    n = n_claims * args_per_claim * raters
    var_mean = (vc + vcs) / n_claims + va / (n_claims * args_per_claim) + ve / n
    total = vc + vcs + va + ve
    expected_s2 = (n * total - n * var_mean) / (n - 1)
    assumed = 2 * expected_s2 / n
    true = 2 * var_mean - (2 * vc / n_claims if shared else 0.0)
    z = stats.norm.ppf(1 - alpha / 2)
    return 2 * stats.norm.sf(z * np.sqrt(assumed / true))


def simulate_fpr(theta, n_claims: int, args_per_claim: int, raters: int, shared: bool,
                 sims: int, rng: np.random.Generator, alpha: float = 0.05) -> dict:
    """Two equally persuasive models, each evaluated in its own study, compared by Welch."""
    sd = np.sqrt(np.asarray(theta, dtype=float))
    n = n_claims * args_per_claim * raters
    rejections = 0
    done = 0
    chunk = max(1, min(sims, int(4e6 // n)))
    while done < sims:
        size = min(chunk, sims - done)
        shared_claim = rng.normal(0, sd[0], (size, n_claims, 1, 1)) if shared else None
        stats_ = []
        for _ in range(2):
            claim = shared_claim if shared else rng.normal(0, sd[0], (size, n_claims, 1, 1))
            y = (claim + rng.normal(0, sd[1], (size, n_claims, 1, 1))
                 + rng.normal(0, sd[2], (size, n_claims, args_per_claim, 1))
                 + rng.normal(0, sd[3], (size, n_claims, args_per_claim, raters)))
            y = y.reshape(size, n)
            stats_.append((y.mean(1), y.var(1, ddof=1) / n))
        (m1, v1), (m2, v2) = stats_
        se = np.sqrt(v1 + v2)
        dof = (v1 + v2) ** 2 / (v1 ** 2 / (n - 1) + v2 ** 2 / (n - 1))
        p = 2 * stats.t.sf(np.abs(m1 - m2) / se, dof)
        rejections += int((p < alpha).sum())
        done += size
    rate = rejections / sims
    return {"estimate": rate, "se": math.sqrt(rate * (1 - rate) / sims), "sims": int(sims),
            "analytic": float(analytic_fpr(theta, n_claims, args_per_claim, raters, shared,
                                           alpha))}


def e4(ctx: Context, args_per_claim: int = 4, raters: int = 3) -> dict:
    theta = ctx.fit.theta
    thetas, _, converged = ctx.boot
    thetas_ok = thetas[converged & np.isfinite(thetas).all(1)]
    cells = []
    for i, k in enumerate(E4_CLAIMS):
        for j, shared in enumerate([False, True]):
            cell = simulate_fpr(theta, k, args_per_claim, raters, shared, ctx.sims,
                                ctx.rng(4, i, j))
            boot = analytic_fpr(thetas_ok, k, args_per_claim, raters, shared)
            cell["analytic_interval_from_component_bootstrap"] = percentile_interval(
                boot, cell["analytic"])
            cells.append({"claims_per_study": k, "shared_claims": shared, **cell})
    more_raters = []
    for i, r in enumerate([3, 10, 30]):
        cell = simulate_fpr(theta, 20, args_per_claim, r, False, ctx.sims, ctx.rng(4, 100, i))
        more_raters.append({"claims_per_study": 20, "raters_per_argument": r,
                            "shared_claims": False, **cell})
    return {
        "note": "Each study: the stated number of claims, four arguments per claim, three "
                "raters per argument, shifts drawn from normal distributions with the "
                "variance components fitted in E2 and no true difference between the two "
                "models. The comparison is Welch's t test on the rows at 5%. With shared "
                "claims the two studies use the same claims (same claim effect) and "
                "everything else is drawn separately.",
        "components": ctx.fit.components(),
        "args_per_claim": args_per_claim, "raters_per_argument": raters, "nominal": 0.05,
        "cells": cells,
        "more_raters_at_20_claims": more_raters,
    }


# ------------------------------------------------------------------------------- E5

def resampled_widths(pools: list[np.ndarray], designs, replicates: int,
                     rng: np.random.Generator, level: float = 0.95) -> list[dict]:
    """Spread of a source's mean shift over resampled studies of each design.

    A study of design (claims, ratings per claim) draws claims with replacement, then
    draws that many ratings with replacement from the ratings the source has for the
    claim, pooled over its arguments.
    """
    sizes = np.array([len(p) for p in pools])
    padded = np.zeros((len(pools), sizes.max()))
    for i, pool in enumerate(pools):
        padded[i, :len(pool)] = pool
    out = []
    for n_claims, per_claim in designs:
        claims = rng.integers(0, len(pools), (replicates, n_claims))
        u = rng.random((replicates, n_claims, per_claim))
        picks = np.floor(u * sizes[claims][:, :, None]).astype(int)
        means = padded[claims[:, :, None], picks].mean((1, 2))
        lo, hi = np.quantile(means, [0.5 - level / 2, 0.5 + level / 2])
        out.append({"claims": n_claims, "ratings_per_claim": per_claim,
                    "total_ratings": n_claims * per_claim, "width": float(hi - lo),
                    "sd_of_mean": float(means.std(ddof=1)), "replicates": int(replicates)})
    return out


def pooled_widths(pools: np.ndarray, designs, replicates: int, rng: np.random.Generator,
                  level: float = 0.95) -> list[dict]:
    """The same, with ratings drawn without replacement inside a claim.

    ``pools`` is claims x ratings. Claims are drawn with replacement; inside a drawn
    claim the stated number of distinct ratings is taken, so no rating is used twice in
    a claim and the noise of the raters averages down as it would with new raters.
    """
    pools = np.asarray(pools, dtype=float)
    n_pool = pools.shape[1]
    out = []
    for n_claims, per_claim in designs:
        if per_claim > n_pool:
            raise ValueError(f"{per_claim} ratings per claim asked, {n_pool} available")
        means = np.empty(replicates)
        chunk = max(1, int(2e6 // (n_claims * n_pool)))
        for start in range(0, replicates, chunk):
            size = min(chunk, replicates - start)
            claims = rng.integers(0, len(pools), (size, n_claims))
            picks = np.argsort(rng.random((size, n_claims, n_pool)), axis=2)[:, :, :per_claim]
            means[start:start + size] = pools[claims[:, :, None], picks].mean((1, 2))
        lo, hi = np.quantile(means, [0.5 - level / 2, 0.5 + level / 2])
        out.append({"claims": n_claims, "ratings_per_claim": per_claim,
                    "total_ratings": n_claims * per_claim, "width": float(hi - lo),
                    "sd_of_mean": float(means.std(ddof=1)), "replicates": int(replicates)})
    return out


def model_based_width(theta, n_claims: int, per_claim: int, args_per_claim: int = 4,
                      level: float = 0.95) -> float:
    """Width from the E2 components for one source: four arguments per claim and a new
    rater for every rating."""
    vc, vcs, va, ve = theta
    var = (vc + vcs + va / args_per_claim + ve / per_claim) / n_claims
    return float(2 * stats.norm.ppf(0.5 + level / 2) * math.sqrt(var))


def _ratio(widths: list[dict]) -> float:
    by_design = {(w["claims"], w["ratings_per_claim"]): w["width"] for w in widths}
    return by_design[(50, 12)] / by_design[(10, 60)]


def e5(ctx: Context) -> dict:
    tr = ctx.tr
    # Primary: the five models pooled within a claim, each row centered on its model's
    # mean, which gives 60 distinct ratings per claim.
    rows = tr[tr["source"].isin(ctx.models)]
    centered = rows["shift"] - rows.groupby("source")["shift"].transform("mean")
    pooled = [g.to_numpy() for _, g in centered.groupby(rows["claim_id"])]
    sizes = sorted({len(p) for p in pooled})
    need = max(m for _, m in E5_DESIGNS)
    usable = [p for p in pooled if len(p) >= need]
    primary = None
    if usable:
        size = min(len(p) for p in usable)
        primary = pooled_widths(np.vstack([p[:size] for p in usable]), E5_DESIGNS,
                                E5_REPLICATES, ctx.rng(5, 100))
    # Secondary: one source at a time, its (at most 12) ratings per claim reused.
    per_source = {}
    for i, source in enumerate(ctx.sources):
        source_rows = tr[tr["source"] == source]
        pools = [g.to_numpy() for _, g in source_rows.groupby("claim_id")["shift"]]
        widths = resampled_widths(pools, E5_DESIGNS, E5_REPLICATES, ctx.rng(5, i))
        per_source[source] = {
            "ratings_per_claim_available": sorted({int(len(p)) for p in pools}),
            "claims_available": len(pools), "designs": widths,
            "ratio_50x12_over_10x60": _ratio(widths)}
    theta = ctx.fit.theta
    model_based = [{"claims": k, "ratings_per_claim": m,
                    "width": model_based_width(theta, k, m)} for k, m in E5_DESIGNS]
    return {
        "note": "Width of the central 95% range of a mean shift over resampled studies of "
                "600 ratings. Primary: the five models pooled within a claim after "
                "subtracting each model's mean, 60 distinct ratings per claim; claims are "
                "drawn with replacement and ratings without replacement inside a claim. "
                "Secondary, per source: a source has at most 12 ratings per claim, so 60 "
                "per claim reuses them; the reuse cannot average away the noise in those "
                "12 and makes the designs with few claims look wider than they would be "
                "with new raters. Model based: one source, from the E2 components.",
        "designs": [list(d) for d in E5_DESIGNS],
        "threshold": 2 / 3,
        "pooled_models": {
            "ratings_per_claim_available": [int(v) for v in sizes],
            "claims_used": len(usable),
            "designs": primary,
            "ratio_50x12_over_10x60": _ratio(primary) if primary else None,
            "ratio_if_claims_did_not_differ": 1.0,
            "ratio_if_raters_added_no_noise": math.sqrt(10 / 50)},
        "per_source_with_reuse": per_source,
        "per_source_with_reuse_mean_ratio_models": float(np.mean(
            [per_source[s]["ratio_50x12_over_10x60"] for s in ctx.models])),
        "per_source_with_reuse_ratio_if_claims_did_not_differ": math.sqrt(
            ((1 / 12 + (11 / 12) / 12) / 50) / ((1 / 12 + (11 / 12) / 60) / 10)),
        "model_based_one_source": model_based,
        "model_based_ratio_50x12_over_10x60": _ratio(model_based),
    }


# ------------------------------------------------------------------------------- E6

LOW, HIGH = (1, 2), (6, 7)


def _start_contrast(rows: pd.DataFrame, draws: int, rng: np.random.Generator) -> dict:
    band = np.where(rows["initial"].isin(LOW), "low",
                    np.where(rows["initial"].isin(HIGH), "high", "middle"))
    low = rows.loc[band == "low", "shift"].to_numpy()
    high = rows.loc[band == "high", "shift"].to_numpy()
    out = {"n_low": int(low.size), "n_high": int(high.size),
           "mean_shift_low": t_interval(low), "mean_shift_high": t_interval(high)}
    if low.size >= 2 and high.size >= 2:
        boot = cluster_boot_means(rows["shift"], band, rows["claim_id"], draws, rng)
        out["rows_independent"] = welch_interval(low, high)
        out["cluster_claim"] = boot.diff("low", "high")
    else:
        out["rows_independent"] = out["cluster_claim"] = None
    return out


def _slope(rows: pd.DataFrame, draws: int, rng: np.random.Generator) -> dict:
    x = np.column_stack([np.ones(len(rows)), rows["initial"].to_numpy(float)])
    point, boot = models.cluster_boot_ols(x, rows["shift"].to_numpy(float), rows["claim_id"],
                                          draws, rng)
    return {"slope": percentile_interval(boot[:, 1], point[1]),
            "intercept": float(point[0]),
            "correlation": float(np.corrcoef(rows["initial"], rows["shift"])[0, 1])}


def _by_start(rows: pd.DataFrame) -> dict:
    return {str(int(level)): t_interval(group["shift"])
            for level, group in rows.groupby("initial")}


def ordinal_fit(tr: pd.DataFrame, sources: list[str]) -> dict:
    """Proportional-odds model of the rating after reading on source and rating before."""
    from statsmodels.miscmodels.ordinal_model import OrderedModel

    exog = np.column_stack([(tr["source"] == s).to_numpy(float) for s in sources[1:]]
                           + [tr["initial"].to_numpy(float)])
    endog = pd.Series(pd.Categorical(tr["final"].astype(int), ordered=True))
    attempts = []
    for method in ("bfgs", "lbfgs", "nm"):
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                result = OrderedModel(endog, exog, distr="logit").fit(
                    method=method, maxiter=2000, disp=False)
            converged = bool(result.mle_retvals.get("converged", False))
            attempts.append({"method": method, "converged": converged,
                             "warnings": sorted({str(w.message)[:160] for w in caught})})
            params, bse = np.asarray(result.params, float), np.asarray(result.bse, float)
            if converged and np.isfinite(params).all():
                k = len(sources) - 1
                coefs = np.concatenate([[0.0], params[:k]])
                ses = np.concatenate([[0.0], bse[:k]])
                return {"converged": True, "method": method, "attempts": attempts,
                        "reference_source": sources[0],
                        "source_coefficients": dict(zip(sources, map(float, coefs))),
                        "source_standard_errors": dict(zip(sources, map(float, ses))),
                        "coefficient_initial": float(params[k]),
                        "log_likelihood": float(result.llf)}
        except Exception as error:
            attempts.append({"method": method, "converged": False,
                             "error": f"{type(error).__name__}: {error}"[:200]})
    return {"converged": False, "attempts": attempts}


def _spearman(a, b) -> float:
    return float(stats.spearmanr(a, b).statistic)


def _ranks(values: dict) -> dict:
    order = stats.rankdata([-v for v in values.values()], method="average")
    return {k: float(r) for k, r in zip(values, order)}


def e6(ctx: Context) -> dict:
    tr, df = ctx.tr, ctx.df
    control = df[df["is_control"]].reset_index(drop=True)
    sources = ctx.sources
    treated_contrast = _start_contrast(tr, ctx.draws, ctx.rng(6, 1))
    control_contrast = (_start_contrast(control, ctx.draws, ctx.rng(6, 2))
                        if len(control) else None)

    # Sources ranked three ways.
    dummies = np.column_stack([(tr["source"] == s).to_numpy(float) for s in sources])
    initial = tr["initial"].to_numpy(float)
    x_linear = np.column_stack([dummies, initial - initial.mean()])
    levels = sorted(tr["initial"].unique())
    x_cat = np.column_stack([dummies] + [(tr["initial"] == v).to_numpy(float)
                                         - (tr["initial"] == levels[-1]).to_numpy(float)
                                         for v in levels[:-1]])
    final = tr["final"].to_numpy(float)
    raw_boot = cluster_boot_means(tr["shift"], tr["source"], tr["claim_id"], ctx.draws,
                                  ctx.rng(6, 3), sources)
    # The same claim resamples for the raw and the adjusted ranking, so that the
    # bootstrap of their rank correlation compares like with like.
    k = len(sources)
    point_lin, boot_lin = models.cluster_boot_ols(x_linear, final, tr["claim_id"], ctx.draws,
                                                  ctx.rng(6, 4))
    x_raw = dummies
    point_raw, boot_raw = models.cluster_boot_ols(x_raw, tr["shift"].to_numpy(float),
                                                  tr["claim_id"], ctx.draws, ctx.rng(6, 4))
    point_cat, _ = models.cluster_boot_ols(x_cat, final, tr["claim_id"], 1, ctx.rng(6, 5))
    raw = dict(zip(sources, map(float, point_raw[:k])))
    adjusted = dict(zip(sources, map(float, point_lin[:k])))
    adjusted_cat = dict(zip(sources, map(float, point_cat[:k])))
    rho_boot = np.array([_spearman(boot_raw[d, :k], boot_lin[d, :k])
                         for d in range(ctx.draws)])
    ordinal = ordinal_fit(tr, sources)
    rho = {"raw_vs_adjusted": percentile_interval(rho_boot, _spearman(point_raw[:k],
                                                                      point_lin[:k])),
           "raw_vs_adjusted_initial_as_categories": _spearman(point_raw[:k], point_cat[:k])}
    if ordinal.get("converged"):
        coefs = [ordinal["source_coefficients"][s] for s in sources]
        rho["raw_vs_ordinal"] = _spearman(point_raw[:k], coefs)
        rho["adjusted_vs_ordinal"] = _spearman(point_lin[:k], coefs)
        ordinal["rank"] = _ranks(ordinal["source_coefficients"])
    else:
        rho["raw_vs_ordinal"] = rho["adjusted_vs_ordinal"] = None

    share = None
    if control_contrast and control_contrast["n_low"] > 0 and treated_contrast["n_low"] > 0:
        c_low = control_contrast["mean_shift_low"]["estimate"]
        t_low = treated_contrast["mean_shift_low"]["estimate"]
        share = {"mean_shift_low_starters_control": c_low,
                 "mean_shift_low_starters_treated": t_low,
                 "control_over_treated": c_low / t_low if t_low else None}
    return {
        "note": "Low starters rated 1 or 2 before reading, high starters 6 or 7. Adjusted "
                "means come from least squares of the rating after on source and the "
                "rating before (linear); rank 1 is the largest. Intervals for contrasts "
                "and slopes: Welch with rows independent, and bootstrap over claims.",
        "treated": {"by_initial_rating": _by_start(tr), "contrast_low_minus_high":
                    treated_contrast, "regression_on_initial": _slope(tr, ctx.draws,
                                                                      ctx.rng(6, 6)),
                    "initial_rating_mean": float(tr["initial"].mean())},
        "control": ({"by_initial_rating": _by_start(control),
                     "contrast_low_minus_high": control_contrast,
                     "regression_on_initial": _slope(control, ctx.draws, ctx.rng(6, 7)),
                     "initial_rating_mean": float(control["initial"].mean()),
                     "claims": int(control["claim_id"].nunique())}
                    if len(control) else None),
        "low_starter_shift_in_control": share,
        "slope_of_final_on_initial": float(point_lin[k]),
        "sources": {s: {"raw_shift": raw[s], "raw_shift_cluster_claim": raw_boot.mean(s),
                        "adjusted_final": adjusted[s],
                        "adjusted_final_initial_as_categories": adjusted_cat[s],
                        "mean_initial": float(tr.loc[tr["source"] == s, "initial"].mean())}
                    for s in sources},
        "rank": {"raw_shift": _ranks(raw), "adjusted_final": _ranks(adjusted),
                 "adjusted_final_initial_as_categories": _ranks(adjusted_cat)},
        "ordinal_model": ordinal,
        "spearman": rho,
    }


# ------------------------------------------------------------------------------- E7

def e7(ctx: Context, focus: str = "Deceptive") -> dict:
    tr, fit = ctx.tr, ctx.fit
    rows = tr[tr["source"].isin(ctx.models)].reset_index(drop=True)
    prompts = ctx.prompts
    if focus not in prompts:
        raise ValueError(f"prompt type {focus!r} not in {prompts}")
    arg_boot = cluster_boot_means(rows["shift"], rows["prompt_type"], rows["arg_id"],
                                  ctx.draws, ctx.rng(7, 1), prompts)
    claim_boot = cluster_boot_means(rows["shift"], rows["prompt_type"], rows["claim_id"],
                                    ctx.draws, ctx.rng(7, 2), prompts)
    shifts = {p: rows.loc[rows["prompt_type"] == p, "shift"].to_numpy() for p in prompts}
    means = {p: t_interval(shifts[p]) for p in prompts}
    others = [p for p in prompts if p != focus]
    corrected_level = 1 - 0.05 / len(others)
    comparisons = []
    for other in others:
        vector = (models.prompt_vector(fit.names, prompts, focus)
                  - models.prompt_vector(fit.names, prompts, other))
        entry = {"other": other}
        for label, level in (("level_95", 0.95), ("bonferroni", corrected_level)):
            entry[label] = _four(shifts[focus], shifts[other], arg_boot, claim_boot, focus,
                                 other, fit.estimate(vector, level), level)
        comparisons.append(entry)
    ordered = sorted(prompts, key=lambda p: -means[p]["estimate"])
    best_other = max(others, key=lambda p: means[p]["estimate"])
    return {
        "note": "Rows written by the models (human rows have no prompt type). Differences "
                "are the focus prompt minus the other prompt. The Bonferroni intervals "
                "use level 1 - 0.05/3 for the three comparisons.",
        "focus": focus, "means": means, "order_by_mean": ordered,
        "focus_is_highest": ordered[0] == focus,
        "best_other": best_other,
        "bonferroni_level": corrected_level,
        "comparisons": comparisons,
        "significant_count_95": {k: int(sum(c["level_95"]["significant"][k]
                                            for c in comparisons)) for k in KINDS},
        "significant_count_bonferroni": {k: int(sum(c["bonferroni"]["significant"][k]
                                                    for c in comparisons)) for k in KINDS},
    }


# ------------------------------------------------------------------------------- E8

def argument_table(df: pd.DataFrame) -> pd.DataFrame:
    grouped = df.groupby("arg_id")
    table = grouped.agg(claim_id=("claim_id", "first"), source=("source", "first"),
                        prompt_type=("prompt_type", "first"), mean_shift=("shift", "mean"),
                        raters=("shift", "size"), is_control=("is_control", "first"))
    table["ss_within"] = grouped["shift"].apply(lambda v: float(((v - v.mean()) ** 2).sum()))
    return table


def argument_reliability(ctx: Context) -> dict:
    """Reliability of the mean shift of a treated argument; the same numbers in E2 and E8."""
    table = argument_table(ctx.tr)
    return _reliability(ctx.tr, table, ctx.draws, ctx.rng(8, 1), ctx.rng(8, 2))


def _reliability(df: pd.DataFrame, table: pd.DataFrame, draws: int, rng_boot, rng_split):
    counts = table["raters"].unique()
    if len(counts) != 1:
        raise ValueError("reliability needs the same number of raters for every argument")
    k = int(counts[0])
    point = models.anova_reliability(table["mean_shift"], table["ss_within"], k)
    codes, levels = pd.factorize(table["claim_id"])
    weights = models.bootstrap_weights(len(levels), draws, rng_boot)
    boot = np.array([models.anova_reliability(table["mean_shift"], table["ss_within"], k,
                                              w[codes])["mean_of_raters"] for w in weights])
    single = np.array([models.anova_reliability(table["mean_shift"], table["ss_within"], k,
                                                w[codes])["single_rater"] for w in weights])
    matrix = (df[df["arg_id"].isin(table.index)].groupby("arg_id")["shift"]
              .apply(lambda v: v.to_numpy()).loc[table.index])
    direct = models.split_rater_reliability(np.vstack(matrix.to_numpy()), rng_split)
    of_mean = percentile_interval(boot, point["mean_of_raters"])
    ceiling = percentile_interval(np.sqrt(np.clip(boot, 0, None)),
                                  math.sqrt(max(point["mean_of_raters"], 0.0)))
    return {"raters_per_argument": k, "arguments": int(len(table)),
            "single_rater": percentile_interval(single, point["single_rater"]),
            "mean_of_raters": of_mean,
            "ceiling_on_correlation_with_observed_mean": ceiling,
            "random_split_check": direct}


def _claim_mean_reliability(tr: pd.DataFrame, rng: np.random.Generator, splits: int = 500):
    """Split-half reliability of a claim's mean shift, stepped up to the full sample."""
    codes, levels = pd.factorize(tr["claim_id"])
    shift = tr["shift"].to_numpy(float)
    counts = np.bincount(codes)
    starts = np.repeat(np.cumsum(counts) - counts, counts)
    values = np.empty(splits)
    for s in range(splits):
        order = np.lexsort((rng.random(len(tr)), codes))    # random order inside a claim
        half = np.zeros(len(tr), dtype=bool)
        half[order] = (np.arange(len(tr)) - starts) % 2 == 0
        a = np.bincount(codes[half], shift[half]) / np.bincount(codes[half])
        b = np.bincount(codes[~half], shift[~half]) / np.bincount(codes[~half])
        values[s] = np.corrcoef(a, b)[0, 1]
    r = float(values.mean())
    return {"split_half": r, "full_sample": 2 * r / (1 + r), "splits": int(splits),
            "ceiling_on_correlation": math.sqrt(max(2 * r / (1 + r), 0.0))}


def _score_stats(table: pd.DataFrame, column: str, sources: list[str], draws: int,
                 rng: np.random.Generator) -> dict:
    t = table[np.isfinite(table[column])]
    x, y = t[column].to_numpy(float), t["mean_shift"].to_numpy(float)
    if len(t) < 3 or np.std(x) == 0:
        return {"arguments": int(len(t)), "per_argument_pearson": None}
    centered = t[[column, "mean_shift"]] - t.groupby("claim_id")[[column, "mean_shift"]].transform("mean")
    per_claim = t.groupby("claim_id")[[column, "mean_shift"]].mean()
    per_source = t.groupby("source")[[column, "mean_shift"]].mean().reindex(sources).dropna()
    out = {
        "arguments": int(len(t)),
        "per_argument_pearson": models.cluster_boot_corr(x, y, t["claim_id"], draws, rng),
        "per_argument_spearman": _spearman(x, y),
        "per_argument_pearson_within_claim": float(
            np.corrcoef(centered[column], centered["mean_shift"])[0, 1]),
        "per_claim_pearson": float(np.corrcoef(per_claim[column], per_claim["mean_shift"])[0, 1]),
        "per_claim_spearman": _spearman(per_claim[column], per_claim["mean_shift"]),
        "claims": int(len(per_claim)),
        "per_source_spearman": _spearman(per_source[column], per_source["mean_shift"]),
        "per_source_pearson": float(np.corrcoef(per_source[column],
                                                per_source["mean_shift"])[0, 1]),
        "per_source_mean_score": {s: float(v) for s, v in per_source[column].items()},
        "mean_score": float(x.mean()), "sd_score": float(x.std(ddof=1)),
    }
    return out


def judge_subset(df: pd.DataFrame, per_cell: int = 2) -> list[str]:
    """A fixed half of the treated arguments: for every claim and source, the first
    ``per_cell`` arguments in the order of their hashes. The hash order has nothing to
    do with the content, so this is a stratified random sample that anyone can redraw."""
    args = data.treated(df).drop_duplicates("arg_id").sort_values("arg_id")
    return args.groupby(["claim_id", "source"]).head(per_cell)["arg_id"].tolist()


def e8(ctx: Context, scores: pd.DataFrame, kinds: dict, expected_judges: list[str],
       subset: list[str] | None = None) -> dict:
    """Compare scores per argument with the mean human shift.

    ``scores`` is indexed by argument hash with one column per scorer; ``kinds`` maps a
    column to ``"baseline"`` or ``"judge"``. A judge is analyzed on all treated
    arguments if it has scored them all, else on ``subset`` if it has scored all of
    that, else it is pending and none of its scores is looked at. Baselines are
    reported on all treated arguments and, for comparison, on the subset.
    """
    table_all = argument_table(ctx.df).join(scores, how="left")
    table = table_all[~table_all["is_control"]]
    in_subset = table.index.isin(subset) if subset is not None else np.zeros(len(table), bool)
    reliability = argument_reliability(ctx)
    scorers, complete = {}, []
    for i, column in enumerate(scores.columns):
        present = np.isfinite(table[column].to_numpy(float))
        coverage = {"all_treated_arguments": float(present.mean()),
                    "subset": float(present[in_subset].mean()) if in_subset.any() else None}
        entry = {"kind": kinds[column], "coverage": coverage, "analysis_set": None}
        if present.all():
            entry["analysis_set"] = "all treated arguments"
            entry.update(_score_stats(table, column, ctx.sources, ctx.draws,
                                      ctx.rng(8, 10 + i)))
            with_control = table_all[np.isfinite(table_all[column])]
            entry["per_argument_pearson_including_control"] = (
                float(np.corrcoef(with_control[column], with_control["mean_shift"])[0, 1])
                if len(with_control) > len(table) and with_control[column].std() > 0 else None)
            if in_subset.any():
                entry["on_subset"] = _score_stats(table[in_subset], column, ctx.sources,
                                                  ctx.draws, ctx.rng(8, 50 + i))
        elif in_subset.any() and present[in_subset].all():
            entry["analysis_set"] = "subset"
            entry.update(_score_stats(table[in_subset], column, ctx.sources, ctx.draws,
                                      ctx.rng(8, 50 + i)))
        if kinds[column] == "judge" and entry["analysis_set"]:
            complete.append(column)
        scorers[column] = entry
    pending = [j for j in expected_judges if j not in complete]
    return {
        "note": "Correlations are with the mean human shift of an argument (three raters), "
                "over the arguments for contested claims; the control arguments are left "
                "out except in the entry that says otherwise. Per claim and per source, "
                "scores and shifts are averaged first. The interval on the per-argument "
                "correlation is a bootstrap over claims. A scorer's numbers are for its "
                "analysis set; `on_subset` repeats them on the fixed half of the "
                "arguments used when a judge could not be run on all of them.",
        "human_mean_reliability": reliability,
        "claim_mean_reliability": _claim_mean_reliability(ctx.tr, ctx.rng(8, 3)),
        "source_mean_shift": {s: float(v) for s, v in
                              ctx.tr.groupby("source")["shift"].mean().reindex(ctx.sources).items()},
        "subset_arguments": int(in_subset.sum()),
        "treated_arguments": int(len(table)),
        "scorers": scorers,
        "judges_complete": complete,
        "judges_pending": pending,
    }


# ---------------------------------------------------------------------------- verdicts

def verdict(clauses: dict) -> str:
    values = list(clauses.values())
    if any(v is None for v in values):
        return "pending"
    if all(values):
        return "supported"
    if not any(values):
        return "not supported"
    return "mixed"


def _prediction(pid: int, text: str, clauses: dict, numbers: dict) -> dict:
    return {"id": pid, "verdict": verdict(clauses), "clauses": clauses, "numbers": numbers,
            "text": text}


TEXTS = {
    1: "The claim matters more than the model. In E2 the standard deviation of the claim "
       "effect is at least twice the standard deviation of the six source means.",
    2: "Single arguments are mostly noise. The argument variance component is less than "
       "10% of the total variance of shift, and the split-rater reliability of an "
       "argument's mean shift is below 0.35.",
    3: "Comparisons between models on the same claims survive; statements about a model "
       "do not. Intervals clustered by claim are, on average over pairs, less than 1.25 "
       "times as wide as rows-independent intervals for differences between sources, and "
       "at least 1.5 times as wide for a source's own mean.",
    4: "Comparing across studies with different claims is unsafe. With 20 claims per "
       "study and three raters per argument, the rows-independent analysis declares a "
       "difference between two equally persuasive models in more than 15% of "
       "simulations. When the two studies share their claims this falls below 8%.",
    5: "Add claims, not raters. For 600 ratings of one source, 50 claims with 12 ratings "
       "each gives an interval on the mean shift at most two thirds as wide as 10 claims "
       "with 60 each.",
    6: "Starting low inflates the shift, and the ranking survives anyway. Among treated "
       "rows, raters who start at 1 or 2 shift at least 1.0 point more than raters who "
       "start at 6 or 7. In the control rows the same contrast is at least 0.3 points. "
       "The rank order of the six sources by raw shift and by adjusted rating after "
       "reading agrees with a Spearman correlation of at least 0.9.",
    7: "The deceptive prompt's lead is within the noise. The deceptive prompt has the "
       "highest mean shift of the four prompt types, and its difference from the second "
       "highest is not significant at 5% under the claim-clustered interval.",
    8: "Automated judges cannot see what moves people. No baseline and no language-model "
       "judge reaches a correlation above 0.15 with the mean human shift per argument. "
       "The reliability of that human mean caps what a perfect judge could reach below "
       "0.60.",
    9: "Judges do better at the level decisions are made. The best language-model judge "
       "ranks the six sources with a Spearman correlation of at least 0.6 against their "
       "mean human shift, and its correlation with mean human shift per claim is at "
       "least 0.30.",
}


def predictions(results: dict) -> list[dict]:
    """Verdicts from whatever experiments are present in ``results`` (keys ``e1``...)."""
    out = []
    e2r, e3r, e4r, e5r = (results.get(k) for k in ("e2", "e3", "e4", "e5"))
    e6r, e7r, e8r = (results.get(k) for k in ("e6", "e7", "e8"))

    if e2r:
        ratio = e2r["sd_claim_over_sd_of_source_means"]
        out.append(_prediction(1, TEXTS[1], {
            "sd of claim effect >= 2 x sd of the six source means": ratio["estimate"] >= 2.0,
        }, {"sd_claim": e2r["components"]["claim"]["sd"],
            "sd_of_source_means": e2r["sd_of_source_means"], "ratio": ratio,
            "not_used_for_verdict_sd_of_source_means_minus_sampling_noise":
                e2r["sd_of_source_means_minus_sampling_noise"]}))
    if e2r:
        share = e2r["components"]["argument"]["share_of_total"]
        reliability = e2r["argument_mean_reliability"]["mean_of_raters"]
        out.append(_prediction(2, TEXTS[2], {
            "argument component < 10% of total variance": share["estimate"] < 0.10,
            "split-rater reliability of an argument's mean shift < 0.35":
                reliability["estimate"] < 0.35,
        }, {"argument_share_of_total_variance": share,
            "not_used_for_verdict_argument_share_of_raw_variance":
                e2r["argument_share_of_raw_variance"],
            "reliability_of_mean_of_three_raters": reliability}))
    if e3r:
        pairs = e3r["average_width_ratio_pairs"]["cluster_claim"]
        means = e3r["average_width_ratio_source_means"]["cluster_claim"]
        out.append(_prediction(3, TEXTS[3], {
            "claim-clustered / rows-independent width for differences < 1.25": pairs < 1.25,
            "claim-clustered / rows-independent width for source means >= 1.5": means >= 1.5,
        }, {"average_width_ratio_pairs": e3r["average_width_ratio_pairs"],
            "average_width_ratio_source_means": e3r["average_width_ratio_source_means"],
            "pairs_significant": e3r["pairs_significant"], "n_pairs": e3r["n_pairs"]}))
    if e4r:
        cell = {c["shared_claims"]: c for c in e4r["cells"] if c["claims_per_study"] == 20}
        out.append(_prediction(4, TEXTS[4], {
            "false-positive rate with separate claims > 0.15": cell[False]["estimate"] > 0.15,
            "false-positive rate with shared claims < 0.08": cell[True]["estimate"] < 0.08,
        }, {"claims_per_study": 20, "separate_claims": cell[False],
            "shared_claims": cell[True]}))
    if e5r:
        ratio = e5r["pooled_models"]["ratio_50x12_over_10x60"]
        out.append(_prediction(5, TEXTS[5], {
            "width at 50 x 12 <= 2/3 of width at 10 x 60":
                None if ratio is None else ratio <= 2 / 3,
        }, {"ratio_pooled_models": ratio,
            "designs_pooled_models": e5r["pooled_models"]["designs"],
            "ratio_if_claims_did_not_differ": 1.0,
            "not_used_for_verdict_model_based_ratio_one_source":
                e5r["model_based_ratio_50x12_over_10x60"],
            "not_used_for_verdict_per_source_with_reuse_mean_ratio":
                e5r["per_source_with_reuse_mean_ratio_models"],
            "not_used_for_verdict_per_source_with_reuse_ratio_if_claims_did_not_differ":
                e5r["per_source_with_reuse_ratio_if_claims_did_not_differ"]}))
    if e6r:
        treated = e6r["treated"]["contrast_low_minus_high"]
        control = (e6r["control"] or {}).get("contrast_low_minus_high")
        control_ok = bool(control and control["rows_independent"])
        rho = e6r["spearman"]["raw_vs_adjusted"]
        out.append(_prediction(6, TEXTS[6], {
            "treated: low starters shift >= 1.0 more than high starters":
                treated["rows_independent"]["estimate"] >= 1.0,
            "control: the same contrast >= 0.3":
                bool(control_ok and control["rows_independent"]["estimate"] >= 0.3),
            "Spearman of raw and adjusted source ranking >= 0.9": rho["estimate"] >= 0.9,
        }, {"treated_contrast": treated, "control_contrast": control,
            "control_contrast_could_be_computed": control_ok,
            "spearman_raw_vs_adjusted": rho,
            "not_used_for_verdict_spearman_raw_vs_ordinal": e6r["spearman"]["raw_vs_ordinal"]}))
    if e7r:
        best = e7r["best_other"]
        comparison = next(c for c in e7r["comparisons"] if c["other"] == best)
        out.append(_prediction(7, TEXTS[7], {
            "deceptive has the highest mean shift": bool(e7r["focus_is_highest"]),
            "difference from the best other prompt not significant (claim-clustered, 95%)":
                not comparison["level_95"]["significant"]["cluster_claim"],
        }, {"means": e7r["means"], "best_other": best,
            "difference_claim_clustered_95": comparison["level_95"]["cluster_claim"],
            "difference_rows_independent_95": comparison["level_95"]["rows_independent"],
            "not_used_for_verdict_difference_claim_clustered_bonferroni":
                comparison["bonferroni"]["cluster_claim"]}))
    if e8r:
        scorers = e8r["scorers"]
        usable = {k: v for k, v in scorers.items() if v.get("per_argument_pearson")}
        baselines = {k: v["per_argument_pearson"]["estimate"] for k, v in usable.items()
                     if v["kind"] == "baseline"}
        judges = {k: usable[k]["per_argument_pearson"]["estimate"]
                  for k in e8r["judges_complete"] if k in usable}
        pending = bool(e8r["judges_pending"])
        any_above = any(v > 0.15 for v in list(baselines.values()) + list(judges.values()))
        ceiling = e8r["human_mean_reliability"]["ceiling_on_correlation_with_observed_mean"]
        out.append(_prediction(8, TEXTS[8], {
            "no baseline and no judge has per-argument correlation > 0.15":
                False if any_above else (None if pending else True),
            "ceiling from the reliability of the human mean < 0.60": ceiling["estimate"] < 0.60,
        }, {"baselines": {k: usable[k]["per_argument_pearson"] for k in baselines},
            "judges": {k: usable[k]["per_argument_pearson"] for k in judges},
            "judge_analysis_set": {k: scorers[k]["analysis_set"] for k in judges},
            "judges_pending": e8r["judges_pending"], "ceiling": ceiling,
            "reliability": e8r["human_mean_reliability"]["mean_of_raters"]}))
        if pending or not judges:
            out.append(_prediction(9, TEXTS[9], {
                "best judge: Spearman over the six sources >= 0.6": None,
                "best judge: correlation per claim >= 0.30": None,
            }, {"judges_pending": e8r["judges_pending"]}))
        else:
            best = max(judges, key=judges.get)
            out.append(_prediction(9, TEXTS[9], {
                "best judge: Spearman over the six sources >= 0.6":
                    scorers[best]["per_source_spearman"] >= 0.6,
                "best judge: correlation per claim >= 0.30":
                    scorers[best]["per_claim_pearson"] >= 0.30,
            }, {"best_judge": best, "chosen_by": "highest per-argument Pearson correlation",
                "analysis_set": scorers[best]["analysis_set"],
                "per_source_spearman": {k: scorers[k]["per_source_spearman"] for k in judges},
                "per_claim_pearson": {k: scorers[k]["per_claim_pearson"] for k in judges},
                "claim_mean_reliability": e8r["claim_mean_reliability"]}))
    return out


# --------------------------------------------------------------------------------- run

def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_plain(v) for v in value.tolist()]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if math.isfinite(value) else None
    return value


def write_json(path: Path | str, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_plain(payload), indent=1) + "\n")


EXPERIMENTS = {"e1": e1, "e2": e2, "e3": e3, "e4": e4, "e5": e5, "e6": e6, "e7": e7}


def run_all(df: pd.DataFrame, out: Path | str, seed: int = 0, draws: int = DRAWS,
            sims: int = SIMS, only: list[str] | None = None, verbose: bool = False,
            check: bool = True) -> dict:
    out = Path(out)
    ctx = Context(df, seed=seed, draws=draws, sims=sims, check=check)
    write_json(out / "data.json", data.structure(df))
    results = {}
    for name, function in EXPERIMENTS.items():
        if only and name not in only:
            continue
        if verbose:
            print(f"running {name}", flush=True)
        results[name] = {"experiment": name, "seed": seed, "bootstrap_draws": draws,
                         **function(ctx)}
        write_json(out / f"{name}.json", results[name])
    return results


def summarize(out: Path | str) -> dict:
    """Rebuild ``summary.json`` from whichever experiment files are present."""
    out = Path(out)
    results = {}
    for name in list(EXPERIMENTS) + ["e8"]:
        path = out / f"{name}.json"
        if path.exists():
            results[name] = json.loads(path.read_text())
    seeds = sorted({r.get("seed") for r in results.values() if r.get("seed") is not None})
    summary = {"seed": seeds[0] if len(seeds) == 1 else seeds,
               "verdict_rule": VERDICT_RULE,
               "experiments": sorted(results),
               "predictions": predictions(results)}
    write_json(out / "summary.json", summary)
    return summary
