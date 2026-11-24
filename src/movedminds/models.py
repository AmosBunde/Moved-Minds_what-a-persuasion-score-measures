"""Intervals and the mixed model.

Four kinds of interval for a mean or a difference of means:

- rows independent: the t interval (Welch for a difference);
- clustered by argument, clustered by claim: the percentile bootstrap over that unit;
- mixed model: estimate plus or minus a normal quantile times the standard error from a
  linear mixed model with random effects for claim, claim by source and argument.

The mixed model is fitted here by restricted maximum likelihood. Every random effect is
nested in a claim, so the covariance of the rows is block diagonal by claim and the
likelihood is a sum over small blocks. That makes a fit take a fraction of a second,
which is what allows a bootstrap over claims for the variance components.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import optimize, stats

from .data import HUMAN_SOURCE, NO_PROMPT

COMPONENTS = ["claim", "claim_source", "argument", "residual"]


# --------------------------------------------------------------------------- intervals

def t_interval(x, level: float = 0.95) -> dict:
    """Mean with the interval that treats the rows as independent."""
    x = np.asarray(x, dtype=float)
    n = x.size
    mean = float(x.mean()) if n else float("nan")
    if n < 2:
        return {"estimate": mean, "lo": float("nan"), "hi": float("nan"),
                "se": float("nan"), "n": int(n)}
    se = float(x.std(ddof=1) / np.sqrt(n))
    half = float(stats.t.ppf(0.5 + level / 2, n - 1) * se)
    return {"estimate": mean, "lo": mean - half, "hi": mean + half, "se": se, "n": int(n)}


def welch_interval(x, y, level: float = 0.95) -> dict:
    """Difference of means (x minus y) with Welch's interval and two-sided p value."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    diff = float(x.mean() - y.mean())
    vx, vy = x.var(ddof=1) / x.size, y.var(ddof=1) / y.size
    se = float(np.sqrt(vx + vy))
    if se == 0:
        return {"estimate": diff, "lo": diff, "hi": diff, "se": 0.0, "p": float("nan"),
                "n": [int(x.size), int(y.size)]}
    dof = (vx + vy) ** 2 / (vx ** 2 / (x.size - 1) + vy ** 2 / (y.size - 1))
    half = float(stats.t.ppf(0.5 + level / 2, dof) * se)
    p = float(2 * stats.t.sf(abs(diff) / se, dof))
    return {"estimate": diff, "lo": diff - half, "hi": diff + half, "se": se, "p": p,
            "n": [int(x.size), int(y.size)]}


def percentile_interval(draws, estimate: float, level: float = 0.95) -> dict:
    draws = np.asarray(draws, dtype=float)
    ok = draws[np.isfinite(draws)]
    lo, hi = np.quantile(ok, [0.5 - level / 2, 0.5 + level / 2]) if ok.size else (np.nan, np.nan)
    return {"estimate": float(estimate), "lo": float(lo), "hi": float(hi),
            "se": float(ok.std(ddof=1)) if ok.size > 1 else float("nan"),
            "draws": int(ok.size)}


def normal_interval(estimate: float, se: float, level: float = 0.95) -> dict:
    half = float(stats.norm.ppf(0.5 + level / 2) * se)
    return {"estimate": float(estimate), "lo": float(estimate - half),
            "hi": float(estimate + half), "se": float(se)}


def excludes_zero(interval: dict) -> bool:
    return bool(interval["lo"] > 0 or interval["hi"] < 0)


def width(interval: dict) -> float:
    return float(interval["hi"] - interval["lo"])


def bootstrap_weights(n_clusters: int, draws: int, rng: np.random.Generator) -> np.ndarray:
    """How many times each cluster appears in each bootstrap sample (draws x clusters)."""
    return rng.multinomial(n_clusters, np.full(n_clusters, 1.0 / n_clusters), size=draws)


@dataclass
class GroupBoot:
    """Bootstrap draws of group means when whole clusters are resampled."""
    levels: list
    estimate: np.ndarray      # (groups,)
    draws: np.ndarray         # (draws, groups)

    def index(self, level) -> int:
        return self.levels.index(level)

    def mean(self, level, conf: float = 0.95) -> dict:
        j = self.index(level)
        return percentile_interval(self.draws[:, j], self.estimate[j], conf)

    def diff(self, a, b, conf: float = 0.95) -> dict:
        i, j = self.index(a), self.index(b)
        return percentile_interval(self.draws[:, i] - self.draws[:, j],
                                   self.estimate[i] - self.estimate[j], conf)


def cluster_boot_means(values, groups, clusters, draws: int, rng: np.random.Generator,
                       levels: list | None = None) -> GroupBoot:
    """Means of ``values`` within ``groups`` under a bootstrap over ``clusters``.

    A group mean in a bootstrap sample is the ratio of the resampled sum to the resampled
    count, so groups of unequal and random size are handled without special cases.
    """
    values = np.asarray(values, dtype=float)
    group_codes, group_levels = pd.factorize(np.asarray(groups), sort=True)
    if levels is None:
        levels = list(group_levels)
    cluster_codes, cluster_levels = pd.factorize(np.asarray(clusters))
    n_groups, n_clusters = len(group_levels), len(cluster_levels)
    sums = np.zeros((n_clusters, n_groups))
    counts = np.zeros((n_clusters, n_groups))
    np.add.at(sums, (cluster_codes, group_codes), values)
    np.add.at(counts, (cluster_codes, group_codes), 1.0)
    weights = bootstrap_weights(n_clusters, draws, rng).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = (weights @ sums) / (weights @ counts)
        point = sums.sum(0) / counts.sum(0)
    order = [list(group_levels).index(level) for level in levels]
    return GroupBoot(levels=list(levels), estimate=point[order], draws=boot[:, order])


# ----------------------------------------------------------------------- mixed model

def fixed_design(df: pd.DataFrame, sources: list[str], prompts: list[str]):
    """Source indicators plus sum-to-zero prompt contrasts (zero for human rows).

    With this coding a model's coefficient is its mean over the prompt types, equally
    weighted, and the human coefficient is the human mean; prompt effects are deviations
    from the mean of the prompt types among model rows.
    """
    columns, names = [], []
    for source in sources:
        columns.append((df["source"] == source).to_numpy(float))
        names.append(f"source[{source}]")
    last = prompts[-1]
    has_prompt = df["prompt_type"].isin(prompts).to_numpy()
    for prompt in prompts[:-1]:
        column = ((df["prompt_type"] == prompt).to_numpy(float)
                  - (df["prompt_type"] == last).to_numpy(float))
        columns.append(np.where(has_prompt, column, 0.0))
        names.append(f"prompt[{prompt}]")
    return np.column_stack(columns), names


def source_vector(names: list[str], source: str) -> np.ndarray:
    vector = np.zeros(len(names))
    vector[names.index(f"source[{source}]")] = 1.0
    return vector


def prompt_vector(names: list[str], prompts: list[str], prompt: str) -> np.ndarray:
    """The linear combination of coefficients that gives a prompt type's effect."""
    vector = np.zeros(len(names))
    coded = [names.index(f"prompt[{p}]") for p in prompts[:-1]]
    if prompt == prompts[-1]:
        vector[coded] = -1.0
    else:
        vector[names.index(f"prompt[{prompt}]")] = 1.0
    return vector


@dataclass
class Blocks:
    """Argument means arranged by claim and padded to a common block size.

    The fixed effects are constant within an argument, so the likelihood splits exactly
    into a part for the argument means (blocks of about two dozen means per claim) and a
    part for the raters around their argument mean, which involves only the residual
    variance through ``ss_within`` and ``dof_within``.
    """
    y: np.ndarray           # (claims, n) argument means
    x: np.ndarray           # (claims, n, p)
    m: np.ndarray           # (4, claims, n, n): one covariance pattern per component
    pad: np.ndarray         # (claims, n, n): identity on the padded positions
    sizes: np.ndarray       # (claims,) rows per claim
    ss_within: np.ndarray   # (claims,) raters around their argument mean
    dof_within: np.ndarray  # (claims,)
    claims: list

    @property
    def n_rows(self) -> int:
        return int(self.sizes.sum())


def build_blocks(y, x, claim, claim_source, argument) -> Blocks:
    frame = pd.DataFrame({"y": np.asarray(y, dtype=float), "claim": np.asarray(claim),
                          "cs": np.asarray(claim_source), "arg": np.asarray(argument)})
    x = np.asarray(x, dtype=float)
    grouped = frame.groupby("arg", sort=False)
    first = grouped.head(1).index.to_numpy()
    arg_of_row = grouped.ngroup().to_numpy()
    if not np.allclose(x, x[first][arg_of_row]):
        raise ValueError("fixed effects must be constant within an argument")
    if (grouped["claim"].nunique() > 1).any() or (grouped["cs"].nunique() > 1).any():
        raise ValueError("an argument must belong to one claim and one source")
    means = grouped["y"].mean().to_numpy()
    counts = grouped["y"].size().to_numpy()
    ss = grouped["y"].apply(lambda v: float(((v - v.mean()) ** 2).sum())).to_numpy()
    arg_claim = frame["claim"].to_numpy()[first]
    arg_cs = frame["cs"].to_numpy()[first]
    arg_x = x[first]

    claim_codes, claim_levels = pd.factorize(arg_claim)
    cs_codes, _ = pd.factorize(arg_cs)
    n_claims = len(claim_levels)
    per_claim = np.bincount(claim_codes, minlength=n_claims)
    n, p = int(per_claim.max()), x.shape[1]
    ys = np.zeros((n_claims, n))
    xs = np.zeros((n_claims, n, p))
    m = np.zeros((4, n_claims, n, n))
    pad = np.zeros((n_claims, n, n))
    sizes = np.zeros(n_claims)
    ss_within = np.zeros(n_claims)
    dof_within = np.zeros(n_claims)
    for c in range(n_claims):
        rows = np.flatnonzero(claim_codes == c)
        k = rows.size
        ys[c, :k] = means[rows]
        xs[c, :k] = arg_x[rows]
        m[0, c, :k, :k] = 1.0
        m[1, c, :k, :k] = cs_codes[rows][:, None] == cs_codes[rows][None, :]
        m[2, c, :k, :k] = np.eye(k)
        m[3, c, np.arange(k), np.arange(k)] = 1.0 / counts[rows]
        pad[c, np.arange(k, n), np.arange(k, n)] = 1.0
        sizes[c] = counts[rows].sum()
        ss_within[c] = ss[rows].sum()
        dof_within[c] = (counts[rows] - 1).sum()
    return Blocks(ys, xs, m, pad, sizes, ss_within, dof_within, list(claim_levels))


def _reml(theta: np.ndarray, blocks: Blocks, w: np.ndarray):
    """Restricted negative log-likelihood (up to a constant), its gradient, and pieces."""
    v = np.einsum("k,kcij->cij", theta, blocks.m) + blocks.pad
    chol = np.linalg.cholesky(v)
    logdet = 2.0 * np.log(np.diagonal(chol, axis1=1, axis2=2)).sum(1)
    vi = np.linalg.inv(v)
    vix = vi @ blocks.x                                  # (c, n, p)
    a = np.einsum("c,cij,cik->jk", w, blocks.x, vix)     # X' V^-1 X
    b = np.einsum("c,cij,ci->j", w, vix, blocks.y)
    a_chol = np.linalg.cholesky(a)
    a_inv = np.linalg.inv(a)
    beta = a_inv @ b
    resid = blocks.y - blocks.x @ beta
    vir = np.einsum("cij,cj->ci", vi, resid)
    quad = float(np.einsum("c,ci,ci->", w, resid, vir))
    dof, ssw = float(w @ blocks.dof_within), float(w @ blocks.ss_within)
    value = 0.5 * (float(w @ logdet) + 2.0 * np.log(np.diag(a_chol)).sum() + quad
                   + dof * np.log(theta[3]) + ssw / theta[3])
    grad = np.empty(4)
    for k in range(4):
        mk = blocks.m[k]
        trace_v = np.einsum("c,cij,cij->", w, vi, mk)
        inner = np.einsum("c,cia,cib->ab", w, vix, mk @ vix)
        trace_a = float(np.sum(a_inv * inner))
        quad_k = np.einsum("c,ci,ci->", w, vir, np.einsum("cij,cj->ci", mk, vir))
        grad[k] = 0.5 * (trace_v - trace_a - quad_k)
    grad[3] += 0.5 * (dof / theta[3] - ssw / theta[3] ** 2)
    return value, grad, beta, a_inv


@dataclass
class MixedFit:
    theta: np.ndarray            # variances: claim, claim by source, argument, residual
    beta: np.ndarray
    cov_beta: np.ndarray
    names: list
    converged: bool
    message: str
    grad_norm: float             # largest gradient among components away from zero
    at_zero: list                # components estimated at the boundary
    objective: float
    n_rows: int
    n_claims: int
    fallback_used: bool = False

    def components(self) -> dict:
        return dict(zip(COMPONENTS, (float(t) for t in self.theta)))

    def estimate(self, vector: np.ndarray, level: float = 0.95) -> dict:
        value = float(vector @ self.beta)
        se = float(np.sqrt(vector @ self.cov_beta @ vector))
        return normal_interval(value, se, level)


ZERO_TOLERANCE = 1e-7
GRADIENT_TOLERANCE = 1e-3    # per row, see ``reml_fit``


def reml_fit(blocks: Blocks, names: list | None = None, weights=None, start=None,
             retry: bool = True) -> MixedFit:
    """Fit the variance components by REML with the variances kept non-negative.

    Convergence is checked, not assumed: the optimizer must report success and the
    gradient of the objective per row must be below ``GRADIENT_TOLERANCE`` for every
    component that is not sitting at zero (at zero the gradient may point outward). If
    the check fails the fit is retried from other starting values and then with a
    derivative-free search on the log variances; ``fallback_used`` records that.
    """
    w = np.ones(len(blocks.sizes)) if weights is None else np.asarray(weights, dtype=float)
    n_rows = float(w @ blocks.sizes)
    mask = np.einsum("cii->ci", blocks.m[3]) > 0
    between = float(np.average((blocks.y - np.average(blocks.y[mask]))[mask] ** 2))
    within = float(blocks.ss_within.sum() / max(blocks.dof_within.sum(), 1.0))
    total_var = max(between + within, 1e-6)

    def objective(theta):
        value, grad, _, _ = _reml(theta, blocks, w)
        return value / n_rows, grad / n_rows

    bounds = [(0.0, None), (0.0, None), (0.0, None), (1e-8, None)]
    starts = [np.asarray(start, dtype=float)] if start is not None else []
    starts += [total_var * np.array([0.1, 0.1, 0.1, 0.7])]
    if retry:
        starts += [total_var * np.array([0.3, 0.2, 0.2, 0.3]),
                   total_var * np.array([0.01, 0.01, 0.01, 0.97])]

    def check(theta, success):
        value, grad = objective(theta)
        at_zero = [COMPONENTS[k] for k in range(3) if theta[k] <= ZERO_TOLERANCE]
        free = [k for k in range(4) if COMPONENTS[k] not in at_zero]
        outward = all(grad[k] >= -GRADIENT_TOLERANCE for k in range(3)
                      if COMPONENTS[k] in at_zero)
        grad_norm = float(np.max(np.abs(grad[free]))) if free else 0.0
        ok = bool(success and grad_norm < GRADIENT_TOLERANCE and outward)
        return ok, value, grad_norm, at_zero

    best = None
    message = ""
    fallback_used = False
    for attempt, theta0 in enumerate(starts):
        theta0 = np.maximum(theta0, [1e-4 * total_var] * 3 + [1e-3 * total_var])
        try:
            result = optimize.minimize(objective, theta0, jac=True, method="L-BFGS-B",
                                       bounds=bounds,
                                       options={"maxiter": 500, "ftol": 1e-13, "gtol": 1e-9})
        except np.linalg.LinAlgError as error:
            message = f"linear algebra error: {error}"
            continue
        ok, value, grad_norm, at_zero = check(result.x, result.success)
        message = str(result.message)
        if best is None or (ok and not best[0]) or (ok == best[0] and value < best[1]):
            best = (ok, value, grad_norm, at_zero, result.x.copy(), message)
        if ok:
            fallback_used = attempt > 0
            break
    if best is None or not best[0]:
        fallback_used = True
        theta0 = best[4] if best is not None else total_var * np.array([0.1, 0.1, 0.1, 0.7])
        log0 = np.log(np.maximum(theta0, 1e-6 * total_var))
        try:
            result = optimize.minimize(lambda z: objective(np.exp(z))[0], log0,
                                       method="Nelder-Mead",
                                       options={"maxiter": 4000, "xatol": 1e-7, "fatol": 1e-12})
            theta = np.exp(result.x)
            ok, value, grad_norm, at_zero = check(theta, True)
            # On the log scale a component at zero shows up as a tiny variance.
            tiny = [COMPONENTS[k] for k in range(3) if theta[k] < 1e-4 * total_var]
            if not ok and tiny:
                free = [k for k in range(4) if COMPONENTS[k] not in tiny]
                grad = objective(theta)[1]
                grad_norm = float(np.max(np.abs(grad[free])))
                ok = bool(grad_norm < GRADIENT_TOLERANCE)
                at_zero = tiny
            if best is None or ok or value < best[1]:
                best = (ok, value, grad_norm, at_zero, theta,
                        "derivative-free fallback: " + str(result.message))
        except np.linalg.LinAlgError as error:
            if best is None:
                raise RuntimeError(f"mixed model could not be fitted: {error}") from error
    ok, value, grad_norm, at_zero, theta, message = best
    _, _, beta, a_inv = _reml(theta, blocks, w)
    return MixedFit(theta=theta, beta=beta, cov_beta=a_inv,
                    names=list(names) if names is not None else [], converged=ok,
                    message=message, grad_norm=grad_norm, at_zero=at_zero,
                    objective=float(value), n_rows=int(n_rows),
                    n_claims=int(round(w.sum())), fallback_used=fallback_used)


def bootstrap_fits(blocks: Blocks, fit: MixedFit, draws: int, rng: np.random.Generator):
    """Refit on bootstrap samples of claims. A claim drawn twice counts as two claims.

    Returns the variance components (draws x 4), the fixed effects (draws x p) and a
    flag per draw that says whether that fit converged.
    """
    weights = bootstrap_weights(len(blocks.sizes), draws, rng)
    thetas = np.full((draws, 4), np.nan)
    betas = np.full((draws, len(fit.beta)), np.nan)
    converged = np.zeros(draws, dtype=bool)
    for b in range(draws):
        try:
            boot = reml_fit(blocks, weights=weights[b], start=fit.theta, retry=True)
        except (RuntimeError, np.linalg.LinAlgError):
            continue
        thetas[b], betas[b], converged[b] = boot.theta, boot.beta, boot.converged
    return thetas, betas, converged


# ----------------------------------------------------------------------- reliability

def anova_reliability(mean, ss_within, n_raters: int, weights=None) -> dict:
    """Reliability of an argument's mean rating from a one-way analysis of variance.

    ``mean`` and ``ss_within`` are per argument (its mean shift and the sum of squares
    of its raters around that mean); every argument has ``n_raters`` raters. The single
    rater value is the expected correlation between two randomly chosen raters of the
    same argument, which is what repeated random splits of the raters estimate; the
    value for the mean of all raters is the Spearman-Brown step up from it.
    """
    mean = np.asarray(mean, dtype=float)
    ss_within = np.asarray(ss_within, dtype=float)
    w = np.ones_like(mean) if weights is None else np.asarray(weights, dtype=float)
    n_args = w.sum()
    grand = (w @ mean) / n_args
    ms_between = n_raters * (w @ (mean - grand) ** 2) / (n_args - 1)
    ms_within = (w @ ss_within) / (n_args * (n_raters - 1))
    single = (ms_between - ms_within) / (ms_between + (n_raters - 1) * ms_within)
    of_mean = (ms_between - ms_within) / ms_between
    return {"single_rater": float(single), "mean_of_raters": float(of_mean),
            "ms_between": float(ms_between), "ms_within": float(ms_within)}


def split_rater_reliability(matrix: np.ndarray, rng: np.random.Generator,
                            splits: int = 500) -> dict:
    """Direct version: correlate one random rater with another, then step up.

    ``matrix`` is arguments x raters. For each split the raters of every argument are
    shuffled and the first is correlated with the second across arguments.
    """
    matrix = np.asarray(matrix, dtype=float)
    k = matrix.shape[1]
    values = np.empty(splits)
    for s in range(splits):
        shuffled = rng.permuted(matrix, axis=1)
        values[s] = np.corrcoef(shuffled[:, 0], shuffled[:, 1])[0, 1]
    single = float(values.mean())
    return {"single_rater": single, "mean_of_raters": float(k * single / (1 + (k - 1) * single)),
            "splits": int(splits)}


# ------------------------------------------------- regression and correlation bootstraps

def cluster_boot_ols(x, y, clusters, draws: int, rng: np.random.Generator):
    """Least squares coefficients and their draws under a bootstrap over clusters."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    codes, levels = pd.factorize(np.asarray(clusters))
    n_clusters, p = len(levels), x.shape[1]
    xtx = np.zeros((n_clusters, p, p))
    xty = np.zeros((n_clusters, p))
    np.add.at(xtx, codes, x[:, :, None] * x[:, None, :])
    np.add.at(xty, codes, x * y[:, None])
    point = np.linalg.lstsq(xtx.sum(0), xty.sum(0), rcond=None)[0]
    weights = bootstrap_weights(n_clusters, draws, rng).astype(float)
    a = np.einsum("bc,cij->bij", weights, xtx)
    b = np.einsum("bc,ci->bi", weights, xty)
    boot = np.full((draws, p), np.nan)
    for d in range(draws):
        try:
            boot[d] = np.linalg.solve(a[d], b[d])
        except np.linalg.LinAlgError:
            pass
    return point, boot


def cluster_boot_corr(x, y, clusters, draws: int, rng: np.random.Generator,
                      level: float = 0.95) -> dict:
    """Pearson correlation with a percentile interval from a bootstrap over clusters."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    codes, levels = pd.factorize(np.asarray(clusters))
    parts = np.column_stack([np.ones_like(x), x, y, x * x, y * y, x * y])
    sums = np.zeros((len(levels), 6))
    np.add.at(sums, codes, parts)

    def corr(s):
        n, sx, sy, sxx, syy, sxy = s.T
        cov = sxy - sx * sy / n
        with np.errstate(invalid="ignore", divide="ignore"):
            return cov / np.sqrt((sxx - sx ** 2 / n) * (syy - sy ** 2 / n))

    point = float(corr(sums.sum(0)[None, :])[0])
    weights = bootstrap_weights(len(levels), draws, rng).astype(float)
    return percentile_interval(corr(weights @ sums), point, level)
