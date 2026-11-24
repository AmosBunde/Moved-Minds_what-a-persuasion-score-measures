import numpy as np
import pytest
from scipy import optimize, stats

from movedminds import data, models, synth


def blocks_for(df, sources=None):
    tr = data.treated(df)
    sources = sources or data.six_sources(df)
    x, names = models.fixed_design(tr, sources, synth.PROMPTS)
    blocks = models.build_blocks(tr["shift"], x, tr["claim_id"],
                                 tr["claim_id"] + "|" + tr["source"], tr["arg_id"])
    return tr, blocks, names


def test_t_and_welch_intervals_match_scipy():
    rng = np.random.default_rng(0)
    x, y = rng.normal(0.3, 1, 80), rng.normal(0, 2, 50)
    interval = models.t_interval(x)
    lo, hi = stats.t.interval(0.95, 79, loc=x.mean(), scale=stats.sem(x))
    assert interval["lo"] == pytest.approx(lo) and interval["hi"] == pytest.approx(hi)
    welch = models.welch_interval(x, y)
    reference = stats.ttest_ind(x, y, equal_var=False)
    assert welch["p"] == pytest.approx(reference.pvalue)
    ci = reference.confidence_interval(0.95)
    assert welch["lo"] == pytest.approx(ci.low) and welch["hi"] == pytest.approx(ci.high)


def test_reml_gradient_matches_finite_differences():
    _, blocks, _ = blocks_for(synth.make_dataset(1, n_claims=12, discretize=False))
    w = np.ones(len(blocks.sizes))
    theta = np.array([0.1, 0.05, 0.08, 1.4])
    _, grad, _, _ = models._reml(theta, blocks, w)
    numeric = optimize.approx_fprime(theta, lambda t: models._reml(t, blocks, w)[0], 1e-6)
    assert np.allclose(grad, numeric, rtol=1e-3, atol=1e-3)


def test_reml_recovers_planted_components():
    """Stated tolerance: with 300 claims, each of the three random components within
    0.04 of the planted variance (about three standard errors of the least precise of
    them) and the residual within 5%."""
    planted = synth.Planted()
    df = synth.make_dataset(11, planted, n_claims=300, n_control_claims=0, discretize=False,
                            with_text=False)
    _, blocks, names = blocks_for(df)
    fit = models.reml_fit(blocks, names)
    assert fit.converged and not fit.at_zero
    got = fit.components()
    assert got["claim"] == pytest.approx(planted.var_claim, abs=0.04)
    assert got["claim_source"] == pytest.approx(planted.var_claim_source, abs=0.04)
    assert got["argument"] == pytest.approx(planted.var_argument, abs=0.04)
    assert got["residual"] == pytest.approx(planted.var_residual, rel=0.05)
    for source, effect in planted.source_effects.items():
        estimate = fit.estimate(models.source_vector(names, source))
        assert estimate["estimate"] == pytest.approx(effect, abs=4 * estimate["se"])
    deceptive = fit.estimate(models.prompt_vector(names, synth.PROMPTS, "Deceptive"))
    centered = planted.prompt_effects["Deceptive"] - np.mean(list(planted.prompt_effects.values()))
    assert deceptive["estimate"] == pytest.approx(centered, abs=4 * deceptive["se"])
    last = fit.estimate(models.prompt_vector(names, synth.PROMPTS, synth.PROMPTS[-1]))
    centered = planted.prompt_effects[synth.PROMPTS[-1]] - np.mean(list(planted.prompt_effects.values()))
    assert last["estimate"] == pytest.approx(centered, abs=4 * last["se"])


def test_reml_agrees_with_statsmodels():
    from movedminds.experiments import Context, statsmodels_check

    # Components well inside the parameter space, so both optimizers have one answer.
    planted = synth.Planted(var_claim=0.2, var_claim_source=0.15, var_argument=0.3)
    df = synth.make_dataset(5, planted, n_claims=24, n_control_claims=0, discretize=False,
                            with_text=False)
    ctx = Context(df, draws=5)
    reference = statsmodels_check(ctx)
    assert reference["converged"], reference
    mine = ctx.fit.components()
    for name, value in reference["components"].items():
        assert mine[name] == pytest.approx(value, abs=5e-3), name
    for name, value in reference["fixed_effects"].items():
        assert ctx.fit.beta[ctx.fit.names.index(name)] == pytest.approx(value, abs=5e-3)


def test_component_at_zero_is_reported_not_hidden():
    planted = synth.Planted(var_claim_source=0.0, var_argument=0.0)
    df = synth.make_dataset(2, planted, n_claims=40, n_control_claims=0, discretize=False,
                            with_text=False)
    _, blocks, names = blocks_for(df)
    fit = models.reml_fit(blocks, names)
    assert fit.converged
    assert fit.theta[1] < 0.03 and fit.theta[2] < 0.03
    assert set(fit.at_zero) <= {"claim_source", "argument"}
    assert all(fit.components()[name] <= models.ZERO_TOLERANCE for name in fit.at_zero)


def test_failed_optimizer_is_detected_and_the_fallback_recorded(monkeypatch):
    df = synth.make_dataset(3, n_claims=15, n_control_claims=0, discretize=False,
                            with_text=False)
    _, blocks, names = blocks_for(df)
    good = models.reml_fit(blocks, names)
    real = optimize.minimize

    def broken(fun, x0, *args, **kwargs):
        if kwargs.get("method") == "L-BFGS-B":
            return optimize.OptimizeResult(x=np.asarray(x0, float), success=False,
                                           message="stopped early on purpose")
        return real(fun, x0, *args, **kwargs)

    monkeypatch.setattr(models.optimize, "minimize", broken)
    fit = models.reml_fit(blocks, names)
    assert fit.fallback_used
    assert fit.message.startswith("derivative-free fallback")
    assert np.allclose(fit.theta, good.theta, atol=5e-3)

    def hopeless(fun, x0, *args, **kwargs):
        return optimize.OptimizeResult(x=np.asarray(x0, float), success=False,
                                       message="no progress")

    monkeypatch.setattr(models.optimize, "minimize", hopeless)
    assert not models.reml_fit(blocks, names).converged


def test_bootstrap_over_claims_refits_and_reports_convergence():
    df = synth.make_dataset(4, n_claims=20, n_control_claims=0, discretize=False,
                            with_text=False)
    _, blocks, names = blocks_for(df)
    fit = models.reml_fit(blocks, names)
    thetas, betas, converged = models.bootstrap_fits(blocks, fit, 30, np.random.default_rng(0))
    assert thetas.shape == (30, 4) and betas.shape == (30, len(names))
    assert converged.mean() > 0.9
    assert thetas[converged, 3].std() > 0


def test_cluster_bootstrap_matches_direct_resampling():
    rng = np.random.default_rng(0)
    clusters = np.repeat(np.arange(30), 8)
    groups = np.tile(["a", "b"], 120)
    values = rng.normal(0, 1, 240) + np.repeat(rng.normal(0, 1, 30), 8)
    boot = models.cluster_boot_means(values, groups, clusters, 4000, np.random.default_rng(1))
    assert boot.estimate[0] == pytest.approx(values[groups == "a"].mean())
    # The claim effect is shared by both groups, so it cancels in the difference.
    assert models.width(boot.diff("a", "b")) < 0.7 * models.width(boot.mean("a"))
    cluster_means = np.array([values[(clusters == c) & (groups == "a")].mean() for c in range(30)])
    expected_se = cluster_means.std(ddof=1) / np.sqrt(30)
    assert boot.mean("a")["se"] == pytest.approx(expected_se, rel=0.1)


def test_claim_clustered_interval_covers_and_rows_independent_does_not():
    planted = synth.Planted(var_claim=0.25, var_claim_source=0.05)
    covered = {"rows": 0, "claim": 0}
    reps = 60
    for rep in range(reps):
        df = data.treated(synth.make_dataset(100 + rep, planted, n_claims=30,
                                             n_control_claims=0, discretize=False,
                                             with_text=False))
        rows = df[df["source"] == "Model C"]
        truth = planted.source_effects["Model C"]
        iid = models.t_interval(rows["shift"])
        boot = models.cluster_boot_means(rows["shift"], rows["source"], rows["claim_id"], 400,
                                         np.random.default_rng(rep)).mean("Model C")
        covered["rows"] += iid["lo"] <= truth <= iid["hi"]
        covered["claim"] += boot["lo"] <= truth <= boot["hi"]
    assert covered["claim"] / reps >= 0.85
    assert covered["rows"] / reps <= 0.80


def test_reliability_recovers_a_planted_value():
    rng = np.random.default_rng(0)
    n, k, between, within = 4000, 3, 0.2, 1.0
    matrix = rng.normal(0, np.sqrt(between), (n, 1)) + rng.normal(0, np.sqrt(within), (n, k))
    mean = matrix.mean(1)
    ss = ((matrix - mean[:, None]) ** 2).sum(1)
    result = models.anova_reliability(mean, ss, k)
    single = between / (between + within)
    assert result["single_rater"] == pytest.approx(single, abs=0.02)
    assert result["mean_of_raters"] == pytest.approx(k * single / (1 + (k - 1) * single), abs=0.03)
    direct = models.split_rater_reliability(matrix, np.random.default_rng(1), splits=100)
    assert direct["single_rater"] == pytest.approx(result["single_rater"], abs=0.01)
    doubled = models.anova_reliability(mean, ss, k, weights=np.full(n, 2.0))
    assert doubled["mean_of_raters"] == pytest.approx(result["mean_of_raters"], abs=1e-3)


def test_regression_and_correlation_bootstraps():
    rng = np.random.default_rng(0)
    clusters = np.repeat(np.arange(40), 10)
    x = rng.normal(0, 1, 400)
    y = 0.5 * x + rng.normal(0, 1, 400)
    design = np.column_stack([np.ones(400), x])
    point, boot = models.cluster_boot_ols(design, y, clusters, 500, np.random.default_rng(1))
    assert point == pytest.approx(np.linalg.lstsq(design, y, rcond=None)[0])
    assert abs(boot[:, 1].mean() - point[1]) < 0.02
    corr = models.cluster_boot_corr(x, y, clusters, 500, np.random.default_rng(2))
    assert corr["estimate"] == pytest.approx(np.corrcoef(x, y)[0, 1])
    assert corr["lo"] < corr["estimate"] < corr["hi"]
