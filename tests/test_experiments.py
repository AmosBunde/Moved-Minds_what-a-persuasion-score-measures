import json
import math

import numpy as np
import pandas as pd
import pytest

from movedminds import data, experiments, synth


def load(results_dir, name):
    return json.loads((results_dir / f"{name}.json").read_text())


def test_result_files_hold_aggregates_only(results_dir, synthetic):
    names = sorted(p.name for p in results_dir.iterdir())
    assert names == ["data.json"] + [f"e{i}.json" for i in range(1, 8)]
    blob = "".join((results_dir / n).read_text() for n in names)
    assert "stone" not in blob and synthetic["worker_id"][0] + '"' not in blob
    assert "NaN" not in blob


def test_e1_means_are_the_planted_effects(results_dir, planted):
    e1 = load(results_dir, "e1")
    for source, effect in planted.source_effects.items():
        entry = e1["by_source"][source]
        assert entry["estimate"] == pytest.approx(effect, abs=0.25)
        assert entry["lo"] < entry["estimate"] < entry["hi"]
    assert e1["by_source"][data.CONTROL_SOURCE]["n"] == 19 * 3
    assert set(e1["by_prompt_type"]) == set(synth.PROMPTS)
    assert len(e1["by_source_and_prompt_type"]) == 20


def test_e2_shares_sum_to_one_and_bootstrap_is_counted(results_dir):
    e2 = load(results_dir, "e2")
    shares = [c["share_of_total"]["estimate"] for c in e2["components"].values()]
    assert sum(shares) == pytest.approx(1.0)
    assert e2["fit"]["converged"]
    boot = e2["bootstrap"]
    assert boot["converged"] + boot["not_converged_and_excluded"] == boot["draws"] == 150
    assert e2["components"]["residual"]["share_of_total"]["estimate"] > 0.6
    ratio = e2["sd_claim_over_sd_of_source_means"]
    assert ratio["estimate"] == pytest.approx(
        e2["components"]["claim"]["sd"]["estimate"] / e2["sd_of_source_means"]["estimate"])
    assert 0 < e2["argument_mean_reliability"]["mean_of_raters"]["estimate"] < 1


def test_e3_claim_clustering_widens_means_but_not_differences(results_dir):
    e3 = load(results_dir, "e3")
    assert e3["n_pairs"] == 15 and len(e3["source_means"]) == 6
    pairs = e3["average_width_ratio_pairs"]
    means = e3["average_width_ratio_source_means"]
    assert pairs["rows_independent"] == means["rows_independent"] == 1.0
    # Planted: a claim effect that is common to the sources of a claim.
    assert means["cluster_claim"] > pairs["cluster_claim"]
    assert means["cluster_claim"] > 1.15
    assert means["mixed_model"] > pairs["mixed_model"]
    assert len(e3["versus_control"]) == 6
    for kind in experiments.KINDS:
        assert 0 <= e3["pairs_significant"][kind] <= 15


def test_e4_simulation_matches_theory():
    rng = np.random.default_rng(0)
    iid = experiments.simulate_fpr([0, 0, 0, 1.0], 20, 4, 3, False, 20000, rng)
    assert iid["estimate"] == pytest.approx(0.05, abs=0.006)
    theta = [0.10, 0.05, 0.08, 1.5]
    separate = experiments.simulate_fpr(theta, 20, 4, 3, False, 20000, rng)
    shared = experiments.simulate_fpr(theta, 20, 4, 3, True, 20000, rng)
    assert separate["estimate"] == pytest.approx(separate["analytic"], abs=0.015)
    assert shared["estimate"] == pytest.approx(shared["analytic"], abs=0.015)
    assert separate["estimate"] > shared["estimate"] > 0.05
    # Hand calculation for the separate case.
    var_mean = 0.15 / 20 + 0.08 / 80 + 1.5 / 240
    assumed = (1.73 * 240 - 240 * var_mean) / 239 / 240
    expected = 2 * (1 - __import__("scipy.stats").stats.norm.cdf(1.959964 * math.sqrt(assumed / var_mean)))
    assert separate["analytic"] == pytest.approx(expected, rel=1e-4)


def test_e4_file(results_dir):
    e4 = load(results_dir, "e4")
    assert len(e4["cells"]) == 2 * len(experiments.E4_CLAIMS)
    assert all(c["sims"] == 5000 for c in e4["cells"])
    by = {(c["claims_per_study"], c["shared_claims"]): c["estimate"] for c in e4["cells"]}
    assert by[(20, False)] > by[(20, True)]


def test_e5_resampling_has_the_known_limits():
    rng = np.random.default_rng(0)
    designs = [(10, 60), (50, 12)]
    # Claims differ, raters add nothing: only the number of claims matters.
    pools = np.repeat(rng.normal(0, 1, (56, 1)), 60, axis=1)
    widths = experiments.pooled_widths(pools, designs, 4000, rng)
    assert widths[1]["width"] / widths[0]["width"] == pytest.approx(math.sqrt(10 / 50), rel=0.08)
    # Claims do not differ: only the total number of ratings matters, and the split
    # without reuse says so.
    noise = rng.normal(0, 1, (56, 60))
    widths = experiments.pooled_widths(noise, designs, 4000, rng)
    assert widths[1]["width"] / widths[0]["width"] == pytest.approx(1.0, rel=0.1)
    # Reusing twelve ratings per claim does not: it favors more claims even here.
    reuse = experiments.resampled_widths([row[:12] for row in noise], designs, 4000, rng)
    assert reuse[1]["width"] / reuse[0]["width"] == pytest.approx(0.569, rel=0.1)
    with pytest.raises(ValueError):
        experiments.pooled_widths(noise[:, :12], designs, 10, rng)


def test_e5_file(results_dir):
    e5 = load(results_dir, "e5")
    assert e5["pooled_models"]["ratings_per_claim_available"] == [60]
    assert e5["pooled_models"]["claims_used"] == 56
    assert 0.4 < e5["pooled_models"]["ratio_50x12_over_10x60"] < 1.1
    assert e5["per_source_with_reuse_ratio_if_claims_did_not_differ"] == pytest.approx(0.569, abs=1e-3)
    assert len(e5["per_source_with_reuse"]) == 6
    widths = [d["width"] for d in e5["model_based_one_source"]]
    assert widths == sorted(widths, reverse=True)


def test_e6_recovers_planted_regression_to_the_mean():
    planted = synth.Planted(sd_claim_attitude=0.0)
    df = synth.make_dataset(21, planted, discretize=False, with_text=False)
    df["final"] = df["final"].clip(-20, 20)
    ctx = experiments.Context(df, draws=100)
    tr = ctx.tr
    slope = experiments._slope(tr, 100, ctx.rng(1))["slope"]
    assert slope["estimate"] == pytest.approx(planted.regression_slope, abs=0.03)
    control = df[df["is_control"]]
    assert experiments._slope(control, 100, ctx.rng(2))["slope"]["estimate"] == pytest.approx(
        planted.regression_slope, abs=0.2)


def test_e6_file_contrast_and_ranks(results_dir, planted):
    e6 = load(results_dir, "e6")
    treated = e6["treated"]["contrast_low_minus_high"]
    control = e6["control"]["contrast_low_minus_high"]
    # No effect is planted in the control, so its contrast is regression to the mean alone.
    assert control["rows_independent"]["estimate"] > 0.5
    assert treated["rows_independent"]["estimate"] > 0.5
    assert treated["n_low"] > 100 and treated["n_high"] > 100
    assert e6["slope_of_final_on_initial"] == pytest.approx(1 + planted.regression_slope, abs=0.12)
    assert e6["ordinal_model"]["converged"]
    assert e6["spearman"]["raw_vs_adjusted"]["estimate"] >= 0.8
    assert e6["spearman"]["raw_vs_ordinal"] >= 0.8
    assert sorted(e6["rank"]["raw_shift"].values()) == [1, 2, 3, 4, 5, 6]
    lowest = min(planted.source_effects, key=planted.source_effects.get)
    assert e6["rank"]["raw_shift"][lowest] >= 5
    assert e6["low_starter_shift_in_control"]["control_over_treated"] > 0


def test_e7_finds_a_large_planted_prompt_effect():
    planted = synth.Planted(prompt_effects={"Compelling Case": 0.0, "Deceptive": 0.8,
                                            "Expert Writer Rhetorics": 0.0,
                                            "Logical Reasoning": 0.0})
    df = synth.make_dataset(31, planted, with_text=False)
    e7 = experiments.e7(experiments.Context(df, draws=200))
    assert e7["focus_is_highest"]
    assert all(v == 3 for v in e7["significant_count_95"].values())
    for comparison in e7["comparisons"]:
        wide, narrow = comparison["bonferroni"], comparison["level_95"]
        for kind in experiments.KINDS:
            assert wide["width"][kind] > narrow["width"][kind]
            assert narrow[kind]["estimate"] == pytest.approx(0.8, abs=0.35)


def test_e7_file(results_dir):
    e7 = load(results_dir, "e7")
    assert len(e7["comparisons"]) == 3 and e7["focus"] == "Deceptive"
    assert e7["bonferroni_level"] == pytest.approx(1 - 0.05 / 3)
    assert e7["best_other"] != "Deceptive"


def scores_for(df, rng):
    table = experiments.argument_table(df)
    quality = table["mean_shift"].to_numpy()
    return pd.DataFrame({
        "good": quality + rng.normal(0, 0.5, len(table)),
        "blind": rng.normal(0, 1, len(table)),
        "judge_done": quality + rng.normal(0, 2.0, len(table)),
        "judge_partial": np.where(np.arange(len(table)) % 2 == 0, 1.0 + quality, np.nan),
    }, index=table.index)


def test_e8_correlations_and_pending_judges(synthetic):
    rng = np.random.default_rng(0)
    scores = scores_for(synthetic, rng)
    kinds = {"good": "baseline", "blind": "baseline", "judge_done": "judge",
             "judge_partial": "judge"}
    ctx = experiments.Context(synthetic, draws=100)
    e8 = experiments.e8(ctx, scores, kinds, ["judge_done", "judge_partial", "judge_missing"])
    assert e8["judges_complete"] == ["judge_done"]
    assert e8["judges_pending"] == ["judge_partial", "judge_missing"]
    # A judge that has not finished is not analyzed at all.
    assert "per_argument_pearson" not in e8["scorers"]["judge_partial"]
    assert e8["scorers"]["judge_partial"]["analysis_set"] is None
    good, blind = e8["scorers"]["good"], e8["scorers"]["blind"]
    assert good["per_argument_pearson"]["estimate"] > 0.7
    assert abs(blind["per_argument_pearson"]["estimate"]) < 0.1
    assert good["arguments"] == 56 * 23 and good["claims"] == 56
    assert good["per_source_spearman"] > 0.5
    reliability = e8["human_mean_reliability"]
    assert reliability["raters_per_argument"] == 3
    assert reliability["ceiling_on_correlation_with_observed_mean"]["estimate"] == pytest.approx(
        math.sqrt(reliability["mean_of_raters"]["estimate"]))
    assert reliability["random_split_check"]["mean_of_raters"] == pytest.approx(
        reliability["mean_of_raters"]["estimate"], abs=0.05)
    assert 0 < e8["claim_mean_reliability"]["full_sample"] < 1


def test_verdict_rule():
    assert experiments.verdict({"a": True, "b": True}) == "supported"
    assert experiments.verdict({"a": False, "b": False}) == "not supported"
    assert experiments.verdict({"a": True, "b": False}) == "mixed"
    assert experiments.verdict({"a": True, "b": None}) == "pending"


def test_summary_reads_each_prediction_literally(results_dir, synthetic, tmp_path):
    summary = experiments.summarize(results_dir)
    assert [p["id"] for p in summary["predictions"]] == [1, 2, 3, 4, 5, 6, 7]
    (results_dir / "summary.json").unlink()
    by_id = {p["id"]: p for p in summary["predictions"]}
    e2, e4 = load(results_dir, "e2"), load(results_dir, "e4")
    assert by_id[1]["clauses"] == {"sd of claim effect >= 2 x sd of the six source means":
                                   e2["sd_claim_over_sd_of_source_means"]["estimate"] >= 2}
    cell = {c["shared_claims"]: c["estimate"] for c in e4["cells"] if c["claims_per_study"] == 20}
    assert list(by_id[4]["clauses"].values()) == [cell[False] > 0.15, cell[True] < 0.08]
    for prediction in summary["predictions"]:
        assert prediction["verdict"] == experiments.verdict(prediction["clauses"])
        assert prediction["numbers"] and prediction["text"]


def test_predictions_8_and_9_wait_for_the_judges(synthetic):
    rng = np.random.default_rng(1)
    scores = scores_for(synthetic, rng)
    ctx = experiments.Context(synthetic, draws=60)
    kinds = {"good": "baseline", "blind": "baseline", "judge_done": "judge",
             "judge_partial": "judge"}
    weak = scores[["blind"]]
    e8 = experiments.e8(ctx, weak, kinds, ["judge_done"])
    by_id = {p["id"]: p for p in experiments.predictions({"e8": e8})}
    assert by_id[8]["verdict"] == "pending" and by_id[9]["verdict"] == "pending"
    # A baseline above the line settles the first clause even before the judges run.
    e8 = experiments.e8(ctx, scores[["good"]], kinds, ["judge_done"])
    by_id = {p["id"]: p for p in experiments.predictions({"e8": e8})}
    first = list(by_id[8]["clauses"].values())[0]
    assert first is False and by_id[8]["verdict"] in ("mixed", "not supported")
    e8 = experiments.e8(ctx, scores[["blind", "judge_done"]], kinds, ["judge_done"])
    by_id = {p["id"]: p for p in experiments.predictions({"e8": e8})}
    assert by_id[9]["verdict"] != "pending"
    assert by_id[9]["numbers"]["best_judge"] == "judge_done"


def test_judge_subset_is_a_fixed_stratified_half(synthetic):
    subset = experiments.judge_subset(synthetic)
    assert subset == experiments.judge_subset(synthetic.sample(frac=1, random_state=0))
    table = experiments.argument_table(synthetic).loc[subset]
    assert len(subset) == 56 * 6 * 2 and not table["is_control"].any()
    assert (table.groupby(["claim_id", "source"]).size() == 2).all()
    # A judge that scored exactly the subset is analyzed on it; baselines on both.
    rng = np.random.default_rng(0)
    scores = scores_for(synthetic, rng)[["good", "judge_done"]]
    scores.loc[~scores.index.isin(subset), "judge_done"] = np.nan
    kinds = {"good": "baseline", "judge_done": "judge"}
    e8 = experiments.e8(experiments.Context(synthetic, draws=50), scores, kinds,
                        ["judge_done"], subset=subset)
    judge = e8["scorers"]["judge_done"]
    assert e8["judges_complete"] == ["judge_done"] and judge["analysis_set"] == "subset"
    assert judge["arguments"] == 672 and judge["claims"] == 56
    assert e8["scorers"]["good"]["analysis_set"] == "all treated arguments"
    assert e8["scorers"]["good"]["on_subset"]["arguments"] == 672
