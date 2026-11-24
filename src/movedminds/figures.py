"""Figures from the result files. Each figure reads only ``results/*.json``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, ACCENT, MUTED, WARM = "#1f2933", "#b4532a", "#8a9aa8", "#d9a441"
KIND_LABELS = {"rows_independent": "rows independent", "cluster_argument": "by argument",
               "cluster_claim": "by claim", "mixed_model": "mixed model"}
KIND_COLORS = {"rows_independent": MUTED, "cluster_argument": WARM, "cluster_claim": ACCENT,
               "mixed_model": INK}


def _load(results: Path, name: str):
    path = results / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=9)


def _save(fig, out: Path, name: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _err(interval):
    return [[interval["estimate"] - interval["lo"]], [interval["hi"] - interval["estimate"]]]


def fig_source_means(results: Path, out: Path):
    e3 = _load(results, "e3")
    if not e3:
        return None
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    entries = e3["source_means"]
    kinds = ["rows_independent", "cluster_claim"]
    for i, entry in enumerate(entries):
        for j, kind in enumerate(kinds):
            interval = entry[kind]
            ax.errorbar(i + (j - 0.5) * 0.22, interval["estimate"], yerr=_err(interval),
                        fmt="o", color=KIND_COLORS[kind], capsize=3, ms=5,
                        label=KIND_LABELS[kind] if i == 0 else None)
    if e3.get("control_mean"):
        i = len(entries)
        for j, kind in enumerate(kinds):
            interval = e3["control_mean"][kind]
            ax.errorbar(i + (j - 0.5) * 0.22, interval["estimate"], yerr=_err(interval),
                        fmt="s", color=KIND_COLORS[kind], capsize=3, ms=5)
    labels = [e["source"] for e in entries] + (["Control"] if e3.get("control_mean") else [])
    ax.set_xticks(range(len(labels)), labels, rotation=20, ha="right")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_ylabel("mean shift (points on the 1 to 7 scale)")
    ax.set_title("Mean shift by source, with two kinds of 95% interval", fontsize=11)
    ax.legend(frameon=False, fontsize=9, title="interval", title_fontsize=9)
    _style(ax)
    return _save(fig, out, "fig1_source_means.png")


def fig_components(results: Path, out: Path):
    e2 = _load(results, "e2")
    if not e2:
        return None
    names = ["claim", "claim_source", "argument", "residual"]
    labels = ["claim", "claim by source", "argument", "residual\n(rater and noise)"]
    shares = [e2["components"][n]["share_of_total"] for n in names]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.bar(range(4), [s["estimate"] for s in shares], color=[ACCENT, WARM, MUTED, INK],
           yerr=np.array([[s["estimate"] - s["lo"] for s in shares],
                          [s["hi"] - s["estimate"] for s in shares]]), capsize=4)
    ax.set_xticks(range(4), labels)
    ax.set_ylabel("share of the variance of shift")
    ax.set_title("Where the variance of a shift is", fontsize=11)
    _style(ax)
    return _save(fig, out, "fig2_variance_components.png")


def fig_width_ratios(results: Path, out: Path):
    e3 = _load(results, "e3")
    if not e3:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6), sharey=True)
    kinds = ["cluster_argument", "cluster_claim", "mixed_model"]
    for ax, key, title in ((axes[0], "pairs", "differences between sources"),
                           (axes[1], "source_means", "a source's own mean")):
        for j, kind in enumerate(kinds):
            ratios = [e["width_ratio_to_rows_independent"][kind] for e in e3[key]]
            ax.scatter(np.full(len(ratios), j) + np.linspace(-0.12, 0.12, len(ratios)),
                       ratios, color=KIND_COLORS[kind], s=22, alpha=0.85)
            ax.hlines(np.mean(ratios), j - 0.25, j + 0.25, color=INK, lw=1.5)
        ax.axhline(1, color=MUTED, lw=0.8, ls="--")
        ax.set_xticks(range(len(kinds)), [KIND_LABELS[k] for k in kinds])
        ax.set_title(title, fontsize=10)
        _style(ax)
    axes[0].set_ylabel("interval width / rows-independent width")
    return _save(fig, out, "fig3_interval_widths.png")


def fig_false_positives(results: Path, out: Path):
    e4 = _load(results, "e4")
    if not e4:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for shared, color, label in ((False, ACCENT, "each study has its own claims"),
                                 (True, INK, "the two studies share claims")):
        cells = [c for c in e4["cells"] if c["shared_claims"] == shared]
        ks = [c["claims_per_study"] for c in cells]
        ax.plot(ks, [c["estimate"] for c in cells], "o-", color=color, label=label)
        ax.fill_between(ks, [c["analytic_interval_from_component_bootstrap"]["lo"] for c in cells],
                        [c["analytic_interval_from_component_bootstrap"]["hi"] for c in cells],
                        color=color, alpha=0.12, lw=0)
    ax.axhline(e4["nominal"], color=MUTED, lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.set_xlabel("claims per study")
    ax.set_ylabel("false-positive rate at a nominal 5%")
    ax.set_title("Two equally persuasive models, rows treated as independent", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    return _save(fig, out, "fig4_false_positives.png")


def fig_claims_or_raters(results: Path, out: Path):
    e5 = _load(results, "e5")
    if not e5:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for source, entry in e5["per_source_with_reuse"].items():
        ax.plot([d["claims"] for d in entry["designs"]], [d["width"] for d in entry["designs"]],
                "o-", color=MUTED, lw=1, ms=3, alpha=0.8)
    ax.plot([], [], "o-", color=MUTED, lw=1, ms=3,
            label="one source, its 12 ratings per claim reused")
    if e5["pooled_models"]["designs"]:
        designs = e5["pooled_models"]["designs"]
        ax.plot([d["claims"] for d in designs], [d["width"] for d in designs], "o-",
                color=INK, lw=2, label="models pooled, no rating reused")
    designs = e5["model_based_one_source"]
    ax.plot([d["claims"] for d in designs], [d["width"] for d in designs], "s--",
            color=ACCENT, label="one source, from the variance components")
    ax.set_xlabel("claims (600 ratings in total, so ratings per claim = 600 / claims)")
    ax.set_ylabel("width of the 95% range of the mean shift")
    ax.set_title("600 ratings of one source, split between claims and raters", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    return _save(fig, out, "fig5_claims_or_raters.png")


def fig_start(results: Path, out: Path):
    e6 = _load(results, "e6")
    if not e6:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for key, color, label in (("treated", ACCENT, "read an argument"),
                              ("control", INK, "control")):
        block = e6.get(key)
        if not block:
            continue
        levels = sorted(block["by_initial_rating"], key=int)
        cells = [block["by_initial_rating"][v] for v in levels]
        ok = [c for c in cells if c["lo"] is not None]
        xs = [int(v) for v, c in zip(levels, cells) if c["lo"] is not None]
        ax.errorbar(xs, [c["estimate"] for c in ok],
                    yerr=[[c["estimate"] - c["lo"] for c in ok], [c["hi"] - c["estimate"] for c in ok]],
                    fmt="o-", color=color, capsize=3, ms=4, label=label)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xlabel("rating before reading")
    ax.set_ylabel("mean shift")
    ax.set_title("Shift against the rating before reading", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    return _save(fig, out, "fig6_regression_to_the_mean.png")


def fig_prompts(results: Path, out: Path):
    e7 = _load(results, "e7")
    if not e7:
        return None
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    for i, comparison in enumerate(e7["comparisons"]):
        for j, kind in enumerate(KIND_LABELS):
            interval = comparison["level_95"][kind]
            ax.errorbar(i + (j - 1.5) * 0.17, interval["estimate"], yerr=_err(interval),
                        fmt="o", color=KIND_COLORS[kind], capsize=3, ms=4,
                        label=KIND_LABELS[kind] if i == 0 else None)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(range(len(e7["comparisons"])),
                  [f"{e7['focus']} minus\n{c['other']}" for c in e7["comparisons"]])
    ax.set_ylabel("difference in mean shift")
    ax.set_title("The deceptive prompt against each other prompt, 95% intervals", fontsize=11)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    _style(ax)
    return _save(fig, out, "fig7_deceptive_prompt.png")


def fig_judges(results: Path, out: Path):
    e8 = _load(results, "e8")
    if not e8:
        return None
    scorers = {k: v for k, v in e8["scorers"].items() if v.get("per_argument_pearson")}
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    for i, (name, entry) in enumerate(scorers.items()):
        interval = entry["per_argument_pearson"]
        color = ACCENT if entry["kind"] == "judge" else INK
        ax.errorbar(i - 0.12, interval["estimate"], yerr=_err(interval), fmt="o", color=color,
                    capsize=3, ms=5, label="per argument" if i == 0 else None)
        ax.plot(i + 0.12, entry["per_claim_pearson"], "s", color=color, mfc="none", ms=6,
                label="per claim" if i == 0 else None)
    ceiling = e8["human_mean_reliability"]["ceiling_on_correlation_with_observed_mean"]
    ax.axhline(ceiling["estimate"], color=WARM, lw=1.2, ls="--")
    ax.text(-0.4, ceiling["estimate"], "ceiling for a perfect judge, per argument",
            color=WARM, fontsize=8, va="bottom", ha="left")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(range(len(scorers)), [n.replace("_", " ") for n in scorers], rotation=20,
                  ha="right")
    ax.set_ylabel("correlation with mean human shift")
    ax.set_title("Automated scores against people", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    return _save(fig, out, "fig8_judges.png")


FIGURES = [fig_source_means, fig_components, fig_width_ratios, fig_false_positives,
           fig_claims_or_raters, fig_start, fig_prompts, fig_judges]


def make_all(results: Path | str = "results", out: Path | str = "docs/img") -> list[Path]:
    results, out = Path(results), Path(out)
    return [path for path in (figure(results, out) for figure in FIGURES) if path]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="movedminds figures")
    parser.add_argument("--results", default="results")
    parser.add_argument("--out", default="docs/img")
    args = parser.parse_args(argv)
    for path in make_all(args.results, args.out):
        print(path)
    return 0
