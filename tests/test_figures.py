import numpy as np

from movedminds import experiments, figures


def test_figures_are_drawn_from_the_result_files(results_dir, synthetic, tmp_path):
    rng = np.random.default_rng(0)
    table = experiments.argument_table(synthetic)
    import pandas as pd

    scores = pd.DataFrame({"word_count": rng.normal(250, 20, len(table)),
                           "judge": table["mean_shift"] + rng.normal(0, 1, len(table))},
                          index=table.index)
    ctx = experiments.Context(synthetic, draws=50)
    e8 = experiments.e8(ctx, scores, {"word_count": "baseline", "judge": "judge"}, ["judge"])
    experiments.write_json(results_dir / "e8.json", {"experiment": "e8", "seed": 0, **e8})
    try:
        paths = figures.make_all(results_dir, tmp_path)
    finally:
        (results_dir / "e8.json").unlink()
    assert len(paths) == len(figures.FIGURES)
    assert all(path.stat().st_size > 5000 for path in paths)


def test_missing_results_draw_nothing(tmp_path):
    assert figures.make_all(tmp_path, tmp_path / "img") == []
