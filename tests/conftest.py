import pytest

from movedminds import experiments, synth


@pytest.fixture(scope="session")
def planted():
    return synth.Planted(words_per_unit_effect=60.0)


@pytest.fixture(scope="session")
def synthetic(planted):
    return synth.make_dataset(7, planted)


@pytest.fixture(scope="session")
def results_dir(tmp_path_factory, synthetic):
    out = tmp_path_factory.mktemp("results")
    experiments.run_all(synthetic, out, seed=0, draws=150, sims=5000, check=False)
    return out
