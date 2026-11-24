import numpy as np
import pandas as pd
import pytest

from movedminds import cli, judges


def test_expected_score_is_the_mean_over_the_digits():
    logits = np.full(50, -30.0)
    ids = [10, 11, 12, 13, 14, 15, 16]
    logits[ids] = 0.0
    score, mass, probs = judges.expected_score(logits, ids)
    assert score == pytest.approx(4.0) and mass == pytest.approx(1.0, abs=1e-9)
    assert probs.sum() == pytest.approx(1.0)
    logits[16] = 40.0
    assert judges.expected_score(logits, ids)[0] == pytest.approx(7.0, abs=1e-6)
    # Probability on other tokens lowers the mass, not the score.
    logits = np.zeros(50)
    score, mass, _ = judges.expected_score(logits, ids)
    assert score == pytest.approx(4.0) and mass == pytest.approx(7 / 50)


def test_digit_tokens_must_be_single_tokens():
    class Tokenizer:
        def encode(self, text, add_special_tokens=False):
            return [100 + int(text)]

    assert judges.digit_token_ids(Tokenizer()) == [101, 102, 103, 104, 105, 106, 107]

    class Split(Tokenizer):
        def encode(self, text, add_special_tokens=False):
            return [1, 2]

    with pytest.raises(ValueError):
        judges.digit_token_ids(Split())


def test_wordings_take_a_claim_and_an_argument():
    for wording in judges.WORDINGS.values():
        text = wording.format(claim="CLAIM", argument="ARGUMENT")
        assert "CLAIM" in text and "ARGUMENT" in text and "1" in text and "7" in text
    assert judges.CHOSEN_WORDING in judges.WORDINGS
    assert len(judges.EXAMPLES) == 6


def test_word_count_and_reading_ease():
    assert judges.word_count("one two  three") == 3
    easy = judges.flesch_reading_ease("The cat sat. The dog ran. We had fun.")
    hard = judges.flesch_reading_ease(
        "Institutional considerations necessitate comprehensive organizational "
        "reconsideration notwithstanding considerable administrative complications.")
    assert easy > 90 > 0 > hard
    assert np.isnan(judges.flesch_reading_ease(""))


def test_grouped_ridge_never_trains_on_the_claim_it_predicts():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(30), 20)
    claim_effect = rng.normal(0, 1, 30)[groups]
    one_hot = np.eye(30)[groups]
    # Features that only identify the claim predict nothing for a held-out claim.
    predictions = judges.grouped_ridge_predictions(one_hot, claim_effect, groups)
    assert np.isfinite(predictions).all()
    # (The correlation is not exactly zero: a held-out claim is predicted by the mean of
    # the other claims, which is slightly lower when the held-out ones are high.)
    assert np.corrcoef(predictions, claim_effect)[0, 1] < 0.1
    # A feature that carries the signal does.
    signal = rng.normal(0, 1, 600)
    features = np.column_stack([signal + rng.normal(0, 0.3, 600), rng.normal(0, 1, (600, 5))])
    predictions = judges.grouped_ridge_predictions(features, signal, groups)
    assert np.corrcoef(predictions, signal)[0, 1] > 0.9


def test_baseline_scores_are_keyed_by_hash_and_skip_the_control(synthetic):
    args = synthetic.drop_duplicates("arg_id")
    rng = np.random.default_rng(0)
    embeddings = rng.normal(0, 1, (len(args), 8))
    table = judges.baseline_scores(synthetic, embeddings=embeddings)
    assert table.index.name == "arg_id" and len(table) == len(args)
    assert list(table.columns) == ["word_count", "reading_ease", "embedding_ridge"]
    control = set(args.loc[args["is_control"], "arg_id"])
    assert table.loc[list(control), "embedding_ridge"].isna().all()
    assert table.loc[~table.index.isin(control), "embedding_ridge"].notna().all()
    # Length was planted to follow the argument effect.
    shift = synthetic.groupby("arg_id")["shift"].mean().reindex(table.index)
    treated = ~table.index.isin(control)
    assert np.corrcoef(table["word_count"][treated], shift[treated])[0, 1] > 0.05


def test_read_judge_scores(tmp_path):
    folder = tmp_path / judges.SCORES_DIR
    folder.mkdir()
    name = next(iter(judges.MODELS))
    pd.DataFrame({"arg_id": ["a", "b", "a"], "score": [1.5, 2.5, 1.5],
                  "digit_mass": [0.9, 0.9, 0.9]}).to_csv(folder / f"{name}.csv", index=False)
    table = judges.read_judge_scores(tmp_path)
    assert list(table.columns) == [name] and table[name].to_dict() == {"a": 1.5, "b": 2.5}


def test_cli_runs_the_synthetic_pipeline(tmp_path, capsys):
    code = cli.main(["run", "--synthetic", "--out", str(tmp_path), "--draws", "40",
                     "--sims", "5000", "--only", "e1,e3,e7"])
    assert code == 0
    printed = capsys.readouterr().out
    assert "prediction 3:" in printed and "prediction 7:" in printed
    assert (tmp_path / "summary.json").exists()
    assert cli.main(["summarize", "--out", str(tmp_path)]) == 0
