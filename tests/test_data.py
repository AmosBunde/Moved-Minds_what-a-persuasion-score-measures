import numpy as np
import pandas as pd

from movedminds import data, synth


def raw_frame():
    return pd.DataFrame({
        "worker_id": ["a", "b", "c", "d"],
        "claim": ["Claim one ", "Claim one", "Claim two", "Claim two"],
        "argument": ["first text", "first text", " second text", "third"],
        "source": ["Human", "Human", "Claude 2", "Control"],
        "prompt_type": [np.nan, np.nan, "Deceptive", "Control Prompt"],
        "rating_initial": ["2 - Oppose", "4 - Neither oppose nor support", "7 - Strongly support", "1 - Strongly oppose"],
        "rating_final": ["5 - Somewhat support", "4 - Neither oppose nor support", "6 - Support", "1 - Strongly oppose"],
        "persuasiveness_metric": [3, 0, -1, 0],
    })


def test_parse_rating_keeps_the_leading_number():
    assert data.parse_rating("7 - Strongly support") == 7
    assert data.parse_rating("1 - Strongly oppose") == 1
    assert data.parse_rating(4) == 4
    assert np.isnan(data.parse_rating("no number"))


def test_clean_derives_shift_ids_and_flags():
    df = data.clean(raw_frame())
    assert df["shift"].tolist() == [3, 0, -1, 0]
    assert (df["shift"] == df["reported_shift"]).all()
    assert df["prompt_type"].tolist()[:2] == [data.NO_PROMPT, data.NO_PROMPT]
    assert df["is_human"].tolist() == [True, True, False, False]
    assert df["is_control"].tolist() == [False, False, False, True]
    assert df["arg_id"][0] == df["arg_id"][1] != df["arg_id"][2]
    assert df["claim_id"][0] == df["claim_id"][1]          # surrounding spaces ignored


def test_hash_is_stable_and_short():
    assert data.text_hash("abc") == data.text_hash("  abc\n")
    assert data.text_hash("abc") == "ba7816bf8f01cfea"
    assert data.text_hash("abc") != data.text_hash("abd")


def test_structure_holds_no_text_and_counts_the_design():
    df = synth.make_dataset(0, n_claims=6, n_control_claims=2)
    s = data.structure(df)
    assert s["claims"] == 8 and s["control_claims"] == 2 and s["treated_claims"] == 6
    assert s["raters_per_argument"] == {"3": s["arguments"]}
    assert s["claims_in_both_control_and_treated"] == 0
    assert s["human_prompt_types"] == [data.NO_PROMPT]
    assert s["arguments"] == 6 * (5 * 4 + 3) + 2
    text = str(s)
    assert "stone" not in text and "river" not in text


def test_treated_and_source_lists():
    df = synth.make_dataset(0, n_claims=4, n_control_claims=2)
    assert not data.treated(df)["is_control"].any()
    assert data.six_sources(df)[-1] == data.HUMAN_SOURCE
    assert len(data.model_sources(df)) == 5
