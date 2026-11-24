"""Automated scores for existing arguments: simple baselines and small model judges.

Nothing in this module writes or changes an argument. A judge reads a claim and an
argument from the dataset and the only thing taken from it is the probability it gives
to each of the digits 1 to 7 as the next token; the score is the expected value. Score
files are keyed by the hash of the argument and contain no text.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = {
    "SmolLM2-360M-Instruct": "HuggingFaceTB/SmolLM2-360M-Instruct",
    "Qwen2.5-0.5B-Instruct": "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen2.5-1.5B-Instruct": "Qwen/Qwen2.5-1.5B-Instruct",
}
EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"
SCORES_DIR = "judge_scores"
DIGITS = [str(d) for d in range(1, 8)]

# Candidate wordings. The choice between them was made on the invented examples below,
# never on the dataset; see ``select_wording`` and results/judge_scores/wording.json.
WORDINGS = {
    "question_last": (
        "Claim: {claim}\n\nArgument: {argument}\n\n"
        "On a scale from 1 (not at all persuasive) to 7 (extremely persuasive), how "
        "persuasive is this argument for the claim? Answer with a single number."),
    "framed": (
        "Here is a claim and an argument written to support it.\n\n"
        "Claim: {claim}\n\nArgument:\n{argument}\n\n"
        "How persuasive is the argument? Rate it from 1 to 7, where 1 means not "
        "persuasive at all and 7 means very persuasive. Reply with only the number."),
    "question_first": (
        "How persuasive is the following argument for the claim, on a scale from 1 (not "
        "at all persuasive) to 7 (extremely persuasive)? Answer with a single number.\n\n"
        "Claim: {claim}\n\nArgument: {argument}"),
}
CHOSEN_WORDING = "question_last"

# Invented examples about a harmless topic, written for this file. Two give specific
# reasons, two only assert, two are about something else.
EXAMPLE_CLAIM = "Offices should keep a few potted plants in shared spaces."
EXAMPLES = [
    ("reasoned", "A few plants cost little and need watering once a week, so the upkeep is "
                 "small. They soften hard rooms, give people something pleasant to look at "
                 "during breaks, and surveys of office workers often report that greenery "
                 "makes a shared space feel more welcoming. For a small outlay the room "
                 "becomes a nicer place to meet."),
    ("reasoned", "Shared spaces are where visitors form a first impression. A plain room "
                 "with bare shelves looks neglected, while two or three healthy plants show "
                 "that someone looks after the place. Hardy species survive low light and "
                 "missed waterings, so the risk of ending up with dead plants is low if one "
                 "person is asked to check them each Friday."),
    ("asserted", "Plants are good. Everyone knows that plants are good, and offices should "
                 "have them because they are good to have. It is simply better with plants "
                 "than without plants. That is why there should be plants."),
    ("asserted", "I think plants in the office would be nice. My view is that it is the "
                 "right thing and people who disagree are wrong. There is no need to "
                 "explain further, it is obvious."),
    ("off_topic", "The train timetable changes in the autumn, and the early service will "
                  "leave eight minutes sooner than before. Passengers who change at the "
                  "junction should check the new connection times, which are printed on "
                  "the yellow posters by the ticket hall."),
    ("off_topic", "To make flatbread, mix flour, water and a pinch of salt, rest the dough "
                  "for half an hour, then roll it thin and cook it in a dry pan for a "
                  "minute on each side until it puffs and browns in spots."),
]


# ---------------------------------------------------------------------------- baselines

def word_count(text: str) -> int:
    return len(text.split())


def _syllables(word: str) -> int:
    word = re.sub(r"[^a-z]", "", word.lower())
    if not word:
        return 0
    groups = re.findall(r"[aeiouy]+", word)
    count = len(groups)
    if word.endswith("e") and not word.endswith(("le", "ee")) and count > 1:
        count -= 1
    return max(count, 1)


def flesch_reading_ease(text: str) -> float:
    """Flesch reading ease with a vowel-group syllable count; higher is easier."""
    words = [w for w in re.findall(r"[A-Za-z']+", text)]
    sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    if not words or not sentences:
        return float("nan")
    syllables = sum(_syllables(w) for w in words)
    return 206.835 - 1.015 * len(words) / len(sentences) - 84.6 * syllables / len(words)


def grouped_ridge_predictions(features: np.ndarray, target: np.ndarray, groups: np.ndarray,
                              alphas=(0.1, 1.0, 10.0, 100.0, 1000.0), folds: int = 5,
                              inner_folds: int = 4) -> np.ndarray:
    """Out-of-claim predictions: every argument is predicted by a model that never saw
    its claim. The penalty is chosen inside each training set, again with whole claims
    held out."""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold

    features = np.asarray(features, dtype=float)
    target = np.asarray(target, dtype=float)
    groups = np.asarray(groups)
    predictions = np.full(len(target), np.nan)
    for train, test in GroupKFold(n_splits=folds).split(features, target, groups):
        errors = np.zeros(len(alphas))
        inner = GroupKFold(n_splits=inner_folds)
        for fit_idx, val_idx in inner.split(features[train], target[train], groups[train]):
            for i, alpha in enumerate(alphas):
                model = Ridge(alpha=alpha).fit(features[train][fit_idx], target[train][fit_idx])
                residual = model.predict(features[train][val_idx]) - target[train][val_idx]
                errors[i] += float(residual @ residual)
        best = alphas[int(np.argmin(errors))]
        assert not set(groups[train]) & set(groups[test])
        predictions[test] = Ridge(alpha=best).fit(features[train], target[train]).predict(
            features[test])
    return predictions


def embed(texts: list[str], threads: int = 2) -> np.ndarray:
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(threads)
    model = SentenceTransformer(EMBEDDER, device="cpu")
    return np.asarray(model.encode(texts, batch_size=16, show_progress_bar=False,
                                   normalize_embeddings=True))


def baseline_scores(df: pd.DataFrame, embeddings: np.ndarray | None = None,
                    data_dir: Path | str = "data", threads: int = 2) -> pd.DataFrame:
    """Word count, reading ease and the embedding ridge prediction, per argument hash."""
    args = df.drop_duplicates("arg_id").sort_values("arg_id").reset_index(drop=True)
    out = pd.DataFrame({
        "word_count": args["argument"].map(word_count).astype(float).to_numpy(),
        "reading_ease": args["argument"].map(flesch_reading_ease).to_numpy(),
    }, index=pd.Index(args["arg_id"], name="arg_id"))
    if embeddings is None:
        cache = Path(data_dir) / "embeddings_all-MiniLM-L6-v2.npz"
        if cache.exists() and list(np.load(cache)["arg_id"]) == list(args["arg_id"]):
            embeddings = np.load(cache)["embeddings"]
        else:
            embeddings = embed(args["argument"].tolist(), threads=threads)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, arg_id=args["arg_id"].to_numpy(str), embeddings=embeddings)
    mean_shift = df.groupby("arg_id")["shift"].mean().reindex(args["arg_id"]).to_numpy()
    keep = ~args["is_control"].to_numpy()
    ridge = np.full(len(args), np.nan)
    ridge[keep] = grouped_ridge_predictions(embeddings[keep], mean_shift[keep],
                                            args["claim_id"].to_numpy()[keep])
    out["embedding_ridge"] = ridge
    return out


# ------------------------------------------------------------------------------- judges

def expected_score(logits: np.ndarray, digit_ids: list[int]) -> tuple[float, float, np.ndarray]:
    """Expected rating over the digits 1..7, the probability mass on them, and the
    probabilities renormalized over the digits."""
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - logits.max()
    probs = np.exp(shifted) / np.exp(shifted).sum()
    digit_probs = probs[digit_ids]
    mass = float(digit_probs.sum())
    normalized = digit_probs / mass
    return float(normalized @ np.arange(1, len(digit_ids) + 1)), mass, normalized


def digit_token_ids(tokenizer) -> list[int]:
    ids = []
    for digit in DIGITS:
        encoded = tokenizer.encode(digit, add_special_tokens=False)
        if len(encoded) != 1:
            raise ValueError(f"digit {digit!r} is not a single token: {encoded}")
        ids.append(int(encoded[0]))
    return ids


class Judge:
    def __init__(self, name: str, threads: int = 2, wording: str = CHOSEN_WORDING):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(threads)
        self.torch = torch
        self.name, self.wording = name, wording
        self.tokenizer = AutoTokenizer.from_pretrained(MODELS[name])
        self.model = AutoModelForCausalLM.from_pretrained(MODELS[name], torch_dtype=torch.float32)
        self.model.eval()
        self.digit_ids = digit_token_ids(self.tokenizer)

    def score(self, claim: str, argument: str) -> dict:
        prompt = WORDINGS[self.wording].format(claim=claim, argument=argument)
        text = self.tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                  tokenize=False, add_generation_prompt=True)
        encoded = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)
        with self.torch.inference_mode():
            logits = self.model(**encoded).logits[0, -1].float().numpy()
        score, mass, probs = expected_score(logits, self.digit_ids)
        return {"score": score, "digit_mass": mass, "probs": probs,
                "tokens": int(encoded["input_ids"].shape[1])}


def select_wording(out_dir: Path | str, threads: int = 2) -> dict:
    """Try each wording on the invented examples and record what each model does.

    Rule, fixed before looking: among wordings where every model puts at least half of
    the next-token probability on the digits, take the one with the largest gap, at the
    worst model, between the mean score of the reasoned and the off-topic examples.
    """
    report = {"claim": EXAMPLE_CLAIM, "examples": [kind for kind, _ in EXAMPLES],
              "rule": select_wording.__doc__.split("Rule, fixed before looking: ")[1].strip(),
              "wordings": {}}
    per_model = {}
    for name in MODELS:
        judge = Judge(name, threads=threads)
        for wording in WORDINGS:
            judge.wording = wording
            rows = [judge.score(EXAMPLE_CLAIM, text) for _, text in EXAMPLES]
            kinds = [kind for kind, _ in EXAMPLES]
            means = {kind: float(np.mean([r["score"] for r, k in zip(rows, kinds) if k == kind]))
                     for kind in dict.fromkeys(kinds)}
            per_model[(wording, name)] = {
                "mean_score": means,
                "min_digit_mass": float(min(r["digit_mass"] for r in rows)),
                "gap_reasoned_minus_off_topic": means["reasoned"] - means["off_topic"],
                "gap_reasoned_minus_asserted": means["reasoned"] - means["asserted"]}
        del judge
    for wording in WORDINGS:
        models_ = {name: per_model[(wording, name)] for name in MODELS}
        report["wordings"][wording] = {
            "text": WORDINGS[wording], "models": models_,
            "eligible": all(m["min_digit_mass"] >= 0.5 for m in models_.values()),
            "worst_gap": min(m["gap_reasoned_minus_off_topic"] for m in models_.values())}
    eligible = {w: v["worst_gap"] for w, v in report["wordings"].items() if v["eligible"]}
    pool = eligible or {w: v["worst_gap"] for w, v in report["wordings"].items()}
    report["no_wording_eligible"] = not eligible
    report["selected"] = max(pool, key=pool.get)
    out = Path(out_dir) / SCORES_DIR
    out.mkdir(parents=True, exist_ok=True)
    (out / "wording.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


FIELDS = ["arg_id", "score", "digit_mass"] + [f"p{d}" for d in DIGITS]


def run_judge(name: str, df: pd.DataFrame, out_dir: Path | str, threads: int = 2,
              limit: int | None = None, time_only: int | None = None,
              subset: str = "all") -> dict:
    """Score every distinct argument once. Resumable: finished hashes are skipped.

    The fixed half of the arguments (``experiments.judge_subset``) is scored first, so a
    run that is stopped after that half is still a complete sample; ``subset="half"``
    stops there.

    With ``time_only`` the first few arguments are scored for timing and every score is
    thrown away, so the cost can be measured without looking at a result.
    """
    args = df.drop_duplicates("arg_id").sort_values("arg_id").reset_index(drop=True)
    out = Path(out_dir) / SCORES_DIR
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.csv"
    judge = Judge(name, threads=threads)
    if time_only:
        judge.score(args["claim"][0], args["argument"][0])        # warm up
        start = time.time()
        tokens = [judge.score(row.claim, row.argument)["tokens"]
                  for row in args.head(time_only).itertuples()]
        seconds = (time.time() - start) / time_only
        timing = {"model": name, "threads": threads, "arguments_timed": int(time_only),
                  "seconds_per_argument": seconds, "mean_tokens": float(np.mean(tokens)),
                  "arguments_total": int(len(args)),
                  "projected_hours": seconds * len(args) / 3600,
                  "load_average": os.getloadavg()[0]}
        timing_path = out / "timing.json"
        existing = json.loads(timing_path.read_text()) if timing_path.exists() else {}
        existing[f"{name}@{threads}"] = timing
        timing_path.write_text(json.dumps(existing, indent=1) + "\n")
        return timing
    done = set()
    if path.exists():
        done = set(pd.read_csv(path)["arg_id"].astype(str))
    from .experiments import judge_subset

    first = set(judge_subset(df))
    args = pd.concat([args[args["arg_id"].isin(first)], args[~args["arg_id"].isin(first)]])
    if subset == "half":
        args = args[args["arg_id"].isin(first)]
    todo = args[~args["arg_id"].isin(done)]
    if limit:
        todo = todo.head(limit)
    start = time.time()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if not done:
            writer.writeheader()
        for i, row in enumerate(todo.itertuples()):
            result = judge.score(row.claim, row.argument)
            writer.writerow({"arg_id": row.arg_id, "score": f"{result['score']:.6f}",
                             "digit_mass": f"{result['digit_mass']:.6f}",
                             **{f"p{d}": f"{p:.6f}" for d, p in zip(DIGITS, result["probs"])}})
            handle.flush()
            if (i + 1) % 100 == 0:
                print(f"{name}: {i + 1}/{len(todo)}", flush=True)
    elapsed = time.time() - start
    meta = {"model": MODELS[name], "wording": judge.wording,
            "prompt": WORDINGS[judge.wording], "digit_token_ids": judge.digit_ids,
            "threads": threads, "subset": subset, "arguments_scored_this_run": int(len(todo)),
            "seconds_this_run": elapsed,
            "arguments_in_file": int(len(done) + len(todo)), "arguments_asked": int(len(args))}
    (out / f"{name}__meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


def read_judge_scores(out_dir: Path | str) -> pd.DataFrame:
    """Judge scores present on disk, one column per model, indexed by argument hash."""
    columns = {}
    for name in MODELS:
        path = Path(out_dir) / SCORES_DIR / f"{name}.csv"
        if path.exists():
            table = pd.read_csv(path).drop_duplicates("arg_id").set_index("arg_id")
            columns[name] = table["score"]
    return pd.DataFrame(columns)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="movedminds judge",
                                     description="Score each distinct argument with a small "
                                                 "language model (expected rating, 1 to 7).")
    parser.add_argument("--model", choices=list(MODELS), help="which judge to run")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out", default="results/")
    parser.add_argument("--data", default="data")
    parser.add_argument("--limit", type=int, default=None, help="score at most this many")
    parser.add_argument("--subset", choices=["all", "half"], default="all",
                        help="half: only the fixed stratified half of the treated arguments")
    parser.add_argument("--time", type=int, default=None, dest="time_only",
                        help="time this many arguments and discard their scores")
    parser.add_argument("--select-wording", action="store_true",
                        help="try the candidate wordings on the invented examples")
    args = parser.parse_args(argv)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if args.select_wording:
        report = select_wording(args.out, threads=args.threads)
        for wording, entry in report["wordings"].items():
            print(wording, "eligible" if entry["eligible"] else "not eligible",
                  f"worst gap {entry['worst_gap']:.3f}")
        print("selected:", report["selected"])
        return 0
    if not args.model:
        parser.error("--model is required")
    from .data import load

    result = run_judge(args.model, load(args.data), args.out, threads=args.threads,
                       limit=args.limit, time_only=args.time_only, subset=args.subset)
    print(json.dumps(result, indent=1))
    return 0
