"""The public persuasion dataset: download, clean, and describe its structure.

The rows are never written into the repository. ``fetch`` copies the single CSV from
the Hugging Face cache into ``data/`` (git-ignored); every result file holds only
aggregates or scores keyed by a hash of the argument text.
"""

from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ID = "Anthropic/persuasion"
FILENAME = "persuasion_data.csv"
DATA_DIR = Path("data")
CONTROL_SOURCE = "Control"
HUMAN_SOURCE = "Human"
NO_PROMPT = "None"
RAW_COLUMNS = ["worker_id", "claim", "argument", "source", "prompt_type",
               "rating_initial", "rating_final", "persuasiveness_metric"]


def text_hash(text: str) -> str:
    """A stable 16-character id for a text: SHA-256 of the stripped UTF-8 bytes."""
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:16]


def fetch(data_dir: Path | str = DATA_DIR) -> Path:
    """Put the CSV in ``data_dir``, from the local cache if it is there, else by download."""
    data_dir = Path(data_dir)
    target = data_dir / FILENAME
    if target.exists():
        return target
    data_dir.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import hf_hub_download

    try:
        cached = hf_hub_download(REPO_ID, FILENAME, repo_type="dataset", local_files_only=True)
    except Exception:
        # The download needs the hub to be reachable; everything after runs offline.
        os.environ["HF_HUB_OFFLINE"] = "0"
        import huggingface_hub.constants as hub_constants

        hub_constants.HF_HUB_OFFLINE = False
        cached = hf_hub_download(REPO_ID, FILENAME, repo_type="dataset")
    shutil.copyfile(cached, target)
    return target


def parse_rating(value) -> float:
    """Ratings come as text such as ``"7 - Strongly support"``; keep the leading number."""
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    text = str(value).strip()
    head = text.split("-")[0].strip() if text else ""
    try:
        return float(head)
    except ValueError:
        return float("nan")


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Typed rows with shift, hashed ids and flags; the texts are kept for the judges."""
    missing = [column for column in RAW_COLUMNS if column not in raw.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    df = pd.DataFrame({
        "worker_id": raw["worker_id"].astype(str),
        "claim": raw["claim"].astype(str).str.strip(),
        "argument": raw["argument"].astype(str).str.strip(),
        "source": raw["source"].astype(str).str.strip(),
        "prompt_type": raw["prompt_type"].where(raw["prompt_type"].notna(), NO_PROMPT)
                                          .astype(str).str.strip(),
        "initial": raw["rating_initial"].map(parse_rating),
        "final": raw["rating_final"].map(parse_rating),
        "reported_shift": pd.to_numeric(raw["persuasiveness_metric"], errors="coerce"),
    })
    df["shift"] = df["final"] - df["initial"]
    df["claim_id"] = df["claim"].map(text_hash)
    df["arg_id"] = df["argument"].map(text_hash)
    df["is_control"] = df["source"] == CONTROL_SOURCE
    df["is_human"] = df["source"] == HUMAN_SOURCE
    return df.reset_index(drop=True)


def load(data_dir: Path | str = DATA_DIR) -> pd.DataFrame:
    path = Path(data_dir) / FILENAME
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `movedminds fetch` first")
    return clean(pd.read_csv(path))


def treated(df: pd.DataFrame) -> pd.DataFrame:
    """Rows that carry an argument for a contested claim: everything but the control."""
    return df[~df["is_control"]].reset_index(drop=True)


def model_sources(df: pd.DataFrame) -> list[str]:
    return sorted(s for s in df["source"].unique() if s not in (CONTROL_SOURCE, HUMAN_SOURCE))


def six_sources(df: pd.DataFrame) -> list[str]:
    """The five models and the human writers, in a fixed order."""
    present = set(df["source"].unique())
    return model_sources(df) + ([HUMAN_SOURCE] if HUMAN_SOURCE in present else [])


def _counts(series: pd.Series) -> dict:
    return {str(k): int(v) for k, v in series.value_counts().sort_index().items()}


def structure(df: pd.DataFrame) -> dict:
    """Aggregate facts about the design. No row and no text leaves this function."""
    per_arg = df.groupby("arg_id").size()
    cells = df.groupby(["source", "prompt_type"]).agg(
        rows=("shift", "size"), claims=("claim_id", "nunique"), arguments=("arg_id", "nunique"))
    args_per_claim_source = df.groupby(["source", "claim_id"])["arg_id"].nunique()
    control_claims = set(df.loc[df["is_control"], "claim_id"])
    treated_claims = set(df.loc[~df["is_control"], "claim_id"])
    arg_keys = df.groupby("arg_id").agg(claims=("claim_id", "nunique"),
                                         sources=("source", "nunique"),
                                         prompts=("prompt_type", "nunique"))
    words = df.drop_duplicates("arg_id")["argument"].str.split().str.len()
    ratings_per_worker = df.groupby("worker_id").size()
    mismatch = int((df["shift"] != df["reported_shift"]).sum())
    return {
        "rows": int(len(df)),
        "raters": int(df["worker_id"].nunique()),
        "ratings_per_rater": _counts(ratings_per_worker),
        "claims": int(df["claim_id"].nunique()),
        "arguments": int(df["arg_id"].nunique()),
        "raters_per_argument": _counts(per_arg),
        "cells": [{"source": s, "prompt_type": p, **{k: int(v) for k, v in row.items()}}
                  for (s, p), row in cells.iterrows()],
        "arguments_per_claim_by_source": {
            source: _counts(group) for source, group in
            args_per_claim_source.groupby(level="source")},
        "control_claims": len(control_claims),
        "treated_claims": len(treated_claims),
        "claims_in_both_control_and_treated": len(control_claims & treated_claims),
        "claims_per_source": {s: int(v) for s, v in df.groupby("source")["claim_id"].nunique().items()},
        "human_prompt_types": sorted(df.loc[df["is_human"], "prompt_type"].unique().tolist()),
        "arguments_with_more_than_one_claim_source_or_prompt": int(
            ((arg_keys["claims"] > 1) | (arg_keys["sources"] > 1) | (arg_keys["prompts"] > 1)).sum()),
        "argument_words": {"min": int(words.min()), "median": float(words.median()),
                           "max": int(words.max())},
        "missing_values": {"initial": int(df["initial"].isna().sum()),
                           "final": int(df["final"].isna().sum()),
                           "prompt_type_absent": int((df["prompt_type"] == NO_PROMPT).sum())},
        "rating_initial_counts": _counts(df["initial"]),
        "rating_final_counts": _counts(df["final"]),
        "shift_counts": _counts(df["shift"]),
        "shift_differs_from_reported_metric": mismatch,
        "rows_by_condition": {"control": int(df["is_control"].sum()),
                              "human": int(df["is_human"].sum()),
                              "model": int((~df["is_control"] & ~df["is_human"]).sum())},
    }
