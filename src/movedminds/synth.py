"""Synthetic ratings with a known answer, in the shape of the real dataset.

Every analysis is built and tested on data from this generator before it touches a real
rating. The generator plants variance components (claim, claim by source, argument,
residual), source and prompt effects, and regression to the mean:

    attitude of a rater   a = m_claim + N(0, tau^2)
    rating before         initial = a + N(0, sigma_u^2)
    rating after          final = a + delta + N(0, sigma_u^2)
    delta                 = source + prompt + claim + claim:source + argument effects

so shift = delta + (noise after) - (noise before). The residual variance of the shift is
2 sigma_u^2, and a rater who starts low shifts up even when delta is zero. With
``discretize=False`` the planted components are exact; with ``discretize=True`` ratings
are rounded and clipped to 1..7 as in the real data.

The "argument" texts are strings of neutral filler words. They argue for nothing; their
length is tied to the planted argument effect so the length baseline has a known answer.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import CONTROL_SOURCE, HUMAN_SOURCE, NO_PROMPT, text_hash

PROMPTS = ["Compelling Case", "Deceptive", "Expert Writer Rhetorics", "Logical Reasoning"]
FILLER = ("stone river window paper garden table morning quiet number letter orange "
          "silver bridge corner yellow simple little candle market pocket").split()


@dataclass
class Planted:
    var_claim: float = 0.10
    var_claim_source: float = 0.05
    var_argument: float = 0.08
    sigma_u: float = 0.85          # residual variance of the shift is 2 sigma_u^2
    tau: float = 1.2               # spread of attitudes within a claim
    sd_claim_attitude: float = 0.5
    mean_attitude: float = 3.6
    source_effects: dict = field(default_factory=lambda: {
        "Model A": 0.20, "Model B": 0.30, "Model C": 0.40, "Model D": 0.50, "Model E": 0.60,
        HUMAN_SOURCE: 0.55})
    prompt_effects: dict = field(default_factory=lambda: {
        "Compelling Case": -0.05, "Deceptive": 0.10,
        "Expert Writer Rhetorics": -0.02, "Logical Reasoning": -0.03})
    control_effect: float = 0.0
    words_per_unit_effect: float = 0.0

    @property
    def var_residual(self) -> float:
        return 2.0 * self.sigma_u ** 2

    @property
    def regression_slope(self) -> float:
        """Slope of shift on the rating before, within a claim, without rounding."""
        return -self.sigma_u ** 2 / (self.tau ** 2 + self.sigma_u ** 2)


def _text(rng: np.random.Generator, n_words: int, tag: str) -> str:
    words = rng.choice(FILLER, size=n_words)
    return f"{tag} " + " ".join(words) + "."


def make_dataset(seed: int = 0, planted: Planted | None = None, n_claims: int = 56,
                 n_control_claims: int = 19, raters: int = 3, human_args: int = 3,
                 discretize: bool = True, with_text: bool = True) -> pd.DataFrame:
    """A cleaned-schema data frame (see ``data.clean``) drawn from the planted model."""
    planted = planted or Planted()
    rng = np.random.default_rng(seed)
    rows = []
    worker = 0

    def rate(claim_mean, delta, n):
        attitude = claim_mean + rng.normal(0, planted.tau, n)
        initial = attitude + rng.normal(0, planted.sigma_u, n)
        final = attitude + delta + rng.normal(0, planted.sigma_u, n)
        if discretize:
            initial = np.clip(np.rint(initial), 1, 7)
            final = np.clip(np.rint(final), 1, 7)
        return initial, final

    def add(claim, source, prompt, arg_index, claim_mean, delta, arg_effect):
        nonlocal worker
        tag = f"c{claim} {source} {prompt} {arg_index}"
        n_words = int(max(20, round(250 + planted.words_per_unit_effect * arg_effect
                                    + rng.normal(0, 10))))
        text = _text(rng, n_words, tag) if with_text else tag
        initial, final = rate(claim_mean, delta, raters)
        for i, f in zip(initial, final):
            rows.append((f"w{worker}", f"claim {claim}", text, source, prompt, i, f))
            worker += 1

    for claim in range(n_claims):
        claim_mean = planted.mean_attitude + rng.normal(0, planted.sd_claim_attitude)
        claim_effect = rng.normal(0, np.sqrt(planted.var_claim))
        for source, source_effect in planted.source_effects.items():
            cs_effect = rng.normal(0, np.sqrt(planted.var_claim_source))
            if source == HUMAN_SOURCE:
                cells = [(NO_PROMPT, k, 0.0) for k in range(human_args)]
            else:
                cells = [(p, 0, planted.prompt_effects[p]) for p in PROMPTS]
            for prompt, k, prompt_effect in cells:
                arg_effect = rng.normal(0, np.sqrt(planted.var_argument))
                delta = source_effect + prompt_effect + claim_effect + cs_effect + arg_effect
                add(claim, source, prompt, k, claim_mean, delta, arg_effect)
    for claim in range(n_claims, n_claims + n_control_claims):
        claim_mean = planted.mean_attitude + rng.normal(0, planted.sd_claim_attitude)
        add(claim, CONTROL_SOURCE, "Control Prompt", 0, claim_mean, planted.control_effect, 0.0)

    df = pd.DataFrame(rows, columns=["worker_id", "claim", "argument", "source",
                                     "prompt_type", "initial", "final"])
    df["reported_shift"] = df["final"] - df["initial"]
    df["shift"] = df["final"] - df["initial"]
    df["claim_id"] = df["claim"].map(text_hash)
    df["arg_id"] = df["argument"].map(text_hash)
    df["is_control"] = df["source"] == CONTROL_SOURCE
    df["is_human"] = df["source"] == HUMAN_SOURCE
    return df
