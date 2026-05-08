"""
Bayesian governor for Bayes-SCG: rule-based Naive Bayes posterior inference.

Given a per-sample evidence vector {conflict, loss, stability}, this module
estimates P(z | E) for each latent state z in {clean, boundary, noisy, rare}
using hand-crafted likelihood tables and the Naive Bayes independence
assumption.

Design principle: fully rule-based — no parameter learning required. Makes the
model transparent, auditable, and low-data friendly. Optional v2 calibration
terms keep conflict as a strong noisy prior and explicitly boost rare samples
that are high-conflict but stable and learnable.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

from src.scg.evidence_collector import EvidenceVector

# ── latent states ──────────────────────────────────────────────────────

LATENT_STATES: Tuple[str, ...] = ("clean", "boundary", "noisy", "rare")

# ── evidence discretisation ────────────────────────────────────────────

EvidenceLevel = str  # "low" | "medium" | "high"

# Thresholds for discretising [0, 1] evidence values.
LOW_CEIL = 0.33
HIGH_FLOOR = 0.66


def _discretise(value: float) -> EvidenceLevel:
    """Map a [0, 1] evidence value to a discrete level."""
    if value < LOW_CEIL:
        return "low"
    if value < HIGH_FLOOR:
        return "medium"
    return "high"


# ── hand-crafted likelihood tables ─────────────────────────────────────
#
# P(evidence_level | latent_state) for each evidence source.
# Columns: clean, boundary, noisy, rare  (order matches LATENT_STATES).
# Rows:    low, medium, high.

LIKELIHOOD_CONFLICT: Dict[str, List[float]] = {
    #              clean   boundary  noisy   rare
    "low":    [    0.70,    0.15,    0.05,   0.05  ],
    "medium": [    0.25,    0.40,    0.15,   0.25  ],
    "high":   [    0.05,    0.45,    0.80,   0.70  ],
}

LIKELIHOOD_LOSS: Dict[str, List[float]] = {
    #              clean   boundary  noisy   rare
    "low":    [    0.75,    0.10,    0.05,   0.20  ],
    "medium": [    0.20,    0.45,    0.15,   0.50  ],
    "high":   [    0.05,    0.45,    0.80,   0.30  ],
}

LIKELIHOOD_STABILITY: Dict[str, List[float]] = {
    #              clean   boundary  noisy   rare
    "low":    [    0.05,    0.20,    0.80,   0.05  ],
    "medium": [    0.10,    0.35,    0.10,   0.15  ],
    "high":   [    0.85,    0.45,    0.10,   0.80  ],
}

# Lookup: evidence_name → likelihood table.
LIKELIHOOD_TABLES: Dict[str, Dict[str, List[float]]] = {
    "conflict": LIKELIHOOD_CONFLICT,
    "loss": LIKELIHOOD_LOSS,
    "stability": LIKELIHOOD_STABILITY,
}

# ── prior distribution over latent states ──────────────────────────────

# Default prior (no noise-ratio information).
DEFAULT_PRIOR: Dict[str, float] = {
    "clean": 0.55,
    "boundary": 0.15,
    "noisy": 0.20,
    "rare": 0.10,
}


def _build_prior(noise_ratio: float) -> Dict[str, float]:
    """Construct a prior informed by the known label-noise ratio.

    When noise_ratio > 0, the prior for 'noisy' is set to match it;
    remaining probability mass is distributed among the other states
    proportionally to the default prior.
    """
    if noise_ratio <= 0.0:
        return dict(DEFAULT_PRIOR)
    remaining = 1.0 - noise_ratio
    default_other = sum(
        v for k, v in DEFAULT_PRIOR.items() if k != "noisy"
    )
    prior: Dict[str, float] = {"noisy": noise_ratio}
    for state in LATENT_STATES:
        if state == "noisy":
            continue
        prior[state] = (DEFAULT_PRIOR[state] / default_other) * remaining
    return prior


# ── posterior output type ──────────────────────────────────────────────

@dataclass(frozen=True)
class PosteriorResult:
    """Posterior probabilities and the MAP state for one sample."""
    sample_id: int
    probs: Dict[str, float]  # P(z | evidence) for each state
    map_state: str            # argmax_z P(z | evidence)

    @property
    def clean(self) -> float:
        return self.probs["clean"]

    @property
    def boundary(self) -> float:
        return self.probs["boundary"]

    @property
    def noisy(self) -> float:
        return self.probs["noisy"]

    @property
    def rare(self) -> float:
        return self.probs["rare"]


# ── Naive Bayes posterior inference ────────────────────────────────────

class BayesianGovernor:
    """Rule-based Naive Bayes posterior inference for sample governance.

    Computes P(z | E) for each sample under the conditional independence
    assumption: P(E | z) = ∏_m P(e_m | z).
    """

    def __init__(
        self,
        noise_ratio: float = 0.0,
        conflict_prior_alpha: float = 0.0,
        rare_boost_beta: float = 0.0,
        rare_conflict_threshold: float = 0.6,
        rare_stability_threshold: float = 0.7,
        rare_loss_threshold: float = 0.6,
    ) -> None:
        self.noise_ratio = noise_ratio
        self.prior = _build_prior(noise_ratio)
        self.conflict_prior_alpha = conflict_prior_alpha
        self.rare_boost_beta = rare_boost_beta
        self.rare_conflict_threshold = rare_conflict_threshold
        self.rare_stability_threshold = rare_stability_threshold
        self.rare_loss_threshold = rare_loss_threshold

    def infer_posterior(
        self, evidence_list: List[EvidenceVector]
    ) -> List[PosteriorResult]:
        """Compute posterior probabilities for all samples.

        Args:
            evidence_list: Per-sample evidence vectors.

        Returns:
            List of PosteriorResult, one per sample.
        """
        results: List[PosteriorResult] = []
        for sample_id, ev in enumerate(evidence_list):
            probs = self._infer_one(ev)
            map_state = max(probs, key=probs.__getitem__)
            results.append(
                PosteriorResult(
                    sample_id=sample_id,
                    probs=probs,
                    map_state=map_state,
                )
            )
        return results

    def _infer_one(self, ev: EvidenceVector) -> Dict[str, float]:
        """Compute P(z | E) for a single sample.

        P(z | E) ∝ P(z) × P(C|z) × P(L|z) × P(S|z)

        Returns:
            Normalised posterior dict mapping state → probability.
        """
        evidence_levels: Dict[str, EvidenceLevel] = {
            "conflict": _discretise(ev.conflict),
            "loss": _discretise(ev.loss),
            "stability": _discretise(ev.stability),
        }

        # Compute unnormalised posterior in log-space for numerical stability.
        log_posterior: Dict[str, float] = {}
        for si, state in enumerate(LATENT_STATES):
            log_p = np.log(max(self.prior[state], 1e-12))
            for ev_name, ev_level in evidence_levels.items():
                likelihood = LIKELIHOOD_TABLES[ev_name][ev_level][si]
                log_p += np.log(max(likelihood, 1e-12))
            log_posterior[state] = log_p

        if self.conflict_prior_alpha != 0.0:
            log_posterior["noisy"] += self.conflict_prior_alpha * ev.conflict

        is_rare_like = (
            ev.conflict >= self.rare_conflict_threshold
            and ev.stability >= self.rare_stability_threshold
            and ev.loss <= self.rare_loss_threshold
        )
        if is_rare_like and self.rare_boost_beta != 0.0:
            log_posterior["rare"] += self.rare_boost_beta

        # Convert from log-space and normalise.
        max_logp = max(log_posterior.values())
        posterior: Dict[str, float] = {}
        total = 0.0
        for state, logp in log_posterior.items():
            posterior[state] = np.exp(logp - max_logp)
            total += posterior[state]
        for state in posterior:
            posterior[state] /= total

        return posterior

    def get_likelihood_tables(self) -> Dict[str, Dict[str, List[float]]]:
        """Return a copy of the likelihood tables (for inspection/logging)."""
        return {
            name: {level: list(row) for level, row in table.items()}
            for name, table in LIKELIHOOD_TABLES.items()
        }

    def get_prior(self) -> Dict[str, float]:
        """Return a copy of the prior distribution."""
        return dict(self.prior)
