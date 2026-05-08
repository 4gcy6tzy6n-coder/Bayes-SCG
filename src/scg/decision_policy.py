"""
Bayesian decision policy for Bayes-SCG: risk-minimising action selection.

Given posterior probabilities P(z | E) for each latent state, this module
selects the governance action that minimises expected risk, then maps the
chosen action to a training weight.

Two modes are supported:
  - "action":     Hard action selection via minimum expected risk, then
                  action → weight mapping.
  - "posterior_weight":  Soft weighted combination of base weights, using
                  posterior probabilities directly — retains full
                  probabilistic interpretation.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from src.scg.bayesian_governor import LATENT_STATES, PosteriorResult

# ── governance actions ─────────────────────────────────────────────────

Action = str
ACTIONS: Tuple[Action, ...] = ("normal", "downweight", "quarantine", "protect")

# ── risk matrix ───────────────────────────────────────────────────────
#
# λ(a, z): cost of taking action a when the true latent state is z.
# Lower cost = better match.
# Rows:    actions  (normal, downweight, quarantine, protect)
# Columns: states   (clean, boundary, noisy, rare)

RISK_MATRIX: Dict[Action, Dict[str, float]] = {
    #               clean  boundary  noisy  rare
    "normal":     {"clean": 0.0, "boundary": 1.0, "noisy": 3.0, "rare": 2.0},
    "downweight": {"clean": 1.0, "boundary": 0.0, "noisy": 1.0, "rare": 1.0},
    "quarantine": {"clean": 2.0, "boundary": 2.0, "noisy": 0.0, "rare": 3.0},
    "protect":    {"clean": 2.0, "boundary": 2.0, "noisy": 3.0, "rare": 0.0},
}

# ── action → weight mapping (hard-decision mode) ───────────────────────

ACTION_WEIGHT: Dict[Action, float] = {
    "normal": 1.0,
    "downweight": 0.5,
    "quarantine": 0.2,
    "protect": 1.1,
}

# ── state → base weight (posterior-weighted mode) ──────────────────────

STATE_BASE_WEIGHT: Dict[str, float] = {
    "clean": 1.0,
    "boundary": 0.5,
    "noisy": 0.2,
    "rare": 1.1,
}

STATE_ACTION: Dict[str, Action] = {
    "clean": "normal",
    "boundary": "downweight",
    "noisy": "quarantine",
    "rare": "protect",
}


# ── result types ───────────────────────────────────────────────────────

@dataclass(frozen=True)
class DecisionResult:
    """Governance decision for one sample."""
    sample_id: int
    posterior: Dict[str, float]
    action: Action
    weight: float


# ── decision policy ────────────────────────────────────────────────────

class DecisionPolicy:
    """Risk-minimising Bayesian decision policy.

    Computes expected risk for each action given the posterior over latent
    states and selects the action with minimum risk.
    """

    def __init__(
        self,
        risk_matrix: Dict[Action, Dict[str, float]] | None = None,
        mode: str = "posterior_weight",
        quarantine_threshold: float = 0.0,
        boundary_weight: float = 0.5,
    ) -> None:
        """
        Args:
            risk_matrix: Custom risk matrix (defaults to RISK_MATRIX).
            mode: "action" for hard-decision, "posterior_weight" for soft.
            quarantine_threshold: Minimum P(noisy | E) required before a
                sample can be assigned to quarantine. A value of 0 preserves
                v1 behavior.
            boundary_weight: Posterior-weighted base weight for boundary
                samples.
        """
        if mode not in ("action", "posterior_weight"):
            raise ValueError(f"Unknown mode: {mode!r}")
        self.risk_matrix = risk_matrix if risk_matrix is not None else RISK_MATRIX
        self.mode = mode
        self.quarantine_threshold = quarantine_threshold
        self.state_base_weight = dict(STATE_BASE_WEIGHT)
        self.state_base_weight["boundary"] = boundary_weight

    def decide_all(
        self, posteriors: List[PosteriorResult]
    ) -> List[DecisionResult]:
        """Select governance action and weight for every sample.

        Args:
            posteriors: Per-sample posterior results from BayesianGovernor.

        Returns:
            List of DecisionResult, one per sample.
        """
        results: List[DecisionResult] = []
        for post in posteriors:
            if self.mode == "action":
                action, weight = self._hard_decision(post)
            else:
                action, weight = self._soft_decision(post)
            results.append(
                DecisionResult(
                    sample_id=post.sample_id,
                    posterior=post.probs,
                    action=action,
                    weight=weight,
                )
            )
        return results

    def _hard_decision(
        self, post: PosteriorResult
    ) -> Tuple[Action, float]:
        """Select the action that minimises expected risk.

        R(a | E) = Σ_z λ(a, z) × P(z | E)

        Returns:
            (best_action, corresponding_weight).
        """
        best_action: Action = "normal"
        best_risk = float("inf")
        for action in ACTIONS:
            if not self._action_allowed(action, post):
                continue
            risk = 0.0
            for state in LATENT_STATES:
                risk += self.risk_matrix[action][state] * post.probs[state]
            if risk < best_risk:
                best_risk = risk
                best_action = action
        return best_action, ACTION_WEIGHT[best_action]

    def _soft_decision(
        self, post: PosteriorResult
    ) -> Tuple[Action, float]:
        """Compute posterior-weighted combination of base weights.

        w_i = Σ_z P(z | E_i) × w_base(z)

        The action is set from the MAP state for logging purposes,
        but the weight is the soft continuous posterior-weighted value.

        Returns:
            (map_state, posterior_weighted_value).
        """
        weight = 0.0
        for state in LATENT_STATES:
            weight += self.state_base_weight[state] * post.probs[state]
        action = self._state_action(post)
        return action, float(weight)

    def _action_allowed(self, action: Action, post: PosteriorResult) -> bool:
        """Apply conservative quarantine gating."""
        if action != "quarantine":
            return True
        return post.noisy >= self.quarantine_threshold

    def _state_action(self, post: PosteriorResult) -> Action:
        """Map MAP state to a governance action with quarantine gating."""
        action = STATE_ACTION[post.map_state]
        if action == "quarantine" and not self._action_allowed(action, post):
            return "downweight"
        return action

    def get_weights(self, decisions: List[DecisionResult]) -> np.ndarray:
        """Extract per-sample weight array from decisions.

        Returns:
            [n_samples] float32 array of training weights.
        """
        return np.array([d.weight for d in decisions], dtype=np.float32)

    def get_actions(self, decisions: List[DecisionResult]) -> List[Action]:
        """Extract per-sample action list from decisions."""
        return [d.action for d in decisions]
