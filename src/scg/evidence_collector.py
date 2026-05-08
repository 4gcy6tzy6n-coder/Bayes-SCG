"""
Evidence collector for Bayes-SCG: gathers multi-dimensional evidence
(conflict, loss, stability) per training sample during warmup.
"""

from dataclasses import dataclass
from typing import Dict, List

import numpy as np


@dataclass(frozen=True)
class EvidenceVector:
    """Per-sample evidence for Bayesian posterior inference.

    All values are normalized to [0, 1].
    """
    conflict: float
    loss: float
    stability: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "conflict": self.conflict,
            "loss": self.loss,
            "stability": self.stability,
        }

    def to_array(self) -> np.ndarray:
        return np.array(
            [self.conflict, self.loss, self.stability], dtype=np.float32
        )


class EvidenceCollector:
    """Accumulates per-sample loss and prediction correctness across warmup epochs.

    After warmup, combines with pre-computed conflict scores to produce
    full evidence vectors for Bayesian inference.
    """

    def __init__(self, n_samples: int, warmup_epochs: int) -> None:
        if warmup_epochs < 1:
            raise ValueError("warmup_epochs must be >= 1")
        self.n_samples = n_samples
        self.warmup_epochs = warmup_epochs
        # [n_samples, warmup_epochs]
        self.loss_history: np.ndarray = np.full(
            (n_samples, warmup_epochs), np.nan, dtype=np.float32
        )
        self.correct_history: np.ndarray = np.full(
            (n_samples, warmup_epochs), False, dtype=bool
        )
        self._current_epoch: int = 0
        self._epoch_loss: np.ndarray = np.full(n_samples, np.nan, dtype=np.float32)
        self._epoch_correct: np.ndarray = np.full(n_samples, False, dtype=bool)

    # ── per-batch recording within one epoch ──────────────────────────

    def record_batch(
        self,
        per_sample_loss: np.ndarray,
        per_sample_correct: np.ndarray,
        sample_indices: np.ndarray,
    ) -> None:
        """Record per-sample loss and correctness for one batch.

        Args:
            per_sample_loss: [batch_size] float32 cross-entropy per sample.
            per_sample_correct: [batch_size] bool (pred == label).
            sample_indices: [batch_size] int64 — original positions in the
                training subset (0 .. n_samples-1).
        """
        if self._current_epoch >= self.warmup_epochs:
            raise RuntimeError(
                f"Warmup already complete ({self.warmup_epochs} epochs)"
            )
        self._epoch_loss[sample_indices] = per_sample_loss
        self._epoch_correct[sample_indices] = per_sample_correct

    def finish_epoch(self) -> None:
        """Store accumulated epoch data and advance to the next epoch."""
        if np.any(np.isnan(self._epoch_loss)):
            n_missing = int(np.isnan(self._epoch_loss).sum())
            raise RuntimeError(
                f"{n_missing} samples not covered in epoch {self._current_epoch}"
            )
        self.loss_history[:, self._current_epoch] = self._epoch_loss
        self.correct_history[:, self._current_epoch] = self._epoch_correct
        self._current_epoch += 1
        # Reset accumulators for the next epoch.
        self._epoch_loss = np.full(self.n_samples, np.nan, dtype=np.float32)
        self._epoch_correct = np.full(self.n_samples, False, dtype=bool)

    # ── evidence computation ──────────────────────────────────────────

    def compute_evidence(
        self, conflict_scores: np.ndarray
    ) -> List[EvidenceVector]:
        """Compute full evidence vectors from warmup history + conflict scores.

        Args:
            conflict_scores: [n_samples] pre-computed kNN conflict scores.

        Returns:
            List of EvidenceVector, one per sample.
        """
        if self._current_epoch < self.warmup_epochs:
            raise RuntimeError(
                f"Only {self._current_epoch}/{self.warmup_epochs} "
                "warmup epochs recorded — call finish_epoch() first"
            )

        # Average per-sample loss across warmup epochs.
        with np.errstate(all="ignore"):
            avg_loss = np.nanmean(self.loss_history, axis=1)
            avg_loss = np.nan_to_num(avg_loss, nan=0.0)

        # Min-max normalise loss to [0, 1] across the training set.
        loss_min, loss_max = float(avg_loss.min()), float(avg_loss.max())
        if loss_max > loss_min:
            loss_norm = (avg_loss - loss_min) / (loss_max - loss_min)
        else:
            loss_norm = np.zeros_like(avg_loss, dtype=np.float32)

        # Stability = fraction of warmup epochs where prediction was correct.
        stability = np.nanmean(self.correct_history.astype(np.float32), axis=1)
        stability = np.nan_to_num(stability, nan=0.0).astype(np.float32)

        evidence: List[EvidenceVector] = []
        for i in range(self.n_samples):
            evidence.append(
                EvidenceVector(
                    conflict=float(conflict_scores[i]),
                    loss=float(loss_norm[i]),
                    stability=float(stability[i]),
                )
            )
        return evidence

    @property
    def current_epoch(self) -> int:
        return self._current_epoch
