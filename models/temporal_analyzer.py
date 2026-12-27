"""
DeepGuard — Temporal Consistency Analyzer (Stage 4)

Tracks prediction history over a rolling window to compute:
  - consistency_score : fraction of frames with stable label
  - probability_variance : variance of fake_probability over the window
  - flip_rate : fraction of consecutive transitions that changed label

High variance + low consistency → SUSPICIOUS signal.

IMPORTANT:
- This class does NOT perform model inference.
- It only analyses results already produced by detector.predict().
- The validated Advanced model and threshold 0.080 are never touched here.
"""

import logging
from collections import deque

logger = logging.getLogger(__name__)


class TemporalAnalyzer:
    """
    Rolling-window temporal consistency tracker for a single face stream.

    One instance per tracked person or per video stream.
    """

    def __init__(
        self,
        window_size: int = 5,
        min_observations: int = 3
    ):
        """
        Args:
            window_size:      number of recent frames to analyse (default 5)
            min_observations: minimum observations required before penalizing (default 3)
        """
        self._window_size = max(2, window_size)
        self._min_observations = min(max(1, min_observations), self._window_size)
        self._labels       = deque(maxlen=self._window_size)
        self._fake_probs   = deque(maxlen=self._window_size)

    # ----------------------------------------------------------

    def update(self, label: str, fake_probability: float):
        """
        Record one new prediction.

        Args:
            label:            "REAL" | "FAKE" | other
            fake_probability: float [0, 1]
        """
        self._labels.append(str(label).upper())
        self._fake_probs.append(float(fake_probability))

    # ----------------------------------------------------------

    @property
    def sample_count(self) -> int:
        return len(self._labels)

    # ----------------------------------------------------------

    @property
    def has_min_observations(self) -> bool:
        return len(self._labels) >= self._min_observations

    # ----------------------------------------------------------

    @property
    def consistency_score(self) -> float:
        """
        Fraction of consecutive label transitions that did NOT change.
        Before minimum observations (3), returns 1.0 (unpenalized).

        Returns:
            float [0, 1] — 1.0 = perfectly consistent, 0.0 = flips every frame
        """
        labels = list(self._labels)
        n = len(labels)

        if n < self._min_observations:
            return 1.0   # not enough data → unpenalized consistency

        transitions = n - 1
        stable      = sum(
            1 for i in range(transitions)
            if labels[i] == labels[i + 1]
        )

        return stable / transitions

    # ----------------------------------------------------------

    @property
    def flip_rate(self) -> float:
        """
        Fraction of consecutive transitions that changed label.
        Complement of consistency_score.
        """
        return 1.0 - self.consistency_score

    # ----------------------------------------------------------

    @property
    def probability_variance(self) -> float:
        """
        Variance of fake_probability over the rolling window.
        High variance indicates unstable model output.
        """
        probs = list(self._fake_probs)
        n = len(probs)

        if n < 2:
            return 0.0

        mean = sum(probs) / n
        return sum((p - mean) ** 2 for p in probs) / n

    # ----------------------------------------------------------

    @property
    def mean_fake_probability(self) -> float:
        probs = list(self._fake_probs)
        if not probs:
            return 0.0
        return sum(probs) / len(probs)

    # ----------------------------------------------------------

    def to_dict(self) -> dict:
        """Return all temporal metrics as a serialisable dict."""
        return {
            "sample_count":          self.sample_count,
            "consistency_score":     round(self.consistency_score, 4),
            "flip_rate":             round(self.flip_rate, 4),
            "probability_variance":  round(self.probability_variance, 4),
            "mean_fake_probability": round(self.mean_fake_probability, 4),
            "has_min_observations":  self.has_min_observations,
            "min_observations":      self._min_observations,
        }

    # ----------------------------------------------------------

    def reset(self):
        """Clear history."""
        self._labels.clear()
        self._fake_probs.clear()


# ============================================================
# MODULE-LEVEL REGISTRY
# ============================================================
#
# One TemporalAnalyzer per tracked person (keyed by person_id).
#

_analyzers: dict = {}
_scoped_analyzers: dict = {}


def get_temporal_analyzer(
    person_id: int,
    window_size: int = 5,
    min_observations: int = 3,
    scope: str = None,
) -> TemporalAnalyzer:
    """
    Get or create a TemporalAnalyzer for a given person_id (optionally scoped).
    """
    global _analyzers, _scoped_analyzers
    if scope is None:
        if person_id not in _analyzers:
            _analyzers[person_id] = TemporalAnalyzer(
                window_size=window_size,
                min_observations=min_observations
            )
        return _analyzers[person_id]

    bucket = _scoped_analyzers.setdefault(scope, {})
    if person_id not in bucket:
        bucket[person_id] = TemporalAnalyzer(
            window_size=window_size,
            min_observations=min_observations
        )
    return bucket[person_id]


def reset_all_analyzers(scope: str = None):
    """Clear temporal analyzers (default clears webcam registry + scoped registries)."""
    global _analyzers, _scoped_analyzers
    if scope is None:
        _analyzers.clear()
        _scoped_analyzers.clear()
        logger.info("TemporalAnalyzer registry cleared.")
    else:
        _scoped_analyzers.pop(scope, None)
        logger.info("TemporalAnalyzer scope '%s' cleared.", scope)

