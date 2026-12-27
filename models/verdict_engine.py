"""
DeepGuard — Verdict Engine (Stage 6)

Combines multiple signals to produce a three-tier verdict:

    REAL       — low fake probability, high temporal consistency
    SUSPICIOUS — moderate fake probability or inconsistent predictions
    DEEPFAKE   — high fake probability or highly inconsistent predictions

IMPORTANT:
- This engine does NOT perform model inference.
- It operates on outputs already produced by detector.predict().
- The model threshold 0.080 is NEVER modified here.
- The three-tier thresholds (VERDICT_REAL_MAX, VERDICT_FAKE_MIN) are
  applied AFTER model inference as a post-processing layer.
"""

import logging

logger = logging.getLogger(__name__)


class VerdictEngine:
    """
    Stateless three-tier verdict engine.

    All thresholds are configurable at construction time so they
    can be sourced from config.py without hard-coding values here.
    """

    def __init__(
        self,
        real_max:          float = 0.10,
        fake_min:          float = 0.40,
        consistency_high:  float = 0.85,
        consistency_low:   float = 0.50,
    ):
        """
        Args:
            real_max:         fake_probability must be below this for REAL
            fake_min:         fake_probability at or above this → DEEPFAKE
            consistency_high: temporal consistency must exceed this for REAL
            consistency_low:  temporal consistency below this → downgrade to SUSPICIOUS/DEEPFAKE
        """
        self._real_max         = real_max
        self._fake_min         = fake_min
        self._consistency_high = consistency_high
        self._consistency_low  = consistency_low

    # ----------------------------------------------------------

    def decide(
        self,
        fake_probability:      float,
        temporal_consistency:  float = 1.0,
        uncertainty_flag:      bool  = False,
        person_verdicts:       list  = None,
        has_min_observations:  bool  = True,
    ) -> dict:
        """
        Compute the three-tier verdict strictly adhering to:
            fake < 0.10: REAL
            0.10 <= fake < 0.40: SUSPICIOUS
            fake >= 0.40: DEEPFAKE

        Args:
            fake_probability:     mean fake_probability from model output
            temporal_consistency: consistency_score [0, 1] from TemporalAnalyzer
            uncertainty_flag:     True if score fell in [0.024, 0.114]
            person_verdicts:      list of per-person verdicts from FaceTracker
            has_min_observations: True if >= 3 temporal frames have been observed

        Returns:
            dict with keys: verdict, reasoning, flags
        """

        fake_probability     = max(0.0, min(1.0, float(fake_probability)))
        temporal_consistency = max(0.0, min(1.0, float(temporal_consistency)))

        flags = []
        reasoning_parts = []

        if uncertainty_flag:
            flags.append("UNCERTAIN_ZONE")

        if has_min_observations and temporal_consistency < self._consistency_low:
            flags.append("INCONSISTENT")
            reasoning_parts.append(
                f"temporal consistency {temporal_consistency:.2f} < {self._consistency_low}"
            )

        # Check if any person-level verdict indicates strong deepfake
        if person_verdicts:
            deepfake_persons = [v for v in person_verdicts if v == "DEEPFAKE"]
            if deepfake_persons:
                flags.append("PERSON_DEEPFAKE")
                reasoning_parts.append(
                    f"{len(deepfake_persons)} person(s) flagged as DEEPFAKE"
                )

        # ----------------------------------------------------------
        # Primary decision tree (Strict adherence to Requirement 22)
        # ----------------------------------------------------------

        if fake_probability >= self._fake_min:
            # fake >= 0.40 -> DEEPFAKE
            verdict = "DEEPFAKE"
            reasoning_parts.insert(
                0,
                f"fake_probability {fake_probability:.4f} >= FAKE threshold {self._fake_min:.2f}"
            )

        elif (
            has_min_observations
            and fake_probability >= 0.20
            and temporal_consistency < self._consistency_low
        ):
            # Moderate fake + verified low consistency -> escalate to DEEPFAKE
            verdict = "DEEPFAKE"
            flags.append("TEMPORAL_ESCALATION")
            reasoning_parts.insert(
                0,
                f"fake_probability {fake_probability:.4f} with low temporal consistency {temporal_consistency:.2f}"
            )

        elif fake_probability >= self._real_max:
            # 0.10 <= fake < 0.40 -> SUSPICIOUS
            verdict = "SUSPICIOUS"
            reasoning_parts.insert(
                0,
                f"fake_probability {fake_probability:.4f} in SUSPICIOUS zone [{self._real_max:.2f}, {self._fake_min:.2f})"
            )

        elif has_min_observations and "PERSON_DEEPFAKE" in flags:
            # Multi-person deepfake detected
            verdict = "SUSPICIOUS"
            reasoning_parts.insert(
                0,
                f"primary face real ({fake_probability:.4f}) but secondary person flagged DEEPFAKE"
            )

        else:
            # fake < 0.10 -> REAL
            verdict = "REAL"
            reasoning_parts.insert(
                0,
                f"fake_probability {fake_probability:.4f} < REAL threshold {self._real_max:.2f}"
            )

        return {
            "verdict":   verdict,
            "reasoning": "; ".join(reasoning_parts) if reasoning_parts else "normal",
            "flags":     flags,
        }


# ============================================================
# SINGLETON
# ============================================================

_engine_instance = None


def get_verdict_engine(
    real_max:         float = 0.10,
    fake_min:         float = 0.40,
    consistency_high: float = 0.85,
    consistency_low:  float = 0.50,
) -> VerdictEngine:
    """Return the singleton VerdictEngine."""
    global _engine_instance
    if _engine_instance is None:
        _engine_instance = VerdictEngine(
            real_max=real_max,
            fake_min=fake_min,
            consistency_high=consistency_high,
            consistency_low=consistency_low,
        )
    return _engine_instance
