"""
DeepGuard — Risk Assessor (Stage 8)

Computes a composite risk score from multiple detection signals
and maps it to a four-level risk rating:

    LOW      risk_score < 0.20
    MEDIUM   0.20 <= risk_score < 0.45
    HIGH     0.45 <= risk_score < 0.70
    CRITICAL risk_score >= 0.70

IMPORTANT:
- This class does NOT perform model inference.
- It only consumes outputs from detector.predict() and other analyzers.
- The model threshold 0.080 is never touched here.
"""

import logging

logger = logging.getLogger(__name__)


class RiskAssessor:
    """
    Stateless risk score calculator.

    risk_score = (
        fake_probability          * w_fake
      + (1 - temporal_consistency) * w_temporal
      + uncertainty_penalty        * w_uncertainty
      + multi_face_inconsistency   * w_multiface
    )
    """

    LEVEL_LOW      = "LOW"
    LEVEL_MEDIUM   = "MEDIUM"
    LEVEL_HIGH     = "HIGH"
    LEVEL_CRITICAL = "CRITICAL"

    def __init__(
        self,
        w_fake:        float = 0.50,
        w_temporal:    float = 0.25,
        w_uncertainty: float = 0.15,
        w_multiface:   float = 0.10,
        low_threshold:     float = 0.20,
        medium_threshold:  float = 0.45,
        high_threshold:    float = 0.70,
    ):
        self._w_fake        = w_fake
        self._w_temporal    = w_temporal
        self._w_uncertainty = w_uncertainty
        self._w_multiface   = w_multiface

        self._low_th    = low_threshold
        self._med_th    = medium_threshold
        self._high_th   = high_threshold

    # ----------------------------------------------------------

    def assess(
        self,
        fake_probability:      float,
        temporal_consistency:  float = 1.0,
        uncertainty_flag:      bool  = False,
        person_verdicts:       list  = None,
        has_min_observations:  bool  = True,
    ) -> dict:
        """
        Compute risk score and level strictly adhering to:
            Risk = 0.50*FakeProb + 0.25*(1-Consistency) + 0.15*Uncertainty + 0.10*MultiFace

        Risk levels:
            < 0.20: LOW
            0.20 <= risk < 0.45: MEDIUM
            0.45 <= risk < 0.70: HIGH
            >= 0.70: CRITICAL
        """

        fake_probability     = max(0.0, min(1.0, float(fake_probability)))
        
        # Temporal consistency defaults to 1.0 (unpenalized) before 3 observations
        if not has_min_observations:
            temporal_consistency = 1.0
        else:
            temporal_consistency = max(0.0, min(1.0, float(temporal_consistency)))

        # --------------------------------------------------------
        # Uncertainty component [0, 1]
        # --------------------------------------------------------
        uncertainty_val = 1.0 if uncertainty_flag else 0.0

        # --------------------------------------------------------
        # Multi-face inconsistency [0, 1]
        # Measures disagreement across detected persons.
        # --------------------------------------------------------
        multi_face_inconsistency = 0.0

        if person_verdicts and len(person_verdicts) > 1:
            has_threat = any(v in ("DEEPFAKE", "SUSPICIOUS") for v in person_verdicts)
            has_real   = any(v == "REAL" for v in person_verdicts)
            if has_threat and has_real:
                multi_face_inconsistency = 1.0
            elif has_threat:
                multi_face_inconsistency = sum(1 for v in person_verdicts if v == "DEEPFAKE") / len(person_verdicts)
            else:
                multi_face_inconsistency = 0.0

        # --------------------------------------------------------
        # Composite score (Exact formula matching Requirement 23)
        # --------------------------------------------------------
        raw_score = (
            fake_probability             * self._w_fake
            + (1.0 - temporal_consistency) * self._w_temporal
            + uncertainty_val            * self._w_uncertainty
            + multi_face_inconsistency   * self._w_multiface
        )

        risk_score = max(0.0, min(1.0, raw_score))

        # --------------------------------------------------------
        # Level mapping (Strict adherence to Requirement 24)
        # --------------------------------------------------------
        if risk_score >= self._high_th:
            risk_level = self.LEVEL_CRITICAL
        elif risk_score >= self._med_th:
            risk_level = self.LEVEL_HIGH
        elif risk_score >= self._low_th:
            risk_level = self.LEVEL_MEDIUM
        else:
            risk_level = self.LEVEL_LOW

        return {
            "risk_score": round(risk_score, 4),
            "risk_level": risk_level,
            "components": {
                "fake_contribution":        round(fake_probability * self._w_fake, 4),
                "temporal_contribution":    round((1.0 - temporal_consistency) * self._w_temporal, 4),
                "uncertainty_contribution": round(uncertainty_val * self._w_uncertainty, 4),
                "multiface_contribution":   round(multi_face_inconsistency * self._w_multiface, 4),
            }
        }

    # ----------------------------------------------------------

    @staticmethod
    def level_priority(level: str) -> int:
        """Return numeric priority for comparison (higher = more severe)."""
        return {
            "LOW":      0,
            "MEDIUM":   1,
            "HIGH":     2,
            "CRITICAL": 3,
        }.get(level, 0)


# ============================================================
# SINGLETON
# ============================================================

_assessor_instance = None


def get_risk_assessor(
    w_fake:           float = 0.50,
    w_temporal:       float = 0.25,
    w_uncertainty:    float = 0.15,
    w_multiface:      float = 0.10,
    low_threshold:    float = 0.20,
    medium_threshold: float = 0.45,
    high_threshold:   float = 0.70,
) -> RiskAssessor:
    """Return the singleton RiskAssessor."""
    global _assessor_instance
    if _assessor_instance is None:
        _assessor_instance = RiskAssessor(
            w_fake=w_fake,
            w_temporal=w_temporal,
            w_uncertainty=w_uncertainty,
            w_multiface=w_multiface,
            low_threshold=low_threshold,
            medium_threshold=medium_threshold,
            high_threshold=high_threshold,
        )
    return _assessor_instance
