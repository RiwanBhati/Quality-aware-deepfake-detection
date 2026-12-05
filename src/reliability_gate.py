"""Module 7: ReliabilityGate — selective prediction policies (3-way comparison)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import List, Literal, Optional, Sequence

import numpy as np

from src.prediction_aggregator import AggregatedPrediction
from src.quality_analyzer import VideoQualityReport

PolicyName = Literal[
    "no_abstention",
    "confidence_only",
    "quality_plus_confidence",
    "quality_plus_confidence_learned",
]
OutcomeLabel = Literal["REAL", "FAKE", "INSUFFICIENT EVIDENCE"]


@dataclass
class LearnedGateParams:
    """Standardized logistic regression parameters predicting P(correct | features)."""

    feature_names: List[str]
    mean: List[float]
    scale: List[float]
    coef: List[float]
    intercept: float
    threshold: float

    def predict_reliability(
        self, prediction: AggregatedPrediction, quality: VideoQualityReport
    ) -> float:
        x = np.array(
            [
                float(prediction.confidence_margin),
                float(prediction.score_std),
                math.log1p(float(quality.face_size_px)),
                math.log1p(float(quality.laplacian_var)),
                abs(float(quality.brightness_mean) - 125.0) / 125.0,
                float(quality.blockiness),
                float(quality.quality_score),
            ],
            dtype=np.float64,
        )
        mean_arr = np.array(self.mean, dtype=np.float64)
        scale_arr = np.where(np.array(self.scale, dtype=np.float64) == 0, 1.0, np.array(self.scale, dtype=np.float64))
        z = (x - mean_arr) / scale_arr
        logit = float(np.dot(np.array(self.coef, dtype=np.float64), z) + self.intercept)
        return float(1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, logit)))))


@dataclass
class GateConfig:
    """Thresholds controlling abstention (calibrated on the validation split)."""

    decision_boundary: float = 0.50
    confidence_margin: float = 0.15
    min_usable_frames: int = 3
    min_quality_score: float = 0.45
    min_face_size_px: float = 45.0
    min_laplacian_var: float = 35.0
    min_brightness: float = 35.0
    max_brightness: float = 225.0
    max_blockiness: float = 0.45


@dataclass
class GateDecision:
    """Final 3-way system decision along with abstention reasons and policy name."""

    decision: OutcomeLabel
    raw_binary_label: Literal["REAL", "FAKE"]
    abstained: bool
    policy: PolicyName
    reasons: List[str]
    explanation: str

    def to_dict(self) -> dict:
        return asdict(self)


class ReliabilityGate:
    """Applies no-abstention, confidence-only, rule-based, or learned selective policy."""

    def __init__(
        self,
        config: GateConfig | None = None,
        learned_params: Optional[LearnedGateParams] = None,
    ) -> None:
        self.config = config or GateConfig()
        self.learned_params = learned_params

    @classmethod
    def load_learned_params(cls, tuned_json_path: str | Path) -> Optional[LearnedGateParams]:
        path = Path(tuned_json_path)
        if not path.exists():
            return None
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        lg = data.get("learned_gate_params")
        if not lg:
            return None
        return LearnedGateParams(
            feature_names=lg["feature_names"],
            mean=lg["mean"],
            scale=lg["scale"],
            coef=lg["coef"],
            intercept=float(lg["intercept"]),
            threshold=float(lg["threshold"]),
        )

    def decide(
        self,
        prediction: AggregatedPrediction,
        quality: VideoQualityReport,
        policy: PolicyName = "quality_plus_confidence",
    ) -> GateDecision:
        """Return REAL, FAKE, or INSUFFICIENT EVIDENCE according to the chosen policy."""
        prob = prediction.fake_probability
        raw_label: Literal["REAL", "FAKE"] = (
            "FAKE" if prob >= self.config.decision_boundary else "REAL"
        )
        reasons: List[str] = []

        # No usable faces at all -> cannot run detector meaningfully
        if prediction.usable_frames == 0:
            if policy == "no_abstention":
                return GateDecision(
                    decision=raw_label,
                    raw_binary_label=raw_label,
                    abstained=False,
                    policy=policy,
                    reasons=["No faces detected; defaulted to 0.5 fallback."],
                    explanation="No usable faces detected (forced binary baseline).",
                )
            return GateDecision(
                decision="INSUFFICIENT EVIDENCE",
                raw_binary_label=raw_label,
                abstained=True,
                policy=policy,
                reasons=["No usable faces detected in sampled frames."],
                explanation="Abstained because no usable face regions were detected.",
            )

        if policy == "no_abstention":
            return GateDecision(
                decision=raw_label,
                raw_binary_label=raw_label,
                abstained=False,
                policy=policy,
                reasons=[],
                explanation=(
                    f"No-abstention baseline accepted {raw_label} "
                    f"(fake probability = {prob:.2f})."
                ),
            )

        if policy == "quality_plus_confidence_learned":
            if self.learned_params is None:
                raise RuntimeError(
                    "Learned gate parameters not loaded. Run scripts/tune_and_evaluate.py first."
                )
            if quality.usable_faces < self.config.min_usable_frames:
                reasons.append(
                    f"Too few usable face frames ({quality.usable_faces} < {self.config.min_usable_frames})"
                )
            p_rel = self.learned_params.predict_reliability(prediction, quality)
            if p_rel < self.learned_params.threshold:
                reasons.append(
                    f"Predicted reliability too low (P(correct)={p_rel:.3f} < {self.learned_params.threshold:.4f})"
                )
            if reasons:
                return GateDecision(
                    decision="INSUFFICIENT EVIDENCE",
                    raw_binary_label=raw_label,
                    abstained=True,
                    policy=policy,
                    reasons=reasons,
                    explanation=(
                        f"The detector leaned {raw_label} (P(FAKE)={prob:.3f}), "
                        f"but the Calibrated Logistic Gate abstained: {'; '.join(reasons)}."
                    ),
                )
            return GateDecision(
                decision=raw_label,
                raw_binary_label=raw_label,
                abstained=False,
                policy=policy,
                reasons=[],
                explanation=(
                    f"Calibrated Logistic Gate accepted {raw_label} (P(FAKE)={prob:.3f}, "
                    f"P(correct)={p_rel:.3f} >= {self.learned_params.threshold:.4f})."
                ),
            )

        # Confidence check: |p - 0.5| < confidence_margin
        if prediction.confidence_margin < self.config.confidence_margin:
            reasons.append(
                f"Low classifier confidence (P(FAKE)={prob:.3f}, "
                f"margin={prediction.confidence_margin:.3f} < {self.config.confidence_margin:.2f})"
            )

        if policy == "quality_plus_confidence":
            if quality.usable_faces < self.config.min_usable_frames:
                reasons.append(
                    f"Too few usable face frames ({quality.usable_faces} < {self.config.min_usable_frames})"
                )
            if quality.quality_score < self.config.min_quality_score:
                reasons.append(
                    f"Overall visual quality too low ({quality.quality_score:.3f} < {self.config.min_quality_score:.2f})"
                )
            if quality.face_size_px < self.config.min_face_size_px:
                reasons.append(
                    f"Face resolution too small ({quality.face_size_px:.0f}px < {self.config.min_face_size_px:.0f}px)"
                )
            if quality.laplacian_var < self.config.min_laplacian_var:
                reasons.append(
                    f"Excessive blur (Laplacian var={quality.laplacian_var:.1f} < {self.config.min_laplacian_var:.1f})"
                )
            if quality.brightness_mean < self.config.min_brightness:
                reasons.append(
                    f"Too dark (brightness={quality.brightness_mean:.1f} < {self.config.min_brightness:.1f})"
                )
            elif quality.brightness_mean > self.config.max_brightness:
                reasons.append(
                    f"Overexposed (brightness={quality.brightness_mean:.1f} > {self.config.max_brightness:.1f})"
                )
            if quality.blockiness > self.config.max_blockiness:
                reasons.append(
                    f"Severe compression blocking (blockiness={quality.blockiness:.2f} > {self.config.max_blockiness:.2f})"
                )

        if reasons:
            return GateDecision(
                decision="INSUFFICIENT EVIDENCE",
                raw_binary_label=raw_label,
                abstained=True,
                policy=policy,
                reasons=reasons,
                explanation=(
                    f"The detector leaned {raw_label} (P(FAKE)={prob:.2f}), "
                    f"but the system abstained due to: {'; '.join(reasons)}."
                ),
            )

        return GateDecision(
            decision=raw_label,
            raw_binary_label=raw_label,
            abstained=False,
            policy=policy,
            reasons=[],
            explanation=(
                f"Accepted {raw_label} (P(FAKE)={prob:.2f}, "
                f"visual quality={quality.quality_level} [{quality.quality_score:.2f}])."
            ),
        )
