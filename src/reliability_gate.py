"""Module 7: ReliabilityGate — selective prediction policies (3-way comparison)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import List, Literal

from src.prediction_aggregator import AggregatedPrediction
from src.quality_analyzer import VideoQualityReport

PolicyName = Literal["no_abstention", "confidence_only", "quality_plus_confidence"]
OutcomeLabel = Literal["REAL", "FAKE", "INSUFFICIENT EVIDENCE"]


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
    """Applies no-abstention, confidence-only, or quality+confidence selective policy."""

    def __init__(self, config: GateConfig | None = None) -> None:
        self.config = config or GateConfig()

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
