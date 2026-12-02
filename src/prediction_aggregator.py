"""Module 6: PredictionAggregator — aggregates frame-level scores to a video score."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import List

import numpy as np


@dataclass
class AggregatedPrediction:
    """Video-level deepfake score summary across valid face frames."""

    fake_probability: float
    frame_probabilities: List[float]
    score_std: float
    usable_frames: int
    confidence_margin: float   # |fake_probability - 0.5|, in [0, 0.5]

    def to_dict(self) -> dict:
        return asdict(self)


class PredictionAggregator:
    """Combines valid frame fake probabilities into a single video-level score."""

    def __init__(self, method: str = "mean") -> None:
        if method not in ("mean", "median", "trimmed_mean"):
            raise ValueError(f"Unsupported aggregation method: {method}")
        self.method = method

    def aggregate(self, frame_probs: List[float]) -> AggregatedPrediction:
        """Compute video-level P(FAKE) and dispersion metrics."""
        if not frame_probs:
            return AggregatedPrediction(
                fake_probability=0.5,
                frame_probabilities=[],
                score_std=0.0,
                usable_frames=0,
                confidence_margin=0.0,
            )

        arr = np.array(frame_probs, dtype=np.float64)
        if self.method == "median":
            score = float(np.median(arr))
        elif self.method == "trimmed_mean" and len(arr) >= 5:
            sorted_arr = np.sort(arr)
            score = float(np.mean(sorted_arr[1:-1]))
        else:
            score = float(np.mean(arr))

        std = float(np.std(arr))
        margin = abs(score - 0.5)
        return AggregatedPrediction(
            fake_probability=round(score, 6),
            frame_probabilities=[round(float(p), 6) for p in frame_probs],
            score_std=round(std, 6),
            usable_frames=len(frame_probs),
            confidence_margin=round(margin, 6),
        )
