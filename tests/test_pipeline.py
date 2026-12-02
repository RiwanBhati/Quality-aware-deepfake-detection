"""Lightweight unit tests verifying all QAD-SD modules and selective gate logic."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.face_processor import FaceCropItem
from src.prediction_aggregator import PredictionAggregator
from src.quality_analyzer import QualityAnalyzer
from src.reliability_gate import GateConfig, ReliabilityGate


class TestQADSDModules(unittest.TestCase):
    def test_quality_analyzer_detects_blur_and_darkness(self) -> None:
        qa = QualityAnalyzer()
        rng = np.random.default_rng(0)
        sharp = rng.integers(80, 200, size=(256, 256, 3), dtype=np.uint8)
        dark_flat = np.full((256, 256, 3), 15, dtype=np.uint8)

        sharp_item = FaceCropItem(0, (0, 0, 140, 140), 140, 140, 0.99, sharp[:140, :140], sharp)
        dark_item = FaceCropItem(1, (0, 0, 30, 30), 30, 30, 0.99, dark_flat[:30, :30], dark_flat)

        q_sharp = qa.analyze_frame(sharp_item)
        q_dark = qa.analyze_frame(dark_item)
        self.assertGreater(q_sharp.quality_score, q_dark.quality_score)
        self.assertGreater(q_sharp.laplacian_var, q_dark.laplacian_var)

    def test_aggregator_and_three_policies(self) -> None:
        agg = PredictionAggregator("mean")
        # High fake probability (0.92), just like the proposal's illustrative example
        pred = agg.aggregate([0.90, 0.92, 0.94, 0.92])
        self.assertAlmostEqual(pred.fake_probability, 0.92, places=3)

        qa = QualityAnalyzer()
        dark_flat = np.full((256, 256, 3), 20, dtype=np.uint8)
        low_item = FaceCropItem(0, (0, 0, 32, 32), 32, 32, 0.99, dark_flat[:32, :32], dark_flat)
        q_report = qa.analyze_video([low_item] * 4)

        gate = ReliabilityGate(GateConfig())
        d_none = gate.decide(pred, q_report, policy="no_abstention")
        d_conf = gate.decide(pred, q_report, policy="confidence_only")
        d_qual = gate.decide(pred, q_report, policy="quality_plus_confidence")

        self.assertEqual(d_none.decision, "FAKE")
        self.assertEqual(d_conf.decision, "FAKE")  # Overconfident error not caught by confidence-only
        self.assertEqual(d_qual.decision, "INSUFFICIENT EVIDENCE")  # Caught by quality+confidence


if __name__ == "__main__":
    unittest.main()
