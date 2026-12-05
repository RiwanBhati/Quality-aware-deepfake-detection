"""End-to-end QAD-SD inference pipeline connecting all 8 modular stages."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import yaml

from src.deepfake_detector import DeepfakeDetector
from src.face_processor import FaceProcessor
from src.frame_sampler import FrameSampler
from src.prediction_aggregator import PredictionAggregator
from src.quality_analyzer import QualityAnalyzer
from src.reliability_gate import GateConfig, PolicyName, ReliabilityGate
from src.result_reporter import AnalysisReport, ResultReporter
from src.video_input import VideoInput


class QADSDPipeline:
    """Coordinates VideoInput -> FrameSampler -> FaceProcessor -> QualityAnalyzer
    -> DeepfakeDetector -> PredictionAggregator -> ReliabilityGate -> ResultReporter.
    """

    def __init__(
        self,
        config_path: str | Path = "configs/config.yaml",
        device: Optional[str] = None,
    ) -> None:
        cfg_file = Path(config_path)
        if not cfg_file.is_absolute():
            cfg_file = Path(__file__).resolve().parent.parent / cfg_file
        with open(cfg_file, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        project_root = Path(__file__).resolve().parent.parent
        weights_path = Path(self.cfg["paths"]["weights_path"])
        if not weights_path.is_absolute():
            weights_path = project_root / weights_path

        self.video_input = VideoInput(self.cfg["sampling"]["supported_extensions"])
        self.frame_sampler = FrameSampler(self.cfg["sampling"]["frames_per_video"])
        self.face_processor = FaceProcessor(
            margin=self.cfg["face_detection"]["margin"],
            input_size=self.cfg["face_detection"]["input_size"],
            min_prob=self.cfg["face_detection"]["min_prob"],
            device=device,
        )
        self.quality_analyzer = QualityAnalyzer(
            face_size_ref_px=self.cfg["quality"]["face_size_ref_px"],
            laplacian_ref=self.cfg["quality"]["laplacian_ref"],
            brightness_ideal_low=self.cfg["quality"]["brightness_ideal_low"],
            brightness_ideal_high=self.cfg["quality"]["brightness_ideal_high"],
            blockiness_ref=self.cfg["quality"]["blockiness_ref"],
        )
        self.detector = DeepfakeDetector(
            weights_path=weights_path,
            mean=self.cfg["detector"]["mean"],
            std=self.cfg["detector"]["std"],
            batch_size=self.cfg["detector"]["batch_size"],
            device=device,
        )
        self.aggregator = PredictionAggregator(method="mean")

        gate_cfg = self.cfg["gate"]
        tuned_json = project_root / self.cfg["paths"]["results_dir"] / "tuned_gate.json"
        learned_params = ReliabilityGate.load_learned_params(tuned_json)
        self.gate = ReliabilityGate(
            GateConfig(
                decision_boundary=gate_cfg["decision_boundary"],
                confidence_margin=gate_cfg["confidence_margin"],
                min_usable_frames=self.cfg["face_detection"]["min_usable_frames"],
                min_quality_score=gate_cfg["min_quality_score"],
                min_face_size_px=gate_cfg["min_face_size_px"],
                min_laplacian_var=gate_cfg["min_laplacian_var"],
                min_brightness=gate_cfg["min_brightness"],
                max_brightness=gate_cfg["max_brightness"],
                max_blockiness=gate_cfg["max_blockiness"],
            ),
            learned_params=learned_params,
        )

    def analyze_video(
        self,
        video_path: str | Path,
        policy: PolicyName = "quality_plus_confidence",
    ) -> AnalysisReport:
        """Run all 8 stages on a single video file and return an AnalysisReport."""
        meta = self.video_input.validate_and_load(video_path)
        sampled = self.frame_sampler.sample(meta.path)
        faces = self.face_processor.process_frames(sampled.frames_rgb, sampled.frame_indices)
        quality = self.quality_analyzer.analyze_video(faces.items)
        frame_probs = self.detector.predict_frames(faces.items)
        agg = self.aggregator.aggregate(frame_probs)
        decision = self.gate.decide(agg, quality, policy=policy)
        return ResultReporter.build(meta, faces, quality, agg, decision)
