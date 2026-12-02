"""Module 8: ResultReporter — structures intermediate & final outputs for UI/export."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Dict

from src.face_processor import ProcessedFaces
from src.prediction_aggregator import AggregatedPrediction
from src.quality_analyzer import VideoQualityReport
from src.reliability_gate import GateDecision
from src.video_input import VideoMetadata


@dataclass
class AnalysisReport:
    """Complete analysis output for one processed video."""

    video: VideoMetadata
    sampled_frames: int
    usable_faces: int
    skipped_frames: int
    quality: VideoQualityReport
    prediction: AggregatedPrediction
    gate: GateDecision

    def to_dict(self) -> Dict:
        return {
            "video": self.video.to_dict(),
            "sampled_frames": self.sampled_frames,
            "usable_faces": self.usable_faces,
            "skipped_frames": self.skipped_frames,
            "quality": self.quality.to_dict(),
            "prediction": self.prediction.to_dict(),
            "gate": self.gate.to_dict(),
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


class ResultReporter:
    """Builds structured AnalysisReport objects from pipeline stage outputs."""

    @staticmethod
    def build(
        video_meta: VideoMetadata,
        processed_faces: ProcessedFaces,
        quality_report: VideoQualityReport,
        prediction: AggregatedPrediction,
        decision: GateDecision,
    ) -> AnalysisReport:
        return AnalysisReport(
            video=video_meta,
            sampled_frames=processed_faces.sampled_count,
            usable_faces=processed_faces.usable_count,
            skipped_frames=processed_faces.skipped_count,
            quality=quality_report,
            prediction=prediction,
            gate=decision,
        )
