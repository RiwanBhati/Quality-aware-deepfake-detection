"""Quality-Aware Deepfake Detection (QAD-SD) modular package."""

from src.video_input import VideoInput, VideoMetadata
from src.frame_sampler import FrameSampler, SampledFrames
from src.face_processor import FaceProcessor, ProcessedFaces
from src.quality_analyzer import QualityAnalyzer, FrameQuality, VideoQualityReport
from src.deepfake_detector import DeepfakeDetector
from src.prediction_aggregator import PredictionAggregator, AggregatedPrediction
from src.reliability_gate import ReliabilityGate, GateDecision
from src.result_reporter import ResultReporter, AnalysisReport

__all__ = [
    "VideoInput",
    "VideoMetadata",
    "FrameSampler",
    "SampledFrames",
    "FaceProcessor",
    "ProcessedFaces",
    "QualityAnalyzer",
    "FrameQuality",
    "VideoQualityReport",
    "DeepfakeDetector",
    "PredictionAggregator",
    "AggregatedPrediction",
    "ReliabilityGate",
    "GateDecision",
    "ResultReporter",
    "AnalysisReport",
]
