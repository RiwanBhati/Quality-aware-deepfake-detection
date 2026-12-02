"""Module 1: VideoInput — validates uploaded/input videos and reads metadata."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import cv2

DEFAULT_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm")


@dataclass
class VideoMetadata:
    """Basic structural metadata extracted from an input video file."""

    path: str
    filename: str
    fps: float
    frame_count: int
    width: int
    height: int
    duration_sec: float

    def to_dict(self) -> dict:
        return asdict(self)


class VideoInput:
    """Validates a video file and extracts OpenCV container metadata."""

    def __init__(self, supported_extensions: Iterable[str] = DEFAULT_EXTENSIONS) -> None:
        self.supported_extensions = {ext.lower() for ext in supported_extensions}

    def validate_and_load(self, video_path: str | Path) -> VideoMetadata:
        """Check file existence, extension, and readability; return VideoMetadata."""
        path = Path(video_path)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Video file not found: {path}")

        if path.suffix.lower() not in self.supported_extensions:
            raise ValueError(
                f"Unsupported video format '{path.suffix}'. "
                f"Supported: {sorted(self.supported_extensions)}"
            )

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"OpenCV could not open video: {path}")

        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

            # Fallback check: verify at least one frame can be decoded
            ok, first_frame = cap.read()
            if not ok or first_frame is None:
                raise RuntimeError(f"Video has no decodable frames: {path}")

            if width == 0 or height == 0:
                height, width = first_frame.shape[:2]

            duration_sec = (frame_count / fps) if (fps > 0 and frame_count > 0) else 0.0
        finally:
            cap.release()

        return VideoMetadata(
            path=str(path),
            filename=path.name,
            fps=round(fps, 2),
            frame_count=frame_count,
            width=width,
            height=height,
            duration_sec=round(duration_sec, 2),
        )
