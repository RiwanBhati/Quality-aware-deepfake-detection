"""Module 2: FrameSampler — extracts representative RGB frames at uniform intervals."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import cv2
import numpy as np


@dataclass
class SampledFrames:
    """Container holding sampled RGB frames and their frame indices."""

    frames_rgb: List[np.ndarray]
    frame_indices: List[int]
    total_frames_reported: int


class FrameSampler:
    """Uniformly samples a fixed number of frames across a video."""

    def __init__(self, num_frames: int = 10) -> None:
        if num_frames <= 0:
            raise ValueError("num_frames must be positive.")
        self.num_frames = num_frames

    def sample(self, video_path: str | Path) -> SampledFrames:
        """Read uniformly spaced frames from video_path as RGB uint8 numpy arrays."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Cannot open video for sampling: {video_path}")

        frames_rgb: List[np.ndarray] = []
        indices: List[int] = []
        total_reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        try:
            if total_reported > 0:
                count = min(self.num_frames, total_reported)
                target_indices = np.linspace(0, total_reported - 1, count, dtype=int).tolist()
                # Deduplicate while preserving order
                seen = set()
                unique_indices = [i for i in target_indices if not (i in seen or seen.add(i))]

                for idx in unique_indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    ok, frame_bgr = cap.read()
                    if ok and frame_bgr is not None:
                        frames_rgb.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
                        indices.append(int(idx))
            else:
                # Stream fallback if container metadata lacks frame count
                all_frames = []
                while True:
                    ok, frame_bgr = cap.read()
                    if not ok or frame_bgr is None:
                        break
                    all_frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
                total_reported = len(all_frames)
                if total_reported > 0:
                    count = min(self.num_frames, total_reported)
                    chosen = np.linspace(0, total_reported - 1, count, dtype=int).tolist()
                    for idx in chosen:
                        frames_rgb.append(all_frames[idx])
                        indices.append(int(idx))
        finally:
            cap.release()

        return SampledFrames(
            frames_rgb=frames_rgb,
            frame_indices=indices,
            total_frames_reported=total_reported,
        )
