"""Module 4: QualityAnalyzer — computes interpretable visual quality features."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List

import cv2
import numpy as np

from src.face_processor import FaceCropItem


@dataclass
class FrameQuality:
    """Quality indicators measured for a single detected face crop."""

    frame_index: int
    face_size_px: float       # min(width, height) of the raw detected face box
    laplacian_var: float      # Sharpness (variance of Laplacian on 256x256 model crop)
    brightness_mean: float    # Mean luminance in [0, 255]
    contrast_std: float       # Luminance std-dev in [0, 255]
    blockiness: float         # 8x8 DCT block-boundary discontinuity ratio (compression proxy)
    quality_score: float      # Combined normalized engineering score in [0, 1]


@dataclass
class VideoQualityReport:
    """Video-level aggregated quality indicators and human-readable warnings."""

    usable_faces: int
    face_size_px: float
    laplacian_var: float
    brightness_mean: float
    contrast_std: float
    blockiness: float
    quality_score: float
    quality_level: str        # HIGH / MEDIUM / LOW
    warnings: List[str]
    per_frame: List[FrameQuality]

    def to_dict(self) -> Dict:
        data = asdict(self)
        data["per_frame"] = [asdict(f) for f in self.per_frame]
        return data


class QualityAnalyzer:
    """Computes resolution, blur, brightness, and compression proxies on face crops."""

    def __init__(
        self,
        face_size_ref_px: float = 120.0,
        laplacian_ref: float = 150.0,
        brightness_ideal_low: float = 60.0,
        brightness_ideal_high: float = 200.0,
        blockiness_ref: float = 0.35,
    ) -> None:
        self.face_size_ref_px = face_size_ref_px
        self.laplacian_ref = laplacian_ref
        self.brightness_ideal_low = brightness_ideal_low
        self.brightness_ideal_high = brightness_ideal_high
        self.blockiness_ref = blockiness_ref

    @staticmethod
    def _compute_blockiness(
        gray: np.ndarray, x_offset: int = 0, y_offset: int = 0
    ) -> float:
        """Estimate 8x8 block boundary artifacts relative to intra-block gradients.

        Computed on the UNRESIZED tight face crop using the frame-coordinate offsets
        (x_offset, y_offset) so modulo-8 boundaries stay aligned to the H.264/JPEG
        macroblock grid.
        """
        arr = gray.astype(np.float32)
        h, w = arr.shape
        if h < 24 or w < 24:
            return 0.0

        dx = np.abs(arr[:, 1:] - arr[:, :-1])
        col_idx = np.arange(1, w) + x_offset
        is_boundary_x = (col_idx % 8) == 0
        b_x = dx[:, is_boundary_x].mean() if is_boundary_x.any() else 0.0
        nb_x = dx[:, ~is_boundary_x].mean() if (~is_boundary_x).any() else 1e-6

        dy = np.abs(arr[1:, :] - arr[:-1, :])
        row_idx = np.arange(1, h) + y_offset
        is_boundary_y = (row_idx % 8) == 0
        b_y = dy[is_boundary_y, :].mean() if is_boundary_y.any() else 0.0
        nb_y = dy[~is_boundary_y, :].mean() if (~is_boundary_y).any() else 1e-6

        boundary_mean = 0.5 * (b_x + b_y)
        interior_mean = max(0.5 * (nb_x + nb_y), 1e-3)
        ratio = max(0.0, (boundary_mean / interior_mean) - 1.0)
        return float(ratio)

    def _normalize_brightness(self, mean_lum: float) -> float:
        if self.brightness_ideal_low <= mean_lum <= self.brightness_ideal_high:
            return 1.0
        if mean_lum < self.brightness_ideal_low:
            return float(np.clip(mean_lum / self.brightness_ideal_low, 0.0, 1.0))
        return float(
            np.clip((255.0 - mean_lum) / max(255.0 - self.brightness_ideal_high, 1.0), 0.0, 1.0)
        )

    def analyze_frame(self, item: FaceCropItem) -> FrameQuality:
        """Compute individual quality indicators and normalized score for one face crop."""
        face_size = float(min(item.face_width_px, item.face_height_px))

        # Use the 256x256 model crop for blur (measures sharpness of what the CNN sees)
        gray_model = cv2.cvtColor(item.model_crop_rgb, cv2.COLOR_RGB2GRAY)
        lap_var = float(cv2.Laplacian(gray_model, cv2.CV_64F).var())

        # Brightness, contrast, and modulo-8 aligned blockiness on the unresized tight crop
        gray_tight = cv2.cvtColor(item.tight_crop_rgb, cv2.COLOR_RGB2GRAY)
        brightness = float(gray_tight.mean())
        contrast = float(gray_tight.std())
        blockiness = self._compute_blockiness(
            gray_tight, x_offset=item.bbox[0], y_offset=item.bbox[1]
        )

        # Normalized component scores in [0, 1]
        s_res = float(np.clip(face_size / self.face_size_ref_px, 0.0, 1.0))
        s_blur = float(np.clip(lap_var / self.laplacian_ref, 0.0, 1.0))
        s_bright = self._normalize_brightness(brightness)
        s_block = float(np.clip(1.0 - (blockiness / self.blockiness_ref), 0.0, 1.0))

        # Bottleneck-aware engineering score: a failure in any single critical cue
        # pulls the overall quality score down meaningfully.
        q_weighted = 0.28 * s_res + 0.32 * s_blur + 0.20 * s_bright + 0.20 * s_block
        q_min = min(s_res, s_blur, s_bright, s_block)
        q_score = 0.60 * q_weighted + 0.40 * q_min

        return FrameQuality(
            frame_index=item.frame_index,
            face_size_px=round(face_size, 2),
            laplacian_var=round(lap_var, 2),
            brightness_mean=round(brightness, 2),
            contrast_std=round(contrast, 2),
            blockiness=round(blockiness, 4),
            quality_score=round(float(q_score), 4),
        )

    def analyze_video(self, items: List[FaceCropItem]) -> VideoQualityReport:
        """Aggregate frame-level quality indicators into a video-level quality report."""
        if not items:
            return VideoQualityReport(
                usable_faces=0,
                face_size_px=0.0,
                laplacian_var=0.0,
                brightness_mean=0.0,
                contrast_std=0.0,
                blockiness=0.0,
                quality_score=0.0,
                quality_level="LOW",
                warnings=["No usable faces detected in sampled frames."],
                per_frame=[],
            )

        per_frame = [self.analyze_frame(item) for item in items]
        med_size = float(np.median([f.face_size_px for f in per_frame]))
        med_lap = float(np.median([f.laplacian_var for f in per_frame]))
        med_bright = float(np.median([f.brightness_mean for f in per_frame]))
        med_contrast = float(np.median([f.contrast_std for f in per_frame]))
        med_block = float(np.median([f.blockiness for f in per_frame]))
        mean_q = float(np.mean([f.quality_score for f in per_frame]))

        warnings: List[str] = []
        if med_size < 50.0:
            warnings.append(f"Small face region ({med_size:.0f} px)")
        if med_lap < 40.0:
            warnings.append(f"Strong blur / low sharpness (Laplacian var={med_lap:.1f})")
        if med_bright < 45.0:
            warnings.append(f"Poor low-light illumination (brightness={med_bright:.1f})")
        elif med_bright > 220.0:
            warnings.append(f"Overexposed facial lighting (brightness={med_bright:.1f})")
        if med_block > 0.25:
            warnings.append(f"Compression blocking artifacts (blockiness={med_block:.2f})")

        if mean_q >= 0.70:
            level = "HIGH"
        elif mean_q >= 0.45:
            level = "MEDIUM"
        else:
            level = "LOW"

        return VideoQualityReport(
            usable_faces=len(per_frame),
            face_size_px=round(med_size, 2),
            laplacian_var=round(med_lap, 2),
            brightness_mean=round(med_bright, 2),
            contrast_std=round(med_contrast, 2),
            blockiness=round(med_block, 4),
            quality_score=round(mean_q, 4),
            quality_level=level,
            warnings=warnings,
            per_frame=per_frame,
        )
