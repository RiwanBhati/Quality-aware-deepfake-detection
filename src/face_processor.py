"""Module 3: FaceProcessor — detects faces and prepares classifier + quality crops."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
from facenet_pytorch import MTCNN
from PIL import Image


@dataclass
class FaceCropItem:
    """Represents one detected face extracted from a sampled frame."""

    frame_index: int
    bbox: Tuple[int, int, int, int]          # Tight detected box (x1, y1, x2, y2)
    face_width_px: int
    face_height_px: int
    detection_prob: float
    tight_crop_rgb: np.ndarray               # Original-resolution tight face crop (for raw size/brightness)
    model_crop_rgb: np.ndarray               # Margin-expanded 256x256 RGB crop (for Xception & blur)


@dataclass
class ProcessedFaces:
    """Summary of face detection across all sampled frames of a video."""

    items: List[FaceCropItem]
    sampled_count: int
    usable_count: int
    skipped_count: int


class FaceProcessor:
    """Detects the primary face per frame using MTCNN and builds aligned crops."""

    def __init__(
        self,
        margin: float = 1.3,
        input_size: int = 256,
        min_prob: float = 0.90,
        device: Optional[str] = None,
    ) -> None:
        self.margin = margin
        self.input_size = input_size
        self.min_prob = min_prob
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.detector = MTCNN(
            keep_all=True,
            min_face_size=20,
            thresholds=[0.6, 0.7, 0.7],
            device=self.device,
        )

    def _expand_square_bbox(
        self,
        box: np.ndarray,
        img_w: int,
        img_h: int,
    ) -> Tuple[int, int, int, int]:
        """Expand bounding box by self.margin into a square clamped to image bounds."""
        x1, y1, x2, y2 = [float(v) for v in box]
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        side = max(x2 - x1, y2 - y1) * self.margin

        nx1 = max(0, int(round(cx - side / 2.0)))
        ny1 = max(0, int(round(cy - side / 2.0)))
        nx2 = min(img_w, int(round(cx + side / 2.0)))
        ny2 = min(img_h, int(round(cy + side / 2.0)))
        return nx1, ny1, nx2, ny2

    def process_frames(
        self, frames_rgb: List[np.ndarray], frame_indices: List[int]
    ) -> ProcessedFaces:
        """Detect the largest confident face in each sampled frame."""
        items: List[FaceCropItem] = []
        skipped = 0

        for frame_rgb, frame_idx in zip(frames_rgb, frame_indices):
            img_h, img_w = frame_rgb.shape[:2]
            pil_img = Image.fromarray(frame_rgb)
            boxes, probs = self.detector.detect(pil_img)

            if boxes is None or probs is None:
                skipped += 1
                continue

            # Pick the highest-area face passing the confidence threshold
            best_idx = None
            best_area = -1.0
            for idx, (box, prob) in enumerate(zip(boxes, probs)):
                if prob is None or prob < self.min_prob:
                    continue
                bw = max(0.0, float(box[2] - box[0]))
                bh = max(0.0, float(box[3] - box[1]))
                area = bw * bh
                if area > best_area and bw >= 12 and bh >= 12:
                    best_area = area
                    best_idx = idx

            if best_idx is None:
                skipped += 1
                continue

            raw_box = boxes[best_idx]
            prob = float(probs[best_idx])

            tx1 = max(0, int(round(raw_box[0])))
            ty1 = max(0, int(round(raw_box[1])))
            tx2 = min(img_w, int(round(raw_box[2])))
            ty2 = min(img_h, int(round(raw_box[3])))
            if tx2 <= tx1 or ty2 <= ty1:
                skipped += 1
                continue

            tight_crop = frame_rgb[ty1:ty2, tx1:tx2].copy()

            ex1, ey1, ex2, ey2 = self._expand_square_bbox(raw_box, img_w, img_h)
            if ex2 <= ex1 or ey2 <= ey1:
                skipped += 1
                continue
            expanded_crop = frame_rgb[ey1:ey2, ex1:ex2]
            interp = (
                cv2.INTER_AREA
                if min(expanded_crop.shape[:2]) > self.input_size
                else cv2.INTER_CUBIC
            )
            model_crop = cv2.resize(
                expanded_crop, (self.input_size, self.input_size), interpolation=interp
            )

            items.append(
                FaceCropItem(
                    frame_index=frame_idx,
                    bbox=(tx1, ty1, tx2, ty2),
                    face_width_px=tx2 - tx1,
                    face_height_px=ty2 - ty1,
                    detection_prob=round(prob, 4),
                    tight_crop_rgb=tight_crop,
                    model_crop_rgb=model_crop,
                )
            )

        return ProcessedFaces(
            items=items,
            sampled_count=len(frames_rgb),
            usable_count=len(items),
            skipped_count=skipped,
        )
