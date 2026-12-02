"""Module 5: DeepfakeDetector — loads pretrained checkpoint and scores face crops."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import torch

from src.face_processor import FaceCropItem
from src.xception_backbone import DeepfakeBenchXception


class DeepfakeDetector:
    """Runs pretrained DeepfakeBench Xception inference on preprocessed 256x256 crops."""

    def __init__(
        self,
        weights_path: str | Path,
        mean: Sequence[float] = (0.5, 0.5, 0.5),
        std: Sequence[float] = (0.5, 0.5, 0.5),
        batch_size: int = 32,
        device: Optional[str] = None,
    ) -> None:
        self.weights_path = Path(weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {self.weights_path}")

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.mean = np.array(mean, dtype=np.float32).reshape(1, 3, 1, 1)
        self.std = np.array(std, dtype=np.float32).reshape(1, 3, 1, 1)

        self.model = self._load_model()

    def _load_model(self) -> DeepfakeBenchXception:
        model = DeepfakeBenchXception(num_classes=2, inc=3, mode="original")
        raw_ckpt = torch.load(self.weights_path, map_location="cpu", weights_only=False)
        state_dict = raw_ckpt.get("state_dict", raw_ckpt) if isinstance(raw_ckpt, dict) else raw_ckpt

        # DeepfakeBench detector checkpoints prefix backbone keys with "backbone."
        cleaned = {}
        for k, v in state_dict.items():
            new_k = k[len("backbone.") :] if k.startswith("backbone.") else k
            if "pointwise" in new_k and v.ndim == 2:
                v = v.unsqueeze(-1).unsqueeze(-1)
            cleaned[new_k] = v

        model.load_state_dict(cleaned, strict=True)
        model.to(self.device)
        model.eval()
        return model

    def _preprocess_batch(self, items: List[FaceCropItem]) -> torch.Tensor:
        # Convert HWC uint8 RGB [0, 255] -> NCHW float32 normalized with (x/255 - mean) / std
        imgs = np.stack([item.model_crop_rgb for item in items], axis=0).astype(np.float32) / 255.0
        imgs = np.transpose(imgs, (0, 3, 1, 2))
        imgs = (imgs - self.mean) / self.std
        return torch.from_numpy(imgs)

    @torch.inference_mode()
    def predict_frames(self, items: List[FaceCropItem]) -> List[float]:
        """Return per-frame P(FAKE) probabilities in [0, 1] for each FaceCropItem."""
        if not items:
            return []

        probs_out: List[float] = []
        for start in range(0, len(items), self.batch_size):
            batch_items = items[start : start + self.batch_size]
            tensor = self._preprocess_batch(batch_items).to(self.device)
            logits = self.model(tensor)
            # Class index 1 corresponds to FAKE in DeepfakeBench (0=REAL, 1=FAKE)
            fake_probs = torch.softmax(logits, dim=1)[:, 1].detach().cpu().tolist()
            probs_out.extend(round(float(p), 6) for p in fake_probs)
        return probs_out
