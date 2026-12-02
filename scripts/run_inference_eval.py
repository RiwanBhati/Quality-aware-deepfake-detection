"""Run GPU feature extraction & Xception inference across Val, Test, and FaceShifter manifests."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import pandas as pd
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import QADSDPipeline


def evaluate_manifest(
    pipeline: QADSDPipeline,
    manifest_path: Path,
    output_csv: Path,
) -> None:
    df = pd.read_csv(manifest_path)
    if "eval_path" not in df.columns:
        df["eval_path"] = df["rel_path"]
    done_keys = set()
    rows: List[dict] = []

    if output_csv.exists() and output_csv.stat().st_size > 0:
        existing = pd.read_csv(output_csv)
        rows = existing.to_dict("records")
        done_keys = {(str(r["condition"]), str(r["eval_path"])) for r in rows}
        print(f"[INFO] Resuming {output_csv.name}: {len(done_keys)}/{len(df)} already done.")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pending = [
        r for _, r in df.iterrows()
        if (str(r["condition"]), str(r["eval_path"])) not in done_keys
    ]

    for idx, r in enumerate(tqdm(pending, desc=output_csv.stem)):
        video_file = PROJECT_ROOT / str(r["eval_path"])
        try:
            rep = pipeline.analyze_video(video_file, policy="no_abstention")
            rows.append(
                {
                    "split": r["split"],
                    "label": int(r["label"]),
                    "label_name": r["label_name"],
                    "method": r["method"],
                    "source_id": str(r["source_id"]),
                    "condition": r["condition"],
                    "eval_path": r["eval_path"],
                    "sampled_frames": rep.sampled_frames,
                    "usable_faces": rep.usable_faces,
                    "skipped_frames": rep.skipped_frames,
                    "face_size_px": rep.quality.face_size_px,
                    "laplacian_var": rep.quality.laplacian_var,
                    "brightness_mean": rep.quality.brightness_mean,
                    "contrast_std": rep.quality.contrast_std,
                    "blockiness": rep.quality.blockiness,
                    "quality_score": rep.quality.quality_score,
                    "fake_probability": rep.prediction.fake_probability,
                    "score_std": rep.prediction.score_std,
                    "confidence_margin": rep.prediction.confidence_margin,
                    "raw_pred": 1 if rep.prediction.fake_probability >= 0.5 else 0,
                    "error": "",
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "split": r["split"],
                    "label": int(r["label"]),
                    "label_name": r["label_name"],
                    "method": r["method"],
                    "source_id": str(r["source_id"]),
                    "condition": r["condition"],
                    "eval_path": r["eval_path"],
                    "sampled_frames": 0,
                    "usable_faces": 0,
                    "skipped_frames": 0,
                    "face_size_px": 0.0,
                    "laplacian_var": 0.0,
                    "brightness_mean": 0.0,
                    "contrast_std": 0.0,
                    "blockiness": 0.0,
                    "quality_score": 0.0,
                    "fake_probability": 0.5,
                    "score_std": 0.0,
                    "confidence_margin": 0.0,
                    "raw_pred": 1,
                    "error": str(exc),
                }
            )

        if (idx + 1) % 100 == 0:
            pd.DataFrame(rows).to_csv(output_csv, index=False)

    pd.DataFrame(rows).to_csv(output_csv, index=False)
    print(f"[DONE] Saved {len(rows)} rows to {output_csv}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--only",
        choices=["all", "val", "test", "faceshifter"],
        default="all",
        help="Run a specific manifest or all manifests.",
    )
    args = parser.parse_args()

    print(f"[INFO] Initializing QADSDPipeline on device={args.device}...")
    pipeline = QADSDPipeline(config_path=args.config, device=args.device)

    manifests_dir = PROJECT_ROOT / "data" / "manifests"
    results_dir = PROJECT_ROOT / "results"

    if args.only in ("all", "val"):
        evaluate_manifest(
            pipeline,
            manifests_dir / "val_manifest.csv",
            results_dir / "val_features.csv",
        )
    if args.only in ("all", "test"):
        evaluate_manifest(
            pipeline,
            manifests_dir / "test_manifest.csv",
            results_dir / "test_features.csv",
        )
    if args.only in ("all", "faceshifter"):
        evaluate_manifest(
            pipeline,
            manifests_dir / "test_faceshifter.csv",
            results_dir / "test_faceshifter_features.csv",
        )


if __name__ == "__main__":
    main()
