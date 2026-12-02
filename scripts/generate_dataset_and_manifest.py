"""Build balanced val/test manifests and generate controlled degraded MP4s.

Design rules enforced here (preventing leakage):
1. Val and Test source IDs come strictly from FF++ official val.json / test.json.
2. Each split is class-balanced (50% REAL, 50% FAKE across the 4 core FF++ methods:
   Deepfakes, Face2Face, FaceSwap, NeuralTextures).
3. FaceShifter (unseen during Xception training) is saved in a separate manifest.
4. Degraded copies stay in the exact same split as their clean source video.
"""

from __future__ import annotations

import concurrent.futures
import sys
from pathlib import Path
from typing import List

import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.degradation import DEGRADATIONS, degrade_video

CORE_METHODS = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")
CONDITIONS = list(DEGRADATIONS.keys())


def build_balanced_split(df: pd.DataFrame, split: str, n_real: int, seed: int = 42) -> pd.DataFrame:
    """Select n_real real videos and n_real fake videos evenly across CORE_METHODS."""
    sub = df[df["split"] == split].copy()
    reals = sub[sub["label"] == 0].sort_values("rel_path").head(n_real)
    per_method = n_real // len(CORE_METHODS)
    fake_parts = []
    for i, method in enumerate(CORE_METHODS):
        m_df = sub[(sub["label"] == 1) & (sub["method"] == method)].sample(
            n=per_method, random_state=seed + i
        )
        fake_parts.append(m_df)
    balanced = pd.concat([reals] + fake_parts, ignore_index=True)
    return balanced


def main() -> None:
    meta_csv = PROJECT_ROOT / "data" / "ffpp_c23" / "metadata.csv"
    manifests_dir = PROJECT_ROOT / "data" / "manifests"
    degraded_dir = PROJECT_ROOT / "data" / "degraded_ffpp"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    degraded_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(meta_csv)

    # Validation: 140 real + 140 fake = 280 clean; degrade 70 real + 70 fake = 140 per condition
    val_clean = build_balanced_split(df, "val", n_real=140, seed=42)
    val_deg_base = build_balanced_split(df, "val", n_real=70, seed=100)

    # Test: full 140 real + 140 fake = 280 clean AND 280 per degradation condition
    test_clean = build_balanced_split(df, "test", n_real=140, seed=42)

    # Optional unseen manipulation check (FaceShifter vs same 140 real videos)
    test_fs = pd.concat(
        [
            df[(df["split"] == "test") & (df["label"] == 0)].sort_values("rel_path"),
            df[(df["split"] == "test") & (df["method"] == "FaceShifter")].sort_values("rel_path"),
        ],
        ignore_index=True,
    )
    test_fs["condition"] = "clean"
    test_fs.to_csv(manifests_dir / "test_faceshifter.csv", index=False)

    jobs = []
    rows_val: List[dict] = []
    rows_test: List[dict] = []

    for _, r in val_clean.iterrows():
        row = r.to_dict()
        row["condition"] = "clean"
        row["eval_path"] = row["rel_path"]
        rows_val.append(row)

    for cond in CONDITIONS:
        if cond == "clean":
            continue
        for _, r in val_deg_base.iterrows():
            row = r.to_dict()
            src = PROJECT_ROOT / row["rel_path"]
            rel_out = Path("data") / "degraded_ffpp" / "val" / cond / row["method"] / src.name
            dst = PROJECT_ROOT / rel_out
            row["condition"] = cond
            row["eval_path"] = str(rel_out)
            rows_val.append(row)
            jobs.append((src, dst, cond))

    for cond in CONDITIONS:
        for _, r in test_clean.iterrows():
            row = r.to_dict()
            if cond == "clean":
                row["condition"] = "clean"
                row["eval_path"] = row["rel_path"]
            else:
                src = PROJECT_ROOT / row["rel_path"]
                rel_out = Path("data") / "degraded_ffpp" / "test" / cond / row["method"] / src.name
                dst = PROJECT_ROOT / rel_out
                row["condition"] = cond
                row["eval_path"] = str(rel_out)
                jobs.append((src, dst, cond))
            rows_test.append(row)

    val_manifest = pd.DataFrame(rows_val)
    test_manifest = pd.DataFrame(rows_test)
    val_manifest.to_csv(manifests_dir / "val_manifest.csv", index=False)
    test_manifest.to_csv(manifests_dir / "test_manifest.csv", index=False)

    print(
        f"[INFO] Manifests saved: val={len(val_manifest)} rows, "
        f"test={len(test_manifest)} rows, faceshifter={len(test_fs)} rows"
    )
    print(f"[INFO] Generating {len(jobs)} degraded MP4 files...")

    def run_job(job):
        src, dst, cond = job
        degrade_video(src, dst, cond, threads=1, overwrite=False)

    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as pool:
        list(tqdm(pool.map(run_job, jobs), total=len(jobs), desc="Degrading videos"))

    print("[DONE] All degraded videos generated.")


if __name__ == "__main__":
    main()
