"""Generate EDA, bias analysis, and architecture diagram figures for the project report."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def make_eda_quality_plot(df: pd.DataFrame, out_path: Path) -> None:
    order = ["clean", "comp_crf36", "comp_crf42", "blur_mod", "blur_sev", "lowres_sev", "dark_sev"]
    labels = ["Clean", "CRF-36", "CRF-42", "Blur Mod", "Blur Sev", "LowRes", "Dark"]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), dpi=160)
    specs = [
        ("face_size_px", "Face Resolution (min side in px)", axes[0, 0]),
        ("laplacian_var", "Sharpness (Laplacian Variance)", axes[0, 1]),
        ("brightness_mean", "Brightness (Mean Grayscale 0-255)", axes[1, 0]),
        ("blockiness", "8x8 Compression Blockiness Proxy", axes[1, 1]),
    ]

    for col, title, ax in specs:
        data = [df[df["condition"] == c][col].to_numpy() for c in order]
        bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, showfliers=False)
        for i, patch in enumerate(bp["boxes"]):
            patch.set_facecolor("#2563eb" if i == 0 else "#93c5fd")
            patch.set_alpha(0.85)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.tick_params(axis="x", labelsize=8.5, rotation=20)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Exploratory Data Analysis: Visual Quality Distributions Across Conditions (Test Set, n=1,960)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path)
    plt.close(fig)


def make_bias_and_errors_plot(df: pd.DataFrame, out_path: Path) -> None:
    order = ["clean", "comp_crf36", "comp_crf42", "blur_mod", "blur_sev", "lowres_sev", "dark_sev"]
    labels = ["Clean", "CRF-36", "CRF-42", "Blur Mod", "Blur Sev", "LowRes", "Dark"]

    real_accs, fake_recs, hc_errs = [], [], []
    for c in order:
        sub = df[df["condition"] == c]
        reals = sub[sub["label"] == 0]
        fakes = sub[sub["label"] == 1]
        real_accs.append((reals["raw_pred"] == 0).mean() * 100)
        fake_recs.append((fakes["raw_pred"] == 1).mean() * 100)
        hc = ((sub["raw_pred"] != sub["label"]) & (sub["confidence_margin"] >= 0.30)).sum()
        hc_errs.append(int(hc))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=160)
    x = np.arange(len(order))
    w = 0.35
    ax1.bar(x - w / 2, real_accs, w, label="Real Accuracy (%)", color="#16a34a")
    ax1.bar(x + w / 2, fake_recs, w, label="Fake Recall (%)", color="#dc2626")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=20, fontsize=8.5)
    ax1.set_ylabel("Class-wise Accuracy (%)")
    ax1.set_ylim(0, 108)
    ax1.set_title("Asymmetric Degradation Bias (Xception)", fontweight="bold")
    ax1.legend()
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    bars = ax2.bar(x, hc_errs, color="#d97706", alpha=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=20, fontsize=8.5)
    ax2.set_ylabel("Count (out of 280 videos)")
    ax2.set_ylim(0, 48)
    ax2.set_title("Overconfident Errors (Margin >= 0.30 & Wrong)", fontweight="bold")
    for b, v in zip(bars, hc_errs):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.8, str(v), ha="center", fontsize=8.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def make_architecture_diagram(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 4.2), dpi=160)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    def draw_box(x, y, w, h, title, sub, color="#eff6ff", edge="#2563eb"):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12",
            facecolor=color, edgecolor=edge, linewidth=1.6
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.63, title, ha="center", va="center", fontsize=9, fontweight="bold", color="#0f172a")
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=7.5, color="#334155")

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.6, color="#475569"))

    draw_box(0.2, 1.8, 1.5, 1.0, "1. VideoInput", "Validate MP4\n& metadata")
    draw_box(2.1, 1.8, 1.5, 1.0, "2. FrameSampler", "10 uniform\nRGB frames")
    draw_box(4.0, 1.8, 1.6, 1.0, "3. FaceProcessor", "MTCNN + 1.3x\n256x256 crops")

    arrow(1.78, 2.3, 2.02, 2.3)
    arrow(3.68, 2.3, 3.92, 2.3)

    # Top branch: Quality
    draw_box(6.1, 2.8, 2.2, 1.1, "4. QualityAnalyzer", "Size, Blur, Brightness,\n8x8 Blockiness -> Q", color="#fefce8", edge="#ca8a04")
    # Bottom branch: Classifier + Aggregator
    draw_box(6.1, 0.7, 2.2, 1.1, "5-6. Detector + Agg", "Xception (FF++ C23)\n-> Mean P(FAKE)", color="#f0fdf4", edge="#16a34a")

    arrow(5.68, 2.5, 6.02, 3.35)
    arrow(5.68, 2.1, 6.02, 1.25)

    draw_box(8.8, 1.75, 1.7, 1.1, "7. ReliabilityGate", "Rules / Calibrated\nLogistic Policy", color="#fff7ed", edge="#ea580c")
    arrow(8.38, 3.35, 8.72, 2.45)
    arrow(8.38, 1.25, 8.72, 2.15)

    draw_box(10.85, 3.05, 1.0, 0.75, "REAL", "Accepted", color="#dcfce7", edge="#16a34a")
    draw_box(10.85, 1.92, 1.0, 0.75, "FAKE", "Accepted", color="#fee2e2", edge="#dc2626")
    draw_box(10.85, 0.75, 1.0, 0.85, "INSUFF.\nEVIDENCE", "Abstained", color="#fef3c7", edge="#d97706")

    arrow(10.58, 2.55, 10.78, 3.4)
    arrow(10.58, 2.30, 10.78, 2.30)
    arrow(10.58, 2.05, 10.78, 1.18)

    ax.text(6.0, 4.18, "QAD-SD: 8-Stage Quality-Conditioned Selective Prediction Architecture", ha="center", fontsize=11, fontweight="bold", color="#0f172a")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    plots_dir = PROJECT_ROOT / "results" / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    test_df = pd.read_csv(PROJECT_ROOT / "results" / "test_features.csv")

    make_eda_quality_plot(test_df, plots_dir / "eda_quality_distributions.png")
    make_bias_and_errors_plot(test_df, plots_dir / "eda_bias_and_errors.png")
    make_architecture_diagram(plots_dir / "system_architecture.png")
    print("[DONE] Generated report figures in results/plots/")


if __name__ == "__main__":
    main()
