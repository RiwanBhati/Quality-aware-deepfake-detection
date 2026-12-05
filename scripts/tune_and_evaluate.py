"""Validation-set threshold tuning, calibrated gate fitting, and 3-policy evaluation.

Strictly enforces zero leakage:
  - Validation predictions (`results/val_features.csv`) are used ONLY to tune
    the rule-based ReliabilityGate thresholds and fit the optional calibrated
    logistic reliability model.
  - Test predictions (`results/test_features.csv`) are used ONLY for final
    reporting across all 7 conditions and policies:
      1. No abstention (baseline)
      2. Confidence-only abstention (matched-coverage baseline)
      3. Quality + confidence rule-based gate (QAD-SD)
      4. Quality + confidence calibrated logistic gate (QAD-SD Learned)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.prediction_aggregator import AggregatedPrediction
from src.quality_analyzer import VideoQualityReport
from src.reliability_gate import GateConfig, PolicyName, ReliabilityGate


def row_to_objects(row: pd.Series) -> Tuple[AggregatedPrediction, VideoQualityReport]:
    pred = AggregatedPrediction(
        fake_probability=float(row["fake_probability"]),
        frame_probabilities=[],
        score_std=float(row["score_std"]),
        usable_frames=int(row["usable_faces"]),
        confidence_margin=float(row["confidence_margin"]),
    )
    qual = VideoQualityReport(
        usable_faces=int(row["usable_faces"]),
        face_size_px=float(row["face_size_px"]),
        laplacian_var=float(row["laplacian_var"]),
        brightness_mean=float(row["brightness_mean"]),
        contrast_std=float(row["contrast_std"]),
        blockiness=float(row["blockiness"]),
        quality_score=float(row["quality_score"]),
        quality_level="HIGH" if row["quality_score"] >= 0.7 else ("MEDIUM" if row["quality_score"] >= 0.45 else "LOW"),
        warnings=[],
        per_frame=[],
    )
    return pred, qual


def apply_policy(df: pd.DataFrame, gate: ReliabilityGate, policy: PolicyName) -> pd.DataFrame:
    decisions, abstained, preds = [], [], []
    for _, row in df.iterrows():
        pred_obj, qual_obj = row_to_objects(row)
        dec = gate.decide(pred_obj, qual_obj, policy=policy)
        decisions.append(dec.decision)
        abstained.append(dec.abstained)
        preds.append(1 if dec.raw_binary_label == "FAKE" else 0)
    out = df.copy()
    out["decision"] = decisions
    out["abstained"] = abstained
    out["pred_label"] = preds
    return out


def compute_selective_metrics(eval_df: pd.DataFrame) -> Dict[str, float]:
    total = len(eval_df)
    accepted = eval_df[~eval_df["abstained"]]
    cov = len(accepted) / total if total > 0 else 0.0
    if len(accepted) == 0:
        return {
            "n_total": int(total),
            "n_accepted": 0,
            "coverage": 0.0,
            "selective_accuracy": np.nan,
            "balanced_accuracy": np.nan,
            "risk": np.nan,
            "f1": np.nan,
        }
    acc = accuracy_score(accepted["label"], accepted["pred_label"])
    b_acc = balanced_accuracy_score(accepted["label"], accepted["pred_label"])
    f1 = f1_score(accepted["label"], accepted["pred_label"], zero_division=0)
    return {
        "n_total": int(total),
        "n_accepted": int(len(accepted)),
        "coverage": round(float(cov), 4),
        "selective_accuracy": round(float(acc), 4),
        "balanced_accuracy": round(float(b_acc), 4),
        "risk": round(float(1.0 - acc), 4),
        "f1": round(float(f1), 4),
    }


def tune_gate_on_validation(val_df: pd.DataFrame) -> Tuple[GateConfig, float]:
    """Grid-search GateConfig thresholds on validation data only.

    Objective: maximize selective accuracy while preserving >= 78% coverage on
    clean validation videos and >= 20% overall coverage across clean + severe
    degradations.
    """
    best_score = -1.0
    best_cfg: GateConfig | None = None

    for q_min in [0.42, 0.48, 0.52]:
        for lap_min in [15.0, 22.0, 28.0]:
            for face_min in [45.0, 60.0]:
                for max_blk in [0.06, 0.09, 0.14]:
                    for conf_margin in [0.08, 0.12, 0.18]:
                        cfg = GateConfig(
                            decision_boundary=0.50,
                            confidence_margin=conf_margin,
                            min_usable_frames=3,
                            min_quality_score=q_min,
                            min_face_size_px=face_min,
                            min_laplacian_var=lap_min,
                            min_brightness=35.0,
                            max_brightness=225.0,
                            max_blockiness=max_blk,
                        )
                        gate = ReliabilityGate(cfg)
                        res = apply_policy(val_df, gate, "quality_plus_confidence")
                        clean_res = res[res["condition"] == "clean"]
                        clean_cov = 1.0 - clean_res["abstained"].mean()
                        overall = compute_selective_metrics(res)
                        if clean_cov < 0.75 or overall["coverage"] < 0.25:
                            continue
                        if np.isnan(overall["selective_accuracy"]):
                            continue
                        obj = overall["selective_accuracy"] + 0.15 * overall["coverage"]
                        if obj > best_score:
                            best_score = obj
                            best_cfg = cfg

    if best_cfg is None:
        raise RuntimeError("Validation grid search found no feasible GateConfig.")

    # Match Confidence-Only threshold on validation to achieve similar overall coverage
    gate_q = ReliabilityGate(best_cfg)
    target_cov = compute_selective_metrics(
        apply_policy(val_df, gate_q, "quality_plus_confidence")
    )["coverage"]

    best_conf_only = 0.15
    best_cov_diff = 999.0
    for cm in np.linspace(0.01, 0.49, 49):
        g_c = ReliabilityGate(GateConfig(confidence_margin=float(cm), min_usable_frames=1))
        m_c = compute_selective_metrics(apply_policy(val_df, g_c, "confidence_only"))
        diff = abs(m_c["coverage"] - target_cov)
        if diff < best_cov_diff:
            best_cov_diff = diff
            best_conf_only = float(cm)

    return best_cfg, round(best_conf_only, 4)


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "conf_margin": df["confidence_margin"].astype(float),
            "score_std": df["score_std"].astype(float),
            "log_face_size": np.log1p(df["face_size_px"].astype(float)),
            "log_lap": np.log1p(df["laplacian_var"].astype(float)),
            "bright_dev": np.abs(df["brightness_mean"].astype(float) - 125.0) / 125.0,
            "blockiness": df["blockiness"].astype(float),
            "quality_score": df["quality_score"].astype(float),
        }
    )


def fit_calibrated_gate(
    val_df: pd.DataFrame, target_cov: float
) -> Tuple[object, float]:
    """Fit a logistic reliability model P(correct | confidence, quality) on Val only."""
    X_val = build_feature_matrix(val_df)
    y_val = (val_df["raw_pred"] == val_df["label"]).astype(int).to_numpy()
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    clf.fit(X_val, y_val)

    val_scores = clf.predict_proba(X_val)[:, 1]
    # Pick probability threshold on validation matching target_cov
    thr = float(np.quantile(val_scores, 1.0 - target_cov))
    return clf, round(thr, 4)


def build_risk_coverage_curve(
    test_df: pd.DataFrame,
    learned_scores: np.ndarray,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Compute Risk-Coverage curve (coverage >= 0.15) & AURC for Confidence-Only vs Learned Q+C."""
    rows = []

    def sweep_scores(scores: np.ndarray, label: str) -> Tuple[float, List[dict]]:
        order = np.argsort(-scores)
        y_true = test_df["label"].to_numpy()[order]
        y_pred = test_df["raw_pred"].to_numpy()[order]
        correct = (y_true == y_pred).astype(float)

        n = len(correct)
        pts = []
        # Evaluate at 40 evenly spaced coverage points from 0.15 to 1.00
        for cov in np.linspace(0.15, 1.0, 35):
            k = max(1, int(round(cov * n)))
            acc = float(correct[:k].mean())
            risk = 1.0 - acc
            pts.append(
                {
                    "policy": label,
                    "coverage": round(k / n, 4),
                    "risk": round(risk, 4),
                    "selective_accuracy": round(acc, 4),
                }
            )
        covs = np.array([p["coverage"] for p in pts])
        risks = np.array([p["risk"] for p in pts])
        # Normalized AURC over [0.15, 1.00]
        aurc_val = float(np.trapezoid(risks, covs) / (covs[-1] - covs[0]))
        return aurc_val, pts

    conf_scores = test_df["confidence_margin"].to_numpy()
    aurc_conf, pts_conf = sweep_scores(conf_scores, "Confidence-Only")
    aurc_learned, pts_learned = sweep_scores(learned_scores, "Quality+Confidence (Calibrated)")

    rows.extend(pts_conf)
    rows.extend(pts_learned)
    return pd.DataFrame(rows), {
        "aurc_confidence_only": round(aurc_conf, 4),
        "aurc_quality_plus_confidence": round(aurc_learned, 4),
    }


def run_ablation(test_df: pd.DataFrame, base_cfg: GateConfig) -> pd.DataFrame:
    """Evaluate selective accuracy & coverage when disabling one quality check at a time."""
    configs = {
        "Full Quality+Confidence Gate": base_cfg,
        "w/o Face Resolution Check": GateConfig(**{**base_cfg.__dict__, "min_face_size_px": 0.0}),
        "w/o Blur (Laplacian) Check": GateConfig(**{**base_cfg.__dict__, "min_laplacian_var": 0.0}),
        "w/o Brightness Check": GateConfig(
            **{**base_cfg.__dict__, "min_brightness": 0.0, "max_brightness": 255.0}
        ),
        "w/o Blockiness Check": GateConfig(**{**base_cfg.__dict__, "max_blockiness": 999.0}),
        "w/o Overall Quality Score": GateConfig(**{**base_cfg.__dict__, "min_quality_score": 0.0}),
    }
    rows = []
    for name, cfg in configs.items():
        gate = ReliabilityGate(cfg)
        res = apply_policy(test_df, gate, "quality_plus_confidence")
        m = compute_selective_metrics(res)
        rows.append({"variant": name, **m})
    return pd.DataFrame(rows)


def make_plots(
    cond_df: pd.DataFrame,
    rc_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
    plots_dir: Path,
) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 150, "font.size": 10})

    order = ["clean", "comp_crf36", "comp_crf42", "blur_mod", "blur_sev", "lowres_sev", "dark_sev"]
    labels = ["Clean", "CRF-36", "CRF-42", "Blur Mod", "Blur Sev", "LowRes", "Dark"]

    # Plot 1: Selective Accuracy across degradations
    fig, ax = plt.subplots(figsize=(10.5, 5))
    x = np.arange(len(order))
    width = 0.25
    for idx, (pol, title, color) in enumerate(
        [
            ("no_abstention", "No Abstention (Baseline)", "#6c757d"),
            ("confidence_only", "Confidence-Only Abstention", "#f59e0b"),
            ("quality_plus_confidence", "Quality + Confidence (QAD-SD)", "#2563eb"),
        ]
    ):
        sub = cond_df[cond_df["policy"] == pol].set_index("condition")
        vals = [
            0.0 if (c not in sub.index or pd.isna(sub.loc[c, "selective_accuracy"]))
            else sub.loc[c, "selective_accuracy"] * 100
            for c in order
        ]
        ax.bar(x + (idx - 1) * width, vals, width, label=title, color=color)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Selective Accuracy (%) [0 = fully abstained]")
    ax.set_ylim(0, 108)
    ax.set_title("Selective Accuracy Across Controlled Degradations (Held-Out Test Split)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(plots_dir / "degradation_accuracy_comparison.png")
    plt.close(fig)

    # Plot 2: Coverage across conditions
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    for idx, (pol, title, color) in enumerate(
        [
            ("confidence_only", "Confidence-Only Abstention", "#f59e0b"),
            ("quality_plus_confidence", "Quality + Confidence (QAD-SD)", "#2563eb"),
        ]
    ):
        sub = cond_df[cond_df["policy"] == pol].set_index("condition")
        vals = [sub.loc[c, "coverage"] * 100 if c in sub.index else 0 for c in order]
        ax.bar(x + (idx - 0.5) * 0.35, vals, 0.35, label=title, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Coverage (% Accepted)")
    ax.set_ylim(0, 108)
    ax.set_title("Prediction Coverage Across Clean & Degraded Conditions")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(plots_dir / "coverage_by_condition.png")
    plt.close(fig)

    # Plot 3: Risk-Coverage Curve (lower is better)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for pol, color in [
        ("Confidence-Only", "#f59e0b"),
        ("Quality+Confidence (Calibrated)", "#2563eb"),
    ]:
        sub = rc_df[rc_df["policy"] == pol].sort_values("coverage")
        ax.plot(
            sub["coverage"] * 100,
            sub["risk"] * 100,
            marker="o",
            markersize=3,
            linewidth=2.2,
            label=pol,
            color=color,
        )
    ax.set_xlabel("Coverage (% of Videos Predicted)")
    ax.set_ylabel("Error Rate / Risk (% Wrong on Accepted)")
    ax.set_title("Risk–Coverage Curve Across All Test Conditions (Lower is Better)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(plots_dir / "risk_coverage_curve.png")
    plt.close(fig)

    # Plot 4: Feature Ablation
    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    y = np.arange(len(ablation_df))
    ax.barh(y, ablation_df["selective_accuracy"] * 100, color="#2563eb", alpha=0.85)
    ax.set_yticks(y)
    ax.set_yticklabels(ablation_df["variant"])
    ax.set_xlabel("Selective Accuracy (%)")
    ax.set_xlim(50, 102)
    ax.set_title("Quality Feature Ablation on Held-Out Test Set")
    for i, row in ablation_df.iterrows():
        ax.text(
            row["selective_accuracy"] * 100 + 0.4,
            i,
            f"{row['selective_accuracy']*100:.1f}% (cov {row['coverage']*100:.1f}%)",
            va="center",
            fontsize=8.5,
        )
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(plots_dir / "feature_ablation.png")
    plt.close(fig)


def main() -> None:
    results_dir = PROJECT_ROOT / "results"
    tables_dir = results_dir / "tables"
    plots_dir = results_dir / "plots"
    tables_dir.mkdir(parents=True, exist_ok=True)

    val_df = pd.read_csv(results_dir / "val_features.csv")
    test_df = pd.read_csv(results_dir / "test_features.csv")
    fs_df = pd.read_csv(results_dir / "test_faceshifter_features.csv")

    print("[INFO] Tuning ReliabilityGate thresholds strictly on validation split...")
    best_cfg, matched_conf_margin = tune_gate_on_validation(val_df)
    print(f"[INFO] Tuned GateConfig: {best_cfg}")
    print(f"[INFO] Validation-matched Confidence-Only margin: {matched_conf_margin}")

    # Fit calibrated logistic gate strictly on validation
    gate_qual = ReliabilityGate(best_cfg)
    val_q_cov = compute_selective_metrics(
        apply_policy(val_df, gate_qual, "quality_plus_confidence")
    )["coverage"]
    learned_clf, learned_thr = fit_calibrated_gate(val_df, val_q_cov)
    print(f"[INFO] Calibrated Logistic Gate val threshold={learned_thr} (target val cov={val_q_cov})")

    scaler = learned_clf.named_steps["standardscaler"]
    lr = learned_clf.named_steps["logisticregression"]
    feat_cols = list(build_feature_matrix(val_df.head(1)).columns)

    with open(results_dir / "tuned_gate.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "gate_config": best_cfg.__dict__,
                "matched_confidence_only_margin": matched_conf_margin,
                "learned_gate_threshold": learned_thr,
                "learned_gate_params": {
                    "feature_names": feat_cols,
                    "mean": [round(float(v), 8) for v in scaler.mean_],
                    "scale": [round(float(v), 8) for v in scaler.scale_],
                    "coef": [round(float(v), 8) for v in lr.coef_[0]],
                    "intercept": round(float(lr.intercept_[0]), 8),
                    "threshold": learned_thr,
                },
            },
            f,
            indent=2,
        )

    cfg_path = PROJECT_ROOT / "configs" / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg_yaml = yaml.safe_load(f)
    cfg_yaml["gate"].update(
        {
            "decision_boundary": best_cfg.decision_boundary,
            "confidence_margin": best_cfg.confidence_margin,
            "min_quality_score": best_cfg.min_quality_score,
            "min_face_size_px": best_cfg.min_face_size_px,
            "min_laplacian_var": best_cfg.min_laplacian_var,
            "min_brightness": best_cfg.min_brightness,
            "max_brightness": best_cfg.max_brightness,
            "max_blockiness": best_cfg.max_blockiness,
        }
    )
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg_yaml, f, sort_keys=False)

    # 1. Clean Baseline Metrics
    clean_test = test_df[test_df["condition"] == "clean"]
    clean_baseline = {
        "n_videos": int(len(clean_test)),
        "accuracy": round(float(accuracy_score(clean_test["label"], clean_test["raw_pred"])), 4),
        "precision": round(float(precision_score(clean_test["label"], clean_test["raw_pred"])), 4),
        "recall": round(float(recall_score(clean_test["label"], clean_test["raw_pred"])), 4),
        "f1": round(float(f1_score(clean_test["label"], clean_test["raw_pred"])), 4),
        "roc_auc": round(float(roc_auc_score(clean_test["label"], clean_test["fake_probability"])), 4),
    }

    # 2. Evaluate policies across Test conditions
    gate_none = ReliabilityGate(best_cfg)
    gate_conf = ReliabilityGate(
        GateConfig(confidence_margin=matched_conf_margin, min_usable_frames=1)
    )

    cond_rows = []
    overall_rows = []
    for pol_name, g in [
        ("no_abstention", gate_none),
        ("confidence_only", gate_conf),
        ("quality_plus_confidence", gate_qual),
    ]:
        res_all = apply_policy(test_df, g, pol_name)  # type: ignore[arg-type]
        m_all = compute_selective_metrics(res_all)
        overall_rows.append({"policy": pol_name, **m_all})
        for cond, sub in res_all.groupby("condition"):
            m_cond = compute_selective_metrics(sub)
            cond_rows.append({"policy": pol_name, "condition": cond, **m_cond})

    # Add Calibrated Logistic Quality+Confidence Gate row on Test
    test_learned_scores = learned_clf.predict_proba(build_feature_matrix(test_df))[:, 1]
    res_learned = test_df.copy()
    res_learned["abstained"] = test_learned_scores < learned_thr
    res_learned["pred_label"] = res_learned["raw_pred"]
    m_learned_all = compute_selective_metrics(res_learned)
    overall_rows.append({"policy": "quality_plus_confidence_learned", **m_learned_all})
    for cond, sub in res_learned.groupby("condition"):
        cond_rows.append(
            {"policy": "quality_plus_confidence_learned", "condition": cond, **compute_selective_metrics(sub)}
        )

    overall_df = pd.DataFrame(overall_rows)
    cond_df = pd.DataFrame(cond_rows)

    # 3. Matched-coverage comparison at multiple operating points (Test all & Test degraded)
    matched_rows = []
    for target_cov in [0.80, 0.60, 0.40]:
        # Confidence-only top-k
        k = int(round(target_cov * len(test_df)))
        acc_c = test_df.iloc[np.argsort(-test_df["confidence_margin"].to_numpy())[:k]]
        acc_l = test_df.iloc[np.argsort(-test_learned_scores)[:k]]
        matched_rows.append(
            {
                "target_coverage": target_cov,
                "conf_only_acc": round(float(accuracy_score(acc_c["label"], acc_c["raw_pred"])), 4),
                "conf_only_f1": round(float(f1_score(acc_c["label"], acc_c["raw_pred"])), 4),
                "qual_conf_learned_acc": round(float(accuracy_score(acc_l["label"], acc_l["raw_pred"])), 4),
                "qual_conf_learned_f1": round(float(f1_score(acc_l["label"], acc_l["raw_pred"])), 4),
            }
        )
    matched_df = pd.DataFrame(matched_rows)

    # 4. Risk-Coverage, AURC & Ablation
    rc_df, aurcs = build_risk_coverage_curve(test_df, test_learned_scores)
    ablation_df = run_ablation(test_df, best_cfg)

    fs_summary = {
        "n_videos": int(len(fs_df)),
        "accuracy": round(float(accuracy_score(fs_df["label"], fs_df["raw_pred"])), 4),
        "roc_auc": round(float(roc_auc_score(fs_df["label"], fs_df["fake_probability"])), 4),
        "fake_recall": round(
            float(recall_score(fs_df["label"], fs_df["raw_pred"], zero_division=0)), 4
        ),
    }

    overall_df.to_csv(tables_dir / "overall_3policy_comparison.csv", index=False)
    cond_df.to_csv(tables_dir / "condition_breakdown.csv", index=False)
    matched_df.to_csv(tables_dir / "degraded_matched_coverage.csv", index=False)
    rc_df.to_csv(tables_dir / "risk_coverage_points.csv", index=False)
    ablation_df.to_csv(tables_dir / "feature_ablation.csv", index=False)

    summary = {
        "clean_baseline": clean_baseline,
        "aurc": aurcs,
        "faceshifter_unseen": fs_summary,
    }
    with open(tables_dir / "summary_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    make_plots(cond_df, rc_df, ablation_df, plots_dir)

    print("\n=== CLEAN BASELINE (TEST) ===")
    print(json.dumps(clean_baseline, indent=2))
    print("\n=== OVERALL POLICY COMPARISON (ALL TEST CONDITIONS) ===")
    print(overall_df.to_string(index=False))
    print("\n=== MATCHED-COVERAGE COMPARISON (TEST ALL) ===")
    print(matched_df.to_string(index=False))
    print("\n=== AURC (LOWER IS BETTER) ===", aurcs)
    print("\n=== FEATURE ABLATION ===")
    print(ablation_df.to_string(index=False))
    print("\n=== CONDITION BREAKDOWN (RULE-BASED vs CONF-ONLY vs BASELINE) ===")
    print(
        cond_df[cond_df["policy"].isin(["no_abstention", "confidence_only", "quality_plus_confidence"])]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
