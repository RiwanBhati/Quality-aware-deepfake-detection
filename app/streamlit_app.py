"""Streamlit dashboard for Quality-Aware Deepfake Detection (QAD-SD)."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.degradation import DEGRADATIONS, degrade_video
from src.pipeline import QADSDPipeline
from src.reliability_gate import GateConfig, ReliabilityGate

st.set_page_config(
    page_title="QAD-SD: Quality-Aware Deepfake Detection",
    page_icon="🛡️",
    layout="wide",
)

# Hide Streamlit's file uploader size/instructions line completely
st.markdown(
    """
    <style>
    [data-testid="stFileUploaderDropzoneInstructions"] {
        display: none !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_pipeline() -> QADSDPipeline:
    return QADSDPipeline(config_path="configs/config.yaml")


def render_decision_banner(decision: str, explanation: str) -> None:
    if decision == "REAL":
        st.success(f"### Final Decision: REAL\n{explanation}")
    elif decision == "FAKE":
        st.error(f"### Final Decision: FAKE\n{explanation}")
    else:
        st.warning(f"### Final Decision: INSUFFICIENT EVIDENCE\n{explanation}")


def tab_live_analysis() -> None:
    st.subheader("Single-Video Quality-Aware Analysis")
    pipeline = load_pipeline()

    col_left, col_right = st.columns([1, 1.3], gap="large")

    with col_left:
        source_mode = st.radio(
            "Input source",
            ["Upload a video", "Pick from FF++ Test samples"],
            horizontal=True,
        )

        video_path: Path | None = None
        tmp_upload_path: Path | None = None

        if source_mode == "Upload a video":
            uploaded = st.file_uploader(
                "Upload video (.mp4, .avi, .mov, .mkv, .webm)",
                type=["mp4", "avi", "mov", "mkv", "webm"],
            )
            if uploaded is not None:
                suffix = Path(uploaded.name).suffix or ".mp4"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uploaded.read())
                    tmp_upload_path = Path(tmp.name)
                video_path = tmp_upload_path
        else:
            manifest_file = PROJECT_ROOT / "data" / "manifests" / "test_manifest.csv"
            sample_dir = PROJECT_ROOT / "samples"
            options = {}
            if manifest_file.exists():
                mdf = pd.read_csv(manifest_file)
                clean_df = mdf[mdf["condition"] == "clean"]
                clean_rows = pd.concat(
                    [g.head(8) for _, g in clean_df.groupby("method", sort=False)],
                    ignore_index=True,
                )
                options = {
                    f"[{r['label_name']} | {r['method']}] {Path(r['eval_path']).name}": PROJECT_ROOT / r["eval_path"]
                    for _, r in clean_rows.iterrows()
                    if (PROJECT_ROOT / r["eval_path"]).exists()
                }
            if not options and sample_dir.exists():
                options = {
                    p.name: p for p in sorted(sample_dir.glob("*.mp4"))
                }
            if options:
                choice = st.selectbox("Select a held-out FF++ Test video", list(options.keys()))
                video_path = options[choice]
            else:
                st.info("No local FF++ sample videos found. Upload a video above.")

        policy_options = [
            "quality_plus_confidence_learned",
            "quality_plus_confidence",
            "confidence_only",
            "no_abstention",
        ]
        if pipeline.gate.learned_params is None:
            policy_options.remove("quality_plus_confidence_learned")

        policy = st.selectbox(
            "Decision policy",
            policy_options,
            format_func=lambda x: {
                "quality_plus_confidence_learned": "Quality + Confidence (Calibrated Logistic Gate)",
                "quality_plus_confidence": "Quality + Confidence (Rule-Based QAD-SD)",
                "confidence_only": "Confidence-Only Abstention (Baseline 2)",
                "no_abstention": "No Abstention (Binary Baseline 1)",
            }[x],
        )

        sim_deg = st.selectbox(
            "Optional live degradation test (for demo)",
            list(DEGRADATIONS.keys()),
            format_func=lambda k: f"{k} — {DEGRADATIONS[k].description}",
        )

        run_btn = st.button("Run QAD-SD Analysis", type="primary", use_container_width=True)

        if video_path is not None and video_path.exists():
            st.video(str(video_path))

    with col_right:
        if not run_btn:
            st.info("Select or upload a video and click **Run QAD-SD Analysis**.")
            return
        if video_path is None or not video_path.exists():
            st.error("Please provide a valid video file first.")
            return

        with st.spinner("Sampling frames, detecting faces, assessing quality, and running Xception..."):
            active_path = video_path
            if sim_deg != "clean":
                deg_tmp = Path(tempfile.gettempdir()) / f"qadsd_demo_{sim_deg}_{video_path.name}"
                active_path = degrade_video(video_path, deg_tmp, sim_deg, overwrite=True)

            # Run full stages 1-6 once, then preview all 3 policies too
            meta = pipeline.video_input.validate_and_load(active_path)
            sampled = pipeline.frame_sampler.sample(meta.path)
            faces = pipeline.face_processor.process_frames(sampled.frames_rgb, sampled.frame_indices)
            quality = pipeline.quality_analyzer.analyze_video(faces.items)
            frame_probs = pipeline.detector.predict_frames(faces.items)
            agg = pipeline.aggregator.aggregate(frame_probs)
            decision = pipeline.gate.decide(agg, quality, policy=policy)  # type: ignore[arg-type]

        render_decision_banner(decision.decision, decision.explanation)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Raw P(FAKE)", f"{agg.fake_probability:.3f}")
        m2.metric("Quality Score", f"{quality.quality_score:.2f}", delta=quality.quality_level, delta_color="off")
        m3.metric("Usable Faces", f"{faces.usable_count} / {faces.sampled_count}")
        m4.metric("Confidence Margin", f"{agg.confidence_margin:.3f}")

        st.markdown("#### Visual Quality Indicators (vs. Validation-Tuned Thresholds)")
        gcfg: GateConfig = pipeline.gate.config
        q_table = pd.DataFrame(
            [
                {
                    "Indicator": "Face Resolution (min side)",
                    "Measured": f"{quality.face_size_px:.1f} px",
                    "Threshold": f">= {gcfg.min_face_size_px:.1f} px",
                    "Status": "PASS" if quality.face_size_px >= gcfg.min_face_size_px else "LOW",
                },
                {
                    "Indicator": "Blur (Laplacian Variance)",
                    "Measured": f"{quality.laplacian_var:.1f}",
                    "Threshold": f">= {gcfg.min_laplacian_var:.1f}",
                    "Status": "PASS" if quality.laplacian_var >= gcfg.min_laplacian_var else "LOW",
                },
                {
                    "Indicator": "Brightness (Mean Luminance)",
                    "Measured": f"{quality.brightness_mean:.1f}",
                    "Threshold": f"{gcfg.min_brightness:.0f} – {gcfg.max_brightness:.0f}",
                    "Status": "PASS"
                    if gcfg.min_brightness <= quality.brightness_mean <= gcfg.max_brightness
                    else "OUT OF RANGE",
                },
                {
                    "Indicator": "Compression Proxy (8x8 Blockiness)",
                    "Measured": f"{quality.blockiness:.3f}",
                    "Threshold": f"<= {gcfg.max_blockiness:.2f}",
                    "Status": "PASS" if quality.blockiness <= gcfg.max_blockiness else "HIGH ARTIFACT",
                },
            ]
        )
        st.dataframe(q_table, use_container_width=True, hide_index=True)

        # Show side-by-side comparison across all policies on this video
        st.markdown("#### Policy Comparison on This Video")
        pol_rows = []
        compare_list = [
            ("no_abstention", "No Abstention"),
            ("confidence_only", f"Confidence-Only (margin={gcfg.confidence_margin:.2f})"),
            ("quality_plus_confidence", "Quality + Confidence (Rule Gate)"),
        ]
        if pipeline.gate.learned_params is not None:
            compare_list.append(
                ("quality_plus_confidence_learned", "Quality + Confidence (Calibrated Logistic)")
            )

        cmp_gate = ReliabilityGate(gcfg, learned_params=pipeline.gate.learned_params)
        for p_name, label in compare_list:
            d_other = cmp_gate.decide(agg, quality, policy=p_name)  # type: ignore[arg-type]
            pol_rows.append(
                {
                    "Policy": label,
                    "Decision": d_other.decision,
                    "Abstained": d_other.abstained,
                    "Reason": "; ".join(d_other.reasons) if d_other.reasons else "Accepted",
                }
            )
        st.dataframe(pd.DataFrame(pol_rows), use_container_width=True, hide_index=True)

        if faces.items:
            st.markdown("#### Sampled Face Crops & Per-Frame Scores")
            cols = st.columns(min(5, len(faces.items)))
            for i, (item, fq, fp) in enumerate(
                zip(faces.items[:5], quality.per_frame[:5], frame_probs[:5])
            ):
                with cols[i]:
                    st.image(
                        item.model_crop_rgb,
                        caption=f"F#{item.frame_index} | P={fp:.2f} | Q={fq.quality_score:.2f}",
                        use_container_width=True,
                    )

        report_dict = {
            "video": meta.to_dict(),
            "sampled_frames": faces.sampled_count,
            "usable_faces": faces.usable_count,
            "quality": quality.to_dict(),
            "prediction": agg.to_dict(),
            "gate": decision.to_dict(),
        }
        st.download_button(
            "Download JSON Report",
            data=json.dumps(report_dict, indent=2),
            file_name=f"{Path(meta.filename).stem}_qadsd_report.json",
            mime="application/json",
        )


def tab_experiments() -> None:
    st.subheader("Experimental Evaluation (Held-Out FF++ C23 Test Split)")
    tables_dir = PROJECT_ROOT / "results" / "tables"
    plots_dir = PROJECT_ROOT / "results" / "plots"

    summary_file = tables_dir / "summary_metrics.json"
    if not summary_file.exists():
        st.info("Experimental tables are not generated yet. Run `scripts/tune_and_evaluate.py` first.")
        return

    with open(summary_file, "r", encoding="utf-8") as f:
        summary = json.load(f)

    cb = summary["clean_baseline"]
    aurc = summary["aurc"]
    st.markdown("#### 1. Clean Test Baseline (Xception, No Abstention)")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Videos", cb["n_videos"])
    c2.metric("Accuracy", f"{cb['accuracy']*100:.2f}%")
    c3.metric("F1 Score", f"{cb['f1']*100:.2f}%")
    c4.metric("ROC-AUC", f"{cb['roc_auc']:.4f}")
    c5.metric("AURC (Q+C vs Conf)", f"{aurc['aurc_quality_plus_confidence']:.4f} vs {aurc['aurc_confidence_only']:.4f}")

    st.markdown("#### 2. Three-Policy Comparison (All Conditions)")
    st.dataframe(pd.read_csv(tables_dir / "overall_3policy_comparison.csv"), use_container_width=True, hide_index=True)

    st.markdown("#### 3. Matched-Coverage Comparison on Degraded Videos")
    st.dataframe(pd.read_csv(tables_dir / "degraded_matched_coverage.csv"), use_container_width=True, hide_index=True)

    st.markdown("#### 4. Per-Condition Breakdown")
    st.dataframe(pd.read_csv(tables_dir / "condition_breakdown.csv"), use_container_width=True, hide_index=True)

    st.markdown("#### 5. Quality Feature Ablation")
    st.dataframe(pd.read_csv(tables_dir / "feature_ablation.csv"), use_container_width=True, hide_index=True)

    st.markdown("#### 6. Plots")
    p1, p2 = st.columns(2)
    for col, fname in [
        (p1, "degradation_accuracy_comparison.png"),
        (p2, "risk_coverage_curve.png"),
    ]:
        fpath = plots_dir / fname
        if fpath.exists():
            col.image(str(fpath), use_container_width=True)

    p3, p4 = st.columns(2)
    for col, fname in [
        (p3, "coverage_by_condition.png"),
        (p4, "feature_ablation.png"),
    ]:
        fpath = plots_dir / fname
        if fpath.exists():
            col.image(str(fpath), use_container_width=True)


def main() -> None:
    st.title("QAD-SD: Quality-Aware Deepfake Detection")
    st.caption(
        "Quality-Conditioned Selective Prediction Framework (REAL / FAKE / INSUFFICIENT EVIDENCE)"
    )
    t1, t2 = st.tabs(["Live Video Analysis", "Experimental Benchmark & Plots"])
    with t1:
        tab_live_analysis()
    with t2:
        tab_experiments()


if __name__ == "__main__":
    main()
