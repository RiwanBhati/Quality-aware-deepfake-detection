"""Build the formatted BTech 5th Semester academic Word report (.docx)."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top=80, bottom=80, left=120, right=120) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, color: str = "CBD5E1") -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{color}"/>'
        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="1E3A8A"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def add_page_number_footer(section) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r1 = p.add_run("QAD-SD Project Report  |  Page ")
    r1.font.name = "Calibri"
    r1.font.size = Pt(9)
    r1.font.color.rgb = RGBColor(100, 116, 139)

    fld = parse_xml(r'<w:fldSimple %s w:instr="PAGE"/>' % nsdecls("w"))
    p._p.append(fld)


def add_heading(doc: docx.Document, text: str, level: int = 1) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14 if level == 1 else 10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.font.name = "Calibri"
    run.font.bold = True
    if level == 1:
        run.font.size = Pt(15)
        run.font.color.rgb = RGBColor(30, 58, 138)
        # Subtle bottom accent line on H1
        pBdr = parse_xml(
            f'<w:pBdr {nsdecls("w")}>'
            f'<w:bottom w:val="single" w:sz="8" w:space="3" w:color="2563EB"/>'
            f"</w:pBdr>"
        )
        p._p.get_or_add_pPr().append(pBdr)
    elif level == 2:
        run.font.size = Pt(12.5)
        run.font.color.rgb = RGBColor(15, 23, 42)
    else:
        run.font.size = Pt(11)
        run.font.color.rgb = RGBColor(51, 65, 85)


def add_body(doc: docx.Document, text: str, bold_prefix: str = "") -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.font.name = "Calibri"
        rb.font.size = Pt(11)
        rb.font.bold = True
        rb.font.color.rgb = RGBColor(15, 23, 42)
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(11)
    r.font.color.rgb = RGBColor(30, 41, 59)


def add_bullet(doc: docx.Document, bold_lead: str, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.15
    if bold_lead:
        rb = p.add_run(bold_lead)
        rb.font.name = "Calibri"
        rb.font.size = Pt(10.5)
        rb.font.bold = True
        rb.font.color.rgb = RGBColor(15, 23, 42)
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(10.5)
    r.font.color.rgb = RGBColor(30, 41, 59)


def add_callout(doc: docx.Document, title: str, text: str, bg: str = "EFF6FF") -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    set_cell_shading(cell, bg)
    set_cell_margins(cell, top=110, bottom=110, left=160, right=160)
    tcPr = cell._tc.get_or_add_tcPr()
    borders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:left w:val="single" w:sz="18" w:space="0" w:color="2563EB"/>'
        f'<w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/>'
        f"</w:tcBorders>"
    )
    tcPr.append(borders)
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(2)
    rt = p.add_run(title + "\n")
    rt.font.name = "Calibri"
    rt.font.size = Pt(10.5)
    rt.font.bold = True
    rt.font.color.rgb = RGBColor(30, 58, 138)
    rb = p.add_run(text)
    rb.font.name = "Calibri"
    rb.font.size = Pt(10)
    rb.font.color.rgb = RGBColor(30, 41, 59)
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def add_styled_table(
    doc: docx.Document,
    caption: str,
    headers: Sequence[str],
    rows: Iterable[Sequence[str]],
) -> None:
    cap = doc.add_paragraph()
    cap.paragraph_format.space_before = Pt(6)
    cap.paragraph_format.space_after = Pt(3)
    cap.paragraph_format.keep_with_next = True
    rc = cap.add_run(caption)
    rc.font.name = "Calibri"
    rc.font.size = Pt(10)
    rc.font.bold = True
    rc.font.color.rgb = RGBColor(51, 65, 85)

    tbl = doc.add_table(rows=1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(tbl)

    hdr_cells = tbl.rows[0].cells
    for i, h in enumerate(headers):
        set_cell_shading(hdr_cells[i], "1E3A8A")
        set_cell_margins(hdr_cells[i], top=75, bottom=75, left=90, right=90)
        p = hdr_cells[i].paragraphs[0]
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h)
        r.font.name = "Calibri"
        r.font.size = Pt(9.5)
        r.font.bold = True
        r.font.color.rgb = RGBColor(255, 255, 255)

    for r_idx, row_vals in enumerate(rows):
        row_cells = tbl.add_row().cells
        bg = "F8FAFC" if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(row_vals):
            set_cell_shading(row_cells[c_idx], bg)
            set_cell_margins(row_cells[c_idx], top=65, bottom=65, left=90, right=90)
            p = row_cells[c_idx].paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(val))
            r.font.name = "Calibri"
            r.font.size = Pt(9.5)
            r.font.color.rgb = RGBColor(30, 41, 59)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def add_figure(doc: docx.Document, img_path: Path, caption: str, width_in: float = 6.2) -> None:
    if not img_path.exists():
        add_body(doc, f"[Missing figure: {img_path}]")
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(img_path), width=Inches(width_in))

    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.paragraph_format.space_after = Pt(8)
    rc = cp.add_run(caption)
    rc.font.name = "Calibri"
    rc.font.size = Pt(9.5)
    rc.font.italic = True
    rc.font.color.rgb = RGBColor(71, 85, 105)


def build_report() -> Path:
    doc = docx.Document()

    # Page margins
    for sec in doc.sections:
        sec.top_margin = Inches(0.85)
        sec.bottom_margin = Inches(0.85)
        sec.left_margin = Inches(0.9)
        sec.right_margin = Inches(0.9)
        sec.different_first_page_header_footer = True
        add_page_number_footer(sec)

    # ---------------- TITLE PAGE ----------------
    for _ in range(3):
        doc.add_paragraph()

    p_tag = doc.add_paragraph()
    p_tag.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_tag = p_tag.add_run("B.Tech. Semester V — Minor Project Report (PRJ-1)")
    r_tag.font.name = "Calibri"
    r_tag.font.size = Pt(12)
    r_tag.font.bold = True
    r_tag.font.color.rgb = RGBColor(37, 99, 235)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(10)
    p_title.paragraph_format.space_after = Pt(8)
    r_title = p_title.add_run(
        "Quality-Aware Deepfake Detection Using\nQuality-Conditioned Selective Prediction (QAD-SD)"
    )
    r_title.font.name = "Calibri"
    r_title.font.size = Pt(22)
    r_title.font.bold = True
    r_title.font.color.rgb = RGBColor(15, 23, 42)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(28)
    r_sub = p_sub.add_run(
        "Three-Way Video Deepfake Analysis (REAL / FAKE / INSUFFICIENT EVIDENCE)\n"
        "with Controlled Degradation Testing on FaceForensics++ (C23)"
    )
    r_sub.font.name = "Calibri"
    r_sub.font.size = Pt(12)
    r_sub.font.color.rgb = RGBColor(71, 85, 105)

    add_styled_table(
        doc,
        "",
        ["Project Details", "Information"],
        [
            ("Project Short Name", "QAD-SD (Quality-Aware Deepfake – Selective Decision)"),
            ("Submitted By", "[Your Name]  |  Roll No.: [Your Roll Number]"),
            ("Program & Semester", "B.Tech (Computer Science & Engineering), 5th Semester"),
            ("Project Guide", "[Faculty Guide Name, Designation]"),
            ("Institution", "[Department & University / College Name]"),
            ("Compute Environment", "College DGX Cluster (NVIDIA H200 MIG 2g.35gb, 35 GB VRAM)"),
            ("Date", "December 2026"),
        ],
    )
    doc.add_page_break()

    # ---------------- 1. ABSTRACT ----------------
    add_heading(doc, "Abstract", level=1)
    add_body(
        doc,
        "Most video deepfake detection models are forced to output a binary label—REAL or FAKE—even when "
        "an input video has lost important visual evidence due to heavy social-media compression, blur, poor lighting, "
        "or very small face size. Under such degradations, convolutional neural networks often produce wrong answers "
        "while still reporting high confidence scores. This project presents QAD-SD (Quality-Conditioned Selective Prediction), "
        "a prototype video analysis pipeline that pairs a pretrained Xception deepfake classifier (trained on FaceForensics++ C23) "
        "with a lightweight visual-quality analyzer and a selective decision gate. Instead of forcing a binary guess on damaged inputs, "
        "the system returns one of three outcomes: REAL, FAKE, or INSUFFICIENT EVIDENCE, along with a plain explanation."
    )
    add_body(
        doc,
        "To avoid data leakage, we kept the 720 training identities untouched and used only the official FaceForensics++ C23 "
        "validation split (140 identities) for tuning thresholds and the held-out test split (140 real + 140 fake across Deepfakes, "
        "Face2Face, FaceSwap, and NeuralTextures) across seven conditions: clean plus six controlled ffmpeg degradations "
        "(CRF-36 and CRF-42 compression, moderate and strong Gaussian blur, 0.25x downscaling, and low-light darkening; 1,960 test clips total). "
        "On clean test videos, the baseline Xception detector achieved 92.86% accuracy (ROC-AUC 0.9852), but dropped to 66.43% overall across "
        "all seven conditions and 52.50% on strong blur. By comparing four policies—No Abstention, Confidence-Only abstention, Rule-Based Quality+Confidence, "
        "and a Validation-Calibrated Logistic Gate—we found that a calibrated combination of quality indicators and classifier confidence improves "
        "selective accuracy from 66.43% to 92.82% (F1 94.04%) at 18.47% coverage, beating Confidence-Only (91.54% accuracy at 19.90% coverage) "
        "and lowering the Area Under the Risk–Coverage Curve (AURC) from 0.2159 to 0.2092. An ablation study also showed that measuring "
        "8x8 macroblock compression on unresized face crops prevents a 5.77% drop in selective accuracy."
    )

    # ---------------- 2. INTRODUCTION ----------------
    add_heading(doc, "1. Introduction", level=1)
    add_heading(doc, "1.1 Motivation and Background", level=2)
    add_body(
        doc,
        "Face-swapping and facial reenactment tools have made manipulated videos easy to generate and share online. "
        "Deepfake detectors trained on benchmark datasets generally perform well when test videos have sharp faces, clear lighting, "
        "and standard encoding settings. In real-world sharing, however, videos rarely stay clean. People re-upload clips on messaging apps "
        "and social platforms, screen-record them, crop or resize them, or film in dim rooms. Each step removes fine skin textures and "
        "blending boundaries that detectors rely on."
    )
    add_body(
        doc,
        "A practical problem occurs when a binary classifier keeps giving a high probability score on a ruined video. A user sees a "
        "confident number like 0.92 FAKE or 0.08 REAL and assumes the model had strong visual proof, even when the face was barely "
        "visible or heavily blocked by H.264 compression."
    )

    add_heading(doc, "1.2 Problem Statement", level=2)
    add_body(
        doc,
        "Standard binary detectors cannot say \"I do not have enough clean visual evidence to decide.\" The central question of this "
        "project is: how can a video deepfake detection system measure face-level visual quality alongside model confidence to accept "
        "reliable predictions and abstain (return INSUFFICIENT EVIDENCE) when visual evidence is too degraded?"
    )

    add_heading(doc, "1.3 Aim and Objectives", level=2)
    add_bullet(doc, "Frame sampling and face extraction: ", "Read an input video, sample 10 representative frames, and crop faces cleanly.")
    add_bullet(doc, "Pretrained inference: ", "Run a pretrained Xception face classifier without training a large CNN from scratch.")
    add_bullet(doc, "Visual quality measurement: ", "Compute face pixel resolution, blur (Laplacian variance), brightness, and 8x8 compression blockiness.")
    add_bullet(doc, "Selective decision policy: ", "Tune quality and confidence rules strictly on validation data to return REAL, FAKE, or INSUFFICIENT EVIDENCE.")
    add_bullet(doc, "Honest benchmarking: ", "Compare No Abstention, Confidence-Only abstention, and Quality+Confidence under controlled degradations.")
    add_bullet(doc, "Interactive prototype: ", "Present per-frame scores, quality checks, explanations, and experiment plots in a Streamlit app.")

    # ---------------- 3. RELATED WORK ----------------
    add_heading(doc, "2. Related Work", level=1)
    add_body(
        doc,
        "FaceForensics++ (Rossler et al., 2019) introduced a large benchmark of real YouTube videos paired with manipulated versions "
        "from methods such as Deepfakes, Face2Face, FaceSwap, and NeuralTextures at multiple compression levels (raw, C23, and C40). "
        "In that benchmark, XceptionNet (Chollet, 2017)—which replaces standard convolutions with depthwise separable convolutions—became "
        "a widely used baseline because it captures subtle spatial manipulation artifacts efficiently. Open benchmarks such as DeepfakeBench "
        "provide standardized checkpoints trained on FaceForensics++ C23."
    )
    add_body(
        doc,
        "Research in selective classification (predicting with a reject option) studies how models should abstain when error risk is high. "
        "The simplest selective method is Confidence-Only abstention, which rejects predictions close to the 0.50 decision boundary. "
        "However, neural networks are often poorly calibrated under out-of-distribution visual distortions. Prior work on quality-aware "
        "biometrics and compression-aware forensics notes that visual quality indicators can flag unreliable inputs. In this project, we do not "
        "claim to invent quality-aware detection; rather, we build and experimentally evaluate a reproducible three-way selective pipeline "
        "and test directly whether quality features improve over a Confidence-Only baseline at matched coverage."
    )

    # ---------------- 4. DATASET & EDA ----------------
    add_heading(doc, "3. Dataset and Exploratory Data Analysis (EDA)", level=1)
    add_heading(doc, "3.1 Dataset Selection and Split Hygiene", level=2)
    add_body(
        doc,
        "We used the FaceForensics++ (C23) dataset hosted on Hugging Face (bitmind/FaceForensicsC23), which contains 1,000 real videos "
        "and 6,000 manipulated MP4 videos compressed at H.264 Constant Rate Factor 23. Because the pretrained DeepfakeBench Xception "
        "checkpoint (weights/xception_best.pth) was trained on the official 720 FF++ training identities across the four core manipulation "
        "types (Deepfakes, Face2Face, FaceSwap, NeuralTextures), evaluating or tuning thresholds on those 720 videos would cause data leakage."
    )
    add_body(
        doc,
        "To avoid leakage and stay within the 48 GB available disk limit on the cluster, we read the remote ZIP central directory via HTTP Range "
        "requests and downloaded only the official Validation (140 source IDs) and Test (140 source IDs) splits (1,680 videos total, 2.66 GiB). "
        "From these splits, we built class-balanced manifests (50% REAL, 50% FAKE evenly divided across the 4 core methods) and kept FaceShifter "
        "(an unseen manipulation method not included in Xception's training set) in a separate manifest."
    )

    add_styled_table(
        doc,
        "Table 1: Balanced Dataset Split and Controlled Degradation Breakdown",
        ["Split", "Source", "Clean Videos", "Degraded Conditions (6 types)", "Total Clips Evaluated"],
        [
            ("Validation", "FF++ val.json (140 IDs)", "280 (140 Real + 140 Fake)", "138/cond x 6 = 828 (70 Real + 68 Fake each)", "1,108"),
            ("Test (Core)", "FF++ test.json (140 IDs)", "280 (140 Real + 140 Fake)", "280/cond x 6 = 1,680 (140 Real + 140 Fake each)", "1,960"),
            ("Test (Unseen)", "FF++ test.json (FaceShifter)", "280 (140 Real + 140 FaceShifter)", "None (clean unseen-method check)", "280"),
        ],
    )

    add_heading(doc, "3.2 Controlled Video Degradations", level=2)
    add_body(
        doc,
        "Using ffmpeg (libx264), we generated six degraded versions of each validation and test source video while keeping every degraded copy "
        "strictly inside the same split as its source video: (1) comp_crf36 (CRF 36 social-media style compression), (2) comp_crf42 (severe CRF 42 "
        "compression), (3) blur_mod (Gaussian blur sigma=2.0), (4) blur_sev (strong Gaussian blur sigma=4.0), (5) lowres_sev (0.25x spatial downscaling), "
        "and (6) dark_sev (0.28x luminance darkening). Inspecting 40 clean test clips showed source resolutions between 586x480 and 1920x1080, "
        "frame rates from 24.0 to 30.0 FPS, and durations from 10.6 s to 50.8 s (mean 18.2 s)."
    )

    add_heading(doc, "3.3 Exploratory Data Analysis Findings", level=2)
    add_body(
        doc,
        "Before designing the final gate thresholds, we examined how our four quality measurements and Xception's prediction behavior "
        "changed across conditions (Table 2 and Figure 1). Every degradation produced a clear, physically consistent shift in its corresponding metric: "
        "median face width dropped from 123.0 px (clean) to 30.0 px under lowres_sev; Laplacian sharpness dropped from 56.9 to 5.9 under blur_sev; "
        "median brightness dropped from 124.5 to 22.2 under dark_sev; and 8x8 blockiness rose from 0.004 (clean) to 0.101 (CRF-36) and 0.244 (CRF-42)."
    )

    add_styled_table(
        doc,
        "Table 2: Exploratory Summary on Test Split (n = 280 per condition; medians shown for quality features)",
        ["Condition", "Acc (%)", "Real Acc (%)", "Fake Recall (%)", "Face px", "Blur (Lap)", "Bright", "Blockiness", "High-Conf Errors*"],
        [
            ("clean", "92.9%", "90.0%", "95.7%", "123.0", "56.9", "124.5", "0.004", "4"),
            ("comp_crf36", "71.8%", "84.3%", "59.3%", "123.5", "39.9", "124.1", "0.101", "23"),
            ("comp_crf42", "60.7%", "83.6%", "37.9%", "123.0", "34.0", "124.0", "0.244", "40"),
            ("blur_mod", "63.6%", "28.6%", "98.6%", "124.0", "10.9", "123.3", "0.027", "20"),
            ("blur_sev", "52.5%", "5.7%", "99.3%", "124.5", "5.9", "122.6", "0.020", "38"),
            ("lowres_sev", "62.1%", "37.1%", "87.1%", "30.0", "5.2", "125.6", "0.000", "21"),
            ("dark_sev", "61.4%", "29.3%", "93.6%", "124.8", "3.9", "22.2", "0.218", "17"),
        ],
    )
    add_body(doc, "*High-Conf Errors = number of videos (out of 280) where confidence margin >= 0.30 (P >= 0.80 or <= 0.20) yet prediction was wrong.")

    add_figure(
        doc,
        PROJECT_ROOT / "results" / "plots" / "eda_quality_distributions.png",
        "Figure 1: Distributions of the four visual quality metrics across clean and six degraded test conditions (n = 1,960).",
        width_in=6.2,
    )

    add_callout(
        doc,
        "Key EDA Insight — Asymmetric Failure Modes & Overconfident Errors:",
        "Xception did not fail randomly when degraded; it failed in two opposite directions (Figure 2). Under blur, low resolution, and darkness, "
        "skin textures look smooth, causing Xception to classify real faces as FAKE (Real Accuracy collapsed to 5.7% on blur_sev while Fake Recall stayed 99.3%). "
        "Under heavy H.264 compression (CRF-42), blending artifacts are erased, causing Xception to misclassify fake videos as REAL (Fake Recall fell to 37.9%). "
        "Meanwhile, overconfident errors (margin >= 0.30 and wrong) jumped from 4 on clean videos to 40 on CRF-42 and 38 on strong blur."
    )

    add_figure(
        doc,
        PROJECT_ROOT / "results" / "plots" / "eda_bias_and_errors.png",
        "Figure 2: Left — False-fake bias under blur/darkness vs. false-real bias under compression. Right — Overconfident error counts by condition.",
        width_in=6.2,
    )

    # ---------------- 5. METHODOLOGY & ARCHITECTURE ----------------
    add_heading(doc, "4. Methodology and System Architecture", level=1)
    add_body(
        doc,
        "The QAD-SD system processes each video through eight modular Python stages under src/. Splitting the pipeline into single-purpose modules "
        "makes the decision process easy to inspect, test, and swap."
    )

    add_figure(
        doc,
        PROJECT_ROOT / "results" / "plots" / "system_architecture.png",
        "Figure 3: Eight-stage QAD-SD pipeline combining face-level quality analysis, Xception inference, and selective gating.",
        width_in=6.3,
    )

    add_heading(doc, "4.1 Stages 1–3: Ingestion, Sampling, and Face Preprocessing", level=2)
    add_bullet(doc, "1. VideoInput (src/video_input.py): ", "Validates extension (.mp4, .avi, .mov, .mkv, .webm) and decodes metadata (FPS, resolution, frame count, duration).")
    add_bullet(doc, "2. FrameSampler (src/frame_sampler.py): ", "Extracts N = 10 uniformly spaced RGB frames across the full video duration.")
    add_bullet(doc, "3. FaceProcessor (src/face_processor.py): ", "Uses MTCNN (facenet-pytorch, confidence >= 0.90) to select the largest face per frame. "
               "It saves both the unresized tight face box (for exact pixel size, brightness, and compression blockiness) and a 1.3x padded square crop "
               "resized to 256x256 (matching DeepfakeBench's Xception training setup). Frames without a face are skipped and logged.")

    add_heading(doc, "4.2 Stage 4: Visual Quality Assessment (src/quality_analyzer.py)", level=2)
    add_body(doc, "For each detected face crop, four interpretable quality indicators are measured and aggregated across the video using medians:")
    add_bullet(doc, "Face Resolution (face_size_px): ", "Minimum of tight box width and height in pixels (normalized against 120 px reference).")
    add_bullet(doc, "Blur (laplacian_var): ", "Variance of the 2D Laplacian on the grayscale 256x256 model crop (normalized against 100.0 reference).")
    add_bullet(doc, "Brightness (brightness_mean): ", "Mean grayscale intensity (0–255) on the tight crop; scores 1.0 in [60, 200] and tapers toward 0 outside.")
    add_bullet(doc, "Compression Blockiness (blockiness): ", "Ratio of pixel gradient jumps at modulo-8 macroblock boundaries versus interior pixels, minus 1.0. "
               "During validation testing, we discovered that computing blockiness after resizing to 256x256 stretches macroblocks away from multiples of 8 "
               "(washing out CRF-42 to ~0.011). Computing blockiness on the unresized tight crop using original frame offsets (x1, y1) preserved the 8x8 grid "
               "and separated clean (0.004) from CRF-36 (0.101) and CRF-42 (0.244).")
    add_body(
        doc,
        "To ensure one severe flaw cannot be hidden by three normal indicators, the normalized scores (s_res, s_blur, s_bright, s_block) "
        "are combined using a bottleneck-aware formula: Q = 0.60 * (0.28*s_res + 0.32*s_blur + 0.20*s_bright + 0.20*s_block) + 0.40 * min(s_res, s_blur, s_bright, s_block)."
    )

    add_heading(doc, "4.3 Stages 5–6: Deepfake Inference and Aggregation", level=2)
    add_body(
        doc,
        "DeepfakeDetector (src/deepfake_detector.py) loads DeepfakeBench's Xception architecture (src/xception_backbone.py) with weights/xception_best.pth "
        "(strict=True), normalizing RGB crops with mean = [0.5, 0.5, 0.5] and std = [0.5, 0.5, 0.5]. PredictionAggregator averages valid frame fake probabilities "
        "into a video-level score P(FAKE) and computes confidence_margin = |P(FAKE) - 0.5|."
    )

    add_heading(doc, "4.4 Stages 7–8: Selective Decision Policies and Reporting", level=2)
    add_body(
        doc,
        "To answer whether visual quality truly adds value beyond classifier uncertainty, ReliabilityGate (src/reliability_gate.py) and our evaluation script "
        "compare four decision policies:"
    )
    add_bullet(doc, "1. No Abstention (Baseline): ", "Always outputs REAL (P < 0.5) or FAKE (P >= 0.5) at 100% coverage.")
    add_bullet(doc, "2. Confidence-Only Abstention: ", "Abstains (INSUFFICIENT EVIDENCE) whenever |P(FAKE) - 0.5| < margin.")
    add_bullet(doc, "3. Quality + Confidence Rule Gate (QAD-SD): ", "Abstains if usable faces < 3, confidence_margin < 0.18, quality_score < 0.48, "
               "face_size_px < 45 px, laplacian_var < 15.0, brightness outside [35, 225], or blockiness > 0.09 (all tuned on Validation only).")
    add_bullet(doc, "4. Quality + Confidence Calibrated Logistic Gate (QAD-SD Learned): ", "A Logistic Regression classifier trained strictly on the Validation split "
               "using confidence_margin, score_std, log(face_size_px), log(laplacian_var), brightness deviation, blockiness, and quality_score to predict "
               "P(correct | x), abstaining when P(correct | x) falls below a validation-chosen threshold.")

    # ---------------- 6. IMPLEMENTATION & SETUP ----------------
    add_heading(doc, "5. Implementation and Experimental Setup", level=1)
    add_body(
        doc,
        "All code was implemented in Python 3.12 inside a dedicated virtual environment (.venv) using PyTorch 2.15, torchvision, facenet-pytorch (MTCNN), "
        "OpenCV, scikit-learn, pandas, matplotlib, and Streamlit. Batch inference across 1,108 validation videos, 1,960 test videos, and 280 FaceShifter "
        "videos ran on the college DGX Kubernetes cluster using an NVIDIA H200 MIG slice (35 GB VRAM). Single-video Streamlit inference runs directly on CPU "
        "in approximately 1–2 seconds per video after initial model loading."
    )
    add_body(
        doc,
        "Metrics reported include standard binary metrics (Accuracy, Precision, Recall, F1, ROC-AUC) on clean videos, and selective metrics across degradations: "
        "Coverage (fraction of videos given a binary answer), Selective Accuracy (accuracy on accepted videos), Balanced Accuracy (average of Real Accuracy and Fake Recall), "
        "Risk (1 - Selective Accuracy), and Area Under the Risk–Coverage Curve (AURC, computed across coverage [0.15, 1.00]; lower is better). "
        "To ensure fair comparisons, Confidence-Only was evaluated at matched overall coverage against Quality+Confidence."
    )

    # ---------------- 7. RESULTS & DISCUSSION ----------------
    add_heading(doc, "6. Results and Discussion", level=1)
    add_heading(doc, "6.1 Clean Baseline and Unseen Manipulation Performance", level=2)
    add_body(
        doc,
        "On the 280 clean held-out FF++ test videos (140 Real + 140 Fake), Xception with No Abstention achieved 92.86% Accuracy, 90.54% Precision, "
        "95.71% Recall, 93.06% F1, and 0.9852 ROC-AUC. On the separate 280 clean FaceShifter videos, accuracy fell to 52.14% (Fake Recall 14.29%, ROC-AUC 0.6135). "
        "This confirms that while Xception works strongly on the four manipulation methods it was trained on, visual quality gating addresses signal degradation "
        "rather than unseen generation algorithms."
    )

    add_heading(doc, "6.2 Four-Policy Comparison Across All 1,960 Test Videos", level=2)
    add_styled_table(
        doc,
        "Table 3: Overall Policy Comparison on Held-Out Test Split (n = 1,960 across 7 conditions)",
        ["Policy", "Accepted / Total", "Coverage", "Selective Acc", "Balanced Acc", "Risk (Error)", "F1 Score"],
        [
            ("No Abstention (Baseline)", "1,960 / 1,960", "100.00%", "66.43%", "66.43%", "33.57%", "70.86%"),
            ("Confidence-Only (margin=0.43)", "390 / 1,960", "19.90%", "91.54%", "91.86%", "8.46%", "93.97%"),
            ("Quality + Confidence (Rule Gate)", "360 / 1,960", "18.37%", "88.61%", "88.59%", "11.39%", "89.51%"),
            ("Quality + Confidence (Calibrated Logistic)", "362 / 1,960", "18.47%", "92.82%", "92.96%", "7.18%", "94.04%"),
        ],
    )

    add_body(
        doc,
        "Table 3 and Table 4 highlight an important finding that would have been missed without the Confidence-Only baseline. At first glance, "
        "Confidence-Only (91.54% accuracy) looks slightly higher than the hand-tuned Rule Gate (88.61%). However, inspecting individual conditions "
        "(Table 4, Figures 4–5) reveals why: to reach ~19% overall coverage, Confidence-Only had to raise its margin to 0.43, which threw away "
        "50.0% of clean videos (coverage = 50.0% vs. 77.14% for QAD-SD Rule Gate at 95.83% accuracy). Worse, on blur_sev and dark_sev, Confidence-Only "
        "achieved only 50.00% Balanced Accuracy because it only accepted one class (false-fake bias), and on comp_crf42 its F1 collapsed to 11.11% "
        "because compression fooled it into calling deepfakes REAL."
    )

    add_styled_table(
        doc,
        "Table 4: Per-Condition Breakdown (Coverage, Selective Accuracy, Balanced Accuracy, F1)",
        ["Condition", "No Abstain Acc", "Conf-Only Cov / Acc / BalAcc / F1", "QAD-SD Rule Cov / Acc / BalAcc / F1"],
        [
            ("clean", "92.86%", "50.0% / 100.0% / 100.0% / 100.0%", "77.1% / 95.8% / 95.7% / 96.1%"),
            ("comp_crf36", "71.79%", "17.1% / 81.3% / 77.5% / 71.0%", "20.7% / 70.7% / 71.6% / 62.2%"),
            ("comp_crf42", "60.71%", "16.4% / 65.2% / 52.9% / 11.1%", "0.4% / 100.0% / 100.0% / 100.0%"),
            ("blur_mod", "63.57%", "21.8% / 100.0% / 100.0% / 100.0%", "18.6% / 76.9% / 72.2% / 83.3%"),
            ("blur_sev", "52.50%", "13.2% / 97.3% / 50.0% / 98.6%", "0.7% / 50.0% / 50.0% / 66.7%"),
            ("lowres_sev", "62.14%", "12.9% / 83.3% / 66.7% / 90.0%", "11.1% / 93.6% / 94.7% / 94.4%"),
            ("dark_sev", "61.43%", "7.9% / 95.5% / 50.0% / 97.7%", "0.0% / Abstained 100%"),
        ],
    )

    add_figure(
        doc,
        PROJECT_ROOT / "results" / "plots" / "degradation_accuracy_comparison.png",
        "Figure 4: Selective accuracy across clean and six degraded conditions for the three main policies.",
        width_in=6.0,
    )
    add_figure(
        doc,
        PROJECT_ROOT / "results" / "plots" / "coverage_by_condition.png",
        "Figure 5: Prediction coverage by condition. QAD-SD preserves 77.1% of clean videos while abstaining near 0% on severe degradations.",
        width_in=6.0,
    )

    add_heading(doc, "6.3 Matched-Coverage, Risk–Coverage Curve, and Ablation", level=2)
    add_body(
        doc,
        "When we combine quality indicators and confidence smoothly using the Validation-Calibrated Logistic Gate, it beats Confidence-Only "
        "across every matched coverage point (Table 5, Figure 6) and achieves a lower Risk–Coverage AURC of 0.2092 versus 0.2159 for Confidence-Only. "
        "In the feature ablation study (Table 6, Figure 7), disabling the modulo-8 blockiness check caused rule-gate accuracy to drop from 88.61% to "
        "82.84% (-5.77%) as heavily compressed clips slipped through."
    )

    add_styled_table(
        doc,
        "Table 5: Matched-Coverage Comparison (Test Split, n = 1,960)",
        ["Target Coverage", "Confidence-Only Acc", "Confidence-Only F1", "Calibrated Q+C Acc", "Calibrated Q+C F1"],
        [
            ("80%", "70.03%", "75.00%", "70.47%", "75.20%"),
            ("60%", "77.13%", "81.71%", "77.81%", "81.86%"),
            ("40%", "83.67%", "87.55%", "85.08%", "88.15%"),
        ],
    )

    add_figure(
        doc,
        PROJECT_ROOT / "results" / "plots" / "risk_coverage_curve.png",
        "Figure 6: Risk–Coverage curve across all test conditions (lower error rate is better). AURC: 0.2092 (Q+C) vs. 0.2159 (Confidence-Only).",
        width_in=5.6,
    )

    add_styled_table(
        doc,
        "Table 6: Quality Feature Ablation on Test Split",
        ["Gate Variant", "Accepted / Total", "Coverage", "Selective Accuracy", "F1 Score"],
        [
            ("Full Quality + Confidence Rule Gate", "360 / 1,960", "18.37%", "88.61%", "89.51%"),
            ("w/o Face Resolution Check", "360 / 1,960", "18.37%", "88.61%", "89.51%"),
            ("w/o Blur (Laplacian) Check", "373 / 1,960", "19.03%", "88.47%", "89.59%"),
            ("w/o Brightness Check", "362 / 1,960", "18.47%", "88.67%", "89.62%"),
            ("w/o Blockiness Check", "577 / 1,960", "29.44%", "82.84%", "81.77%"),
            ("w/o Overall Quality Score", "398 / 1,960", "20.31%", "88.69%", "89.51%"),
        ],
    )

    add_figure(
        doc,
        PROJECT_ROOT / "results" / "plots" / "feature_ablation.png",
        "Figure 7: Impact of removing individual quality checks from the rule-based gate.",
        width_in=5.8,
    )

    add_heading(doc, "6.4 Interactive Streamlit Prototype Demonstration", level=2)
    add_body(
        doc,
        "The Streamlit dashboard (app/streamlit_app.py) allows a user to upload a video or pick a held-out FF++ test clip, optionally apply "
        "a live degradation, and inspect the decision, raw score, quality metrics, and sampled face crops. In live verification on clean real video "
        "000.mp4, the system returned REAL (P(FAKE) = 0.209, Quality = 0.89 HIGH). Conversely, on FaceSwap fake video 380_358.mp4 under CRF-36 "
        "compression, Xception gave an overconfident false-real probability of 0.077 (margin 0.423), while QAD-SD detected 8x8 blockiness = 0.110 "
        "(> 0.09) and safely abstained with INSUFFICIENT EVIDENCE."
    )

    # ---------------- 8. LIMITATIONS & ETHICS ----------------
    add_heading(doc, "7. Limitations and Ethical Considerations", level=1)
    add_bullet(doc, "Not a forensic certification tool: ", "QAD-SD is an academic prototype and should not be used alone for legal, disciplinary, or media-verification verdicts.")
    add_bullet(doc, "Quality proxies are not authenticity proof: ", "A blurry or compressed video can still be real, and a sharp, high-resolution video can still be a deepfake.")
    add_bullet(doc, "Coverage–accuracy trade-off: ", "Abstaining on severely degraded videos improves trust in accepted answers but reduces the share of videos receiving a binary output.")
    add_bullet(doc, "Unseen manipulations: ", "As shown by the FaceShifter test (52.14% accuracy), visual quality gating does not fix blind spots to manipulation algorithms outside the backbone's training domain.")
    add_bullet(doc, "Calibration drift: ", "Thresholds tuned on FaceForensics++ C23 degradations may require recalibration on different cameras, codecs, or social platforms.")

    # ---------------- 9. CONCLUSION & FUTURE SCOPE ----------------
    add_heading(doc, "8. Conclusion and Future Scope", level=1)
    add_heading(doc, "8.1 Conclusion", level=2)
    add_body(
        doc,
        "This project built and evaluated QAD-SD, a modular quality-conditioned selective prediction framework for video deepfake detection. "
        "Experiments on 1,960 held-out FaceForensics++ C23 videos showed that while Xception reaches 92.86% accuracy on clean videos, severe "
        "degradations push accuracy down to 52.50%–71.79% and trigger opposite, high-confidence failure biases (false-fake under blur/darkness "
        "and false-real under heavy compression). Comparing against a strict Confidence-Only baseline proved that quality indicators are genuinely "
        "needed: a validation-calibrated Quality+Confidence gate improved selective accuracy to 92.82% (F1 94.04%) and reduced Risk–Coverage AURC "
        "from 0.2159 to 0.2092 while preserving higher coverage on clean inputs."
    )

    add_heading(doc, "8.2 Future Scope", level=2)
    add_bullet(
        doc,
        "1. Merging with Audio Quality and Multimodal Audio-Visual Detection: ",
        "Modern deepfake videos frequently manipulate or synthesize speech alongside facial video. A natural extension of QAD-SD is to add an "
        "audio-quality analyzer (measuring signal-to-noise ratio, background noise floor, clipping, spectral bandwidth loss, and audio codec compression) "
        "paired with a pretrained audio spoof detector (such as AASIST or RawNet2). If the face track is blurry or occluded but the audio track is clear, "
        "or vice versa, a multimodal quality-conditioned gate can dynamically weight visual and audio evidence—and only return INSUFFICIENT EVIDENCE when "
        "both modalities lack reliable signal."
    )
    add_bullet(
        doc,
        "2. Multi-Backbone Evaluation (EfficientNet-B4 and Frequency/ViT Detectors): ",
        "Swapping Xception for EfficientNet-B4 (effnb4_best.pth) or frequency-aware detectors to verify whether the same selective gating gains hold across architectures."
    )
    add_bullet(
        doc,
        "3. Temporal Video Modeling: ",
        "Incorporating temporal consistency features across consecutive frames (blink stability, lip-sync, and inter-frame flicker) instead of sampling 10 independent frames."
    )
    add_bullet(
        doc,
        "4. Cross-Dataset Generalization: ",
        "Testing thresholds and calibrated reliability models on Celeb-DF-v2, DFDC, and real social-media re-encoded clips."
    )

    # ---------------- 10. REFERENCES ----------------
    add_heading(doc, "9. References", level=1)
    refs = [
        "1. Rossler, A., Cozzolino, D., Verdoliva, L., Riess, C., Thies, J., & Niessner, M. (2019). FaceForensics++: Learning to Detect Manipulated Facial Images. ICCV. https://arxiv.org/abs/1901.08971",
        "2. Chollet, F. (2017). Xception: Deep Learning with Depthwise Separable Convolutions. CVPR. https://arxiv.org/abs/1610.02357",
        "3. Yan, Z. et al. (2023). DeepfakeBench: A Comprehensive Benchmark of Deepfake Detection. NeurIPS Datasets & Benchmarks. https://github.com/SCLBD/DeepfakeBench",
        "4. FaceForensics++ C23 Dataset Mirror: https://huggingface.co/datasets/bitmind/FaceForensicsC23",
        "5. Verity Pretrained Detector Checkpoints (DeepfakeBench Xception FF++ C23): https://huggingface.co/ADPer/verity-weights",
        "6. PyTorch Documentation: https://pytorch.org/docs/  |  OpenCV: https://docs.opencv.org/  |  Streamlit: https://docs.streamlit.io/",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.left_indent = Inches(0.25)
        p.paragraph_format.first_line_indent = Inches(-0.25)
        r = p.add_run(ref)
        r.font.name = "Calibri"
        r.font.size = Pt(10)
        r.font.color.rgb = RGBColor(51, 65, 85)

    out_path = PROJECT_ROOT / "docs" / "Quality_Aware_Deepfake_Detection_Report.docx"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_path)
    return out_path


if __name__ == "__main__":
    saved = build_report()
    print(f"[DONE] Report saved to: {saved}")
