"""Generate a clean, simple project report matching the BMU report format.docx."""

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


def set_cell_margins(cell, top=65, bottom=65, left=100, right=100) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, color: str = "94A3B8") -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{color}"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="{color}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def add_page_number_footer(section) -> None:
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r = p.add_run("Page ")
    r.font.name = "Times New Roman"
    r.font.size = Pt(10)
    fld = parse_xml(r'<w:fldSimple %s w:instr="PAGE"/>' % nsdecls("w"))
    p._p.append(fld)


def add_center_title(doc: docx.Document, text: str, size: float = 17.0, bold: bool = True, space_after: float = 12.0) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(space_after)
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = RGBColor(0, 0, 0)


def add_h1(doc: docx.Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(17)
    r.font.bold = True
    r.font.color.rgb = RGBColor(0, 0, 0)


def add_h2(doc: docx.Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)
    r.font.bold = True
    r.font.color.rgb = RGBColor(0, 0, 0)


def add_body(doc: docx.Document, text: str, justify: bool = True, space_after: float = 6.0) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY if justify else WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)
    r.font.color.rgb = RGBColor(0, 0, 0)


def add_bullet(doc: docx.Document, lead: str, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.15
    if lead:
        rb = p.add_run(lead)
        rb.font.name = "Times New Roman"
        rb.font.size = Pt(12)
        rb.font.bold = True
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)


def add_table(
    doc: docx.Document,
    caption: str,
    headers: Sequence[str],
    rows: Iterable[Sequence[str]],
    font_pt: float = 10.0,
) -> None:
    if caption:
        cp = doc.add_paragraph()
        cp.paragraph_format.space_before = Pt(8)
        cp.paragraph_format.space_after = Pt(3)
        cp.paragraph_format.keep_with_next = True
        rc = cp.add_run(caption)
        rc.font.name = "Times New Roman"
        rc.font.size = Pt(11)
        rc.font.bold = True

    tbl = doc.add_table(rows=1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(tbl)

    for i, h in enumerate(headers):
        cell = tbl.rows[0].cells[i]
        set_cell_shading(cell, "E2E8F0")
        set_cell_margins(cell)
        p = cell.paragraphs[0]
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h)
        r.font.name = "Times New Roman"
        r.font.size = Pt(font_pt)
        r.font.bold = True

    for row_vals in rows:
        row_cells = tbl.add_row().cells
        for i, val in enumerate(row_vals):
            cell = row_cells[i]
            set_cell_margins(cell)
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(val))
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_pt)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def add_figure(doc: docx.Document, img_path: Path, caption: str, width_in: float = 5.9) -> None:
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
    rc.font.name = "Times New Roman"
    rc.font.size = Pt(10.5)
    rc.font.italic = True


def build_report() -> Path:
    doc = docx.Document()

    # Match BMU report format page size (A4: 8.27 x 11.69 in) and clean margins
    for sec in doc.sections:
        sec.page_width = Inches(8.27)
        sec.page_height = Inches(11.69)
        sec.top_margin = Inches(1.0)
        sec.bottom_margin = Inches(0.85)
        sec.left_margin = Inches(1.1)
        sec.right_margin = Inches(0.75)
        sec.different_first_page_header_footer = True
        add_page_number_footer(sec)

    # ---------------- CANDIDATE'S DECLARATION ----------------
    add_center_title(doc, "CANDIDATE’S DECLARATION", size=17, bold=True, space_after=18)
    add_body(
        doc,
        "I hereby certify that the work on the project entitled, \"Quality-Aware Deepfake Detection Using "
        "Quality-Conditioned Selective Prediction\", in partial fulfillment of requirements for the award of Degree "
        "of Bachelor of Technology in School of Engineering and Technology at BML Munjal University, having "
        "University Roll No. [YOUR ROLL NO.], is an authentic record of my own work carried out during a period "
        "from July 2026 to December 2026 under the supervision of [SUPERVISOR NAME]."
    )
    add_body(
        doc,
        "The matter presented in this report has not been submitted by me for the award of any other degree of this "
        "or any other Institute / University.",
    )
    p_sig = doc.add_paragraph()
    p_sig.paragraph_format.space_before = Pt(28)
    p_sig.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r_sig = p_sig.add_run("[Your Name]\nRoll No.: [Your Roll No.]")
    r_sig.font.name = "Times New Roman"
    r_sig.font.size = Pt(12)
    r_sig.font.bold = True

    doc.add_page_break()

    # ---------------- SUPERVISOR'S DECLARATION ----------------
    add_center_title(doc, "SUPERVISOR’S DECLARATION", size=17, bold=True, space_after=18)
    add_body(
        doc,
        "This is to certify that the above statement made by the candidate is correct to the best of my knowledge.",
    )
    p_sup = doc.add_paragraph()
    p_sup.paragraph_format.space_before = Pt(28)
    r_sup = p_sup.add_run("Faculty Supervisor Name: [SUPERVISOR NAME]\n\nSignature: ______________________")
    r_sup.font.name = "Times New Roman"
    r_sup.font.size = Pt(12)
    r_sup.font.bold = True

    doc.add_page_break()

    # ---------------- ACKNOWLEDGEMENT ----------------
    add_center_title(doc, "ACKNOWLEDGEMENT", size=17, bold=True, space_after=18)
    add_body(
        doc,
        "I am highly grateful to [SUPERVISOR NAME], [DESIGNATION], BML Munjal University, Gurugram, for providing "
        "supervision and guidance to carry out this project work during the 5th semester."
    )
    add_body(
        doc,
        "[SUPERVISOR NAME] has provided great help in carrying out my work and is acknowledged with sincere thanks. "
        "Without wise counsel and timely guidance, it would have been difficult to complete this work."
    )
    add_body(
        doc,
        "I would also like to thank the faculty and technical staff at the School of Engineering and Technology, "
        "BML Munjal University, for providing access to the college GPU cluster, as well as my friends who helped me "
        "throughout this project."
    )
    p_ack = doc.add_paragraph()
    p_ack.paragraph_format.space_before = Pt(24)
    p_ack.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r_ack = p_ack.add_run("[Your Name]")
    r_ack.font.name = "Times New Roman"
    r_ack.font.size = Pt(12)
    r_ack.font.bold = True

    doc.add_page_break()

    # ---------------- LIST OF FIGURES, TABLES, ABBREVIATIONS ----------------
    add_h1(doc, "List of Figures")
    add_table(
        doc,
        "",
        ["Figure No.", "Figure Description", "Section"],
        [
            ("Figure 1", "Visual quality feature distributions across clean and degraded test conditions", "3.2"),
            ("Figure 2", "Class-wise bias and overconfident error counts across degradations", "3.2"),
            ("Figure 3", "Eight-stage QAD-SD system architecture and selective prediction flow", "4.3"),
            ("Figure 4", "Selective accuracy comparison across clean and degraded test videos", "5"),
            ("Figure 5", "Prediction coverage across clean and degraded test conditions", "5"),
            ("Figure 6", "Risk–Coverage curve (Confidence-Only vs. Quality+Confidence)", "5"),
            ("Figure 7", "Quality feature ablation results on held-out test set", "5"),
        ],
    )

    add_h1(doc, "List of Tables")
    add_table(
        doc,
        "",
        ["Table No.", "Table Description", "Section"],
        [
            ("Table 1", "Comparison of reviewed literature and identified research gaps", "2.2"),
            ("Table 2", "Balanced validation and test dataset splits with controlled degradations", "3.1"),
            ("Table 3", "Exploratory quality and baseline accuracy summary on the test split", "3.2"),
            ("Table 4", "Overall 4-policy comparison on held-out test split (n = 1,960)", "5"),
            ("Table 5", "Matched-coverage comparison and feature ablation summary", "5"),
        ],
    )

    add_h1(doc, "List of Abbreviations")
    add_table(
        doc,
        "",
        ["Abbreviation", "Full Form"],
        [
            ("QAD-SD", "Quality-Aware Deepfake – Selective Decision"),
            ("FF++", "FaceForensics++"),
            ("C23", "H.264 Constant Rate Factor 23 (Medium-High Quality Compression)"),
            ("CRF", "Constant Rate Factor"),
            ("MTCNN", "Multi-task Cascaded Convolutional Networks"),
            ("CNN", "Convolutional Neural Network"),
            ("ROC-AUC", "Area Under the Receiver Operating Characteristic Curve"),
            ("AURC", "Area Under the Risk–Coverage Curve"),
        ],
    )

    doc.add_page_break()

    # ---------------- 1. INTRODUCTION ----------------
    add_h1(doc, "1. Introduction")

    add_h2(doc, "1.1 Overview")
    add_body(
        doc,
        "Deepfake videos use neural networks to swap or alter a person's face so that it looks authentic. "
        "Standard deepfake classifiers always force a binary output: REAL or FAKE. When a video is clear and well lit, "
        "these classifiers perform well. However, when a video is shared on WhatsApp or social media, it is often "
        "compressed, resized, blurred, or recorded in poor light. These changes hide small manipulation marks, yet "
        "standard detectors still output a number (for example, 0.90 FAKE or 0.08 REAL) without warning the user "
        "that the video quality is too poor to trust."
    )
    add_body(
        doc,
        "In this project, we built Quality-Aware Deepfake Detection Using Quality-Conditioned Selective Prediction "
        "(QAD-SD). The system runs a pretrained Xception deepfake classifier alongside four simple visual quality "
        "measurements (face size, blur, brightness, and compression blockiness). Using validation-tuned rules and a "
        "calibrated reliability score, the system outputs one of three decisions: REAL, FAKE, or INSUFFICIENT EVIDENCE."
    )

    add_h2(doc, "1.2 Existing System")
    add_body(
        doc,
        "Existing deepfake detection pipelines typically extract frames, crop faces, and pass them into a binary CNN "
        "such as Xception or EfficientNet. Because there is no third option to abstain, the model is forced to guess "
        "even on severely blurry, dark, or heavily compressed clips. Even simple confidence-thresholding (refusing "
        "predictions near 0.50) fails when visual distortions make the CNN overconfident in the wrong class."
    )

    add_h2(doc, "1.3 User Requirement Analysis")
    add_body(
        doc,
        "A practical user (such as a student, researcher, or content reviewer) needs a simple interface where they can "
        "upload a video, see how many faces were actually usable, view clear visual quality scores, and receive either "
        "a reliable REAL/FAKE prediction or an honest INSUFFICIENT EVIDENCE warning with a clear reason."
    )

    add_h2(doc, "1.4 Feasibility Study")
    add_body(
        doc,
        "Training a large deepfake detector from scratch requires huge GPU compute and storage. Instead, our design "
        "reuses a verified pretrained Xception checkpoint (84 MB) trained on FaceForensics++ C23 and downloads only the "
        "official Validation and Test splits (2.66 GiB), making the full experiment feasible within our 48 GB storage "
        "limit and college DGX H200 MIG GPU pod."
    )

    # ---------------- 2. LITERATURE REVIEW ----------------
    add_h1(doc, "2. Literature Review")

    add_h2(doc, "2.1 Summary of Referred Research")
    add_body(
        doc,
        "Recent research has focused heavily on making deepfake detectors work better under video compression and "
        "low visual quality. Motalib et al. (2025) proposed a compression-aware hybrid framework that combines deep "
        "features and fusion steps to separate forgery traces from H.264 compression noise in low-quality videos [1]. "
        "Similarly, Perelli et al. (2026) introduced MPEG-based augmentation with multi-head and multi-branch networks "
        "that predict both deepfake likelihood and compression level together [2]. Ou et al. (2025) combined quality "
        "assessment and deepfake detection for face verification using embedding uncertainty and self-distillation [3]."
    )
    add_body(
        doc,
        "Several works target frequency or spatiotemporal cues lost during compression. Zhu et al. (2024) used "
        "contrastive spatiotemporal distillation to preserve spatial-frequency clues in heavily compressed clips [4]. "
        "Wang et al. (2024) studied how compression artifacts interfere with forgery traces and introduced frequency "
        "notch filtering with spatial denoising [5]. Chhabra et al. (2024) trained a learned visibility matrix to "
        "detect unseen imperceptible artifacts across compressed videos [6], while Gao et al. (2024) used block DCT and "
        "wavelet high-frequency enhancement networks to recover weak manipulation cues [7]."
    )
    add_body(
        doc,
        "Other studies look at lighting, foundation models, and practical interfaces. Midhun et al. (2025) showed that "
        "dark footage hides blending artifacts and tested low-light image enhancement before Xception classification [8]. "
        "Han et al. (2025) adapted a frozen CLIP vision model with facial component guidance to improve cross-dataset "
        "generalization [9]. Finally, Antor et al. (2026) combined attention-pooled face sequences with compression-aware "
        "domain adaptation and an interactive GUI [10]. While these studies focus on training stronger classifiers or "
        "enhancing frames, most still force a binary REAL/FAKE output. Our work takes a different, complementary angle: "
        "using measurable face quality and classifier confidence to abstain with INSUFFICIENT EVIDENCE when visual "
        "evidence is damaged."
    )

    add_h2(doc, "2.2 Comparison")
    add_table(
        doc,
        "Table 1: Comparison of Reviewed Literature and Research Gap",
        ["Ref", "Authors & Year", "Core Focus / Method", "Gap Relative to Our Work"],
        [
            ("[1]", "Motalib et al., 2025", "Compression-aware hybrid CNN fusion on FF++ / Celeb-DF", "Always outputs binary label; no abstention option"),
            ("[2]", "Perelli et al., 2026", "MPEG augmentation + multi-head network for compression", "Requires retraining custom multi-head backbones"),
            ("[3]", "Ou et al., 2025", "Unified face verification with quality + self-distillation", "Focused on identity verification, not 3-way abstention"),
            ("[4]", "Zhu et al., 2024", "Contrastive spatiotemporal distillation for compressed video", "Heavy teacher-student training; no quality gate"),
            ("[5]", "Wang et al., 2024", "Frequency notch filter + denoising for social media video", "Does not abstain when evidence is completely lost"),
            ("[6]", "Chhabra et al., 2024", "Learned visibility matrix for low-quality artifacts", "Binary classifier only; no user-facing quality report"),
            ("[7]", "Gao et al., 2024", "DCT + wavelet high-frequency enhancement network", "Enhances weak signals but still forces binary output"),
            ("[8]", "Midhun et al., 2025", "Low-light enhancement (CLAHE / Retinex) before Xception", "Focuses only on darkness, not blur/size/compression"),
            ("[9]", "Han et al., 2025", "CLIP adaptation with facial component guidance", "Targets unseen forgery types, not visual degradation"),
            ("[10]", "Antor et al., 2026", "Attention pooling + UDA-DANN + interactive GUI", "Cross-dataset adaptation without selective abstention"),
        ],
        font_pt=9.0,
    )

    add_h2(doc, "2.3 Objectives of Project")
    add_bullet(doc, "1. ", "Build a modular video pipeline using a pretrained Xception model without training from scratch.")
    add_bullet(doc, "2. ", "Measure four simple visual quality cues on detected faces: pixel size, blur, brightness, and 8x8 blockiness.")
    add_bullet(doc, "3. ", "Design a validation-tuned selective gate that returns REAL, FAKE, or INSUFFICIENT EVIDENCE.")
    add_bullet(doc, "4. ", "Compare No Abstention, Confidence-Only abstention, and Quality+Confidence under controlled degradations.")
    add_bullet(doc, "5. ", "Provide an easy-to-use Streamlit dashboard displaying scores, warnings, and plots.")

    # ---------------- 3. EXPLORATORY DATA ANALYSIS ----------------
    add_h1(doc, "3. Exploratory Data Analysis")

    add_h2(doc, "3.1 Dataset")
    add_body(
        doc,
        "We used FaceForensics++ (C23) from Hugging Face (bitmind/FaceForensicsC23), which stores MP4 videos at "
        "medium-high H.264 compression (CRF 23). Because our pretrained Xception checkpoint (from ADPer/verity-weights / "
        "DeepfakeBench) was already trained on the 720 official FF++ training identities, we excluded all training IDs "
        "to prevent data leakage. Instead, we extracted only the official Validation (140 source IDs) and Test "
        "(140 source IDs) splits directly via HTTP Range requests (1,680 videos, 2.66 GiB)."
    )
    add_body(
        doc,
        "To keep evaluation balanced (50% REAL, 50% FAKE across Deepfakes, Face2Face, FaceSwap, and NeuralTextures) "
        "and keep degraded copies strictly inside the same split as their source video, we built the manifests in Table 2. "
        "Using ffmpeg, we created six realistic degraded versions of each source clip: CRF-36 compression, CRF-42 compression, "
        "moderate blur (sigma=2.0), strong blur (sigma=4.0), 0.25x downscaling (lowres_sev), and low-light darkening (0.28x luminance)."
    )

    add_table(
        doc,
        "Table 2: Validation and Test Splits Used in Experiments",
        ["Split", "Clean Videos", "Degraded Videos (6 conditions)", "Total Clips"],
        [
            ("Validation (tuning only)", "280 (140 Real + 140 Fake)", "828 (138 per condition)", "1,108"),
            ("Test (core 4 FF++ methods)", "280 (140 Real + 140 Fake)", "1,680 (280 per condition)", "1,960"),
            ("Test (FaceShifter unseen check)", "280 (140 Real + 140 Fake)", "0 (clean check only)", "280"),
        ],
    )

    add_h2(doc, "3.2 Exploratory Data Analysis and Visualisations")
    add_body(
        doc,
        "Inspecting a 40-video sample of clean test clips showed resolutions from 586x480 to 1920x1080, frame rates "
        "between 24 and 30 FPS, and durations averaging 18.2 seconds. Across all 1,960 test clips (Table 3, Figure 1), "
        "each degradation shifted its target quality feature cleanly: face width dropped from 123.0 px to 30.0 px in "
        "lowres_sev; Laplacian sharpness fell from 56.9 to 5.9 in blur_sev; brightness fell from 124.5 to 22.2 in dark_sev; "
        "and 8x8 blockiness jumped from 0.004 (clean) to 0.101 (CRF-36) and 0.244 (CRF-42)."
    )

    add_table(
        doc,
        "Table 3: Exploratory Summary Across Test Conditions (n = 280 per condition; feature values are medians)",
        ["Condition", "Acc (%)", "Real Acc", "Fake Recall", "Face px", "Blur (Lap)", "Bright", "Blockiness", "Confident Errors*"],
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
    add_body(doc, "*Confident Errors = count of videos (out of 280) with confidence margin >= 0.30 yet wrong prediction.", space_after=8)

    add_figure(
        doc,
        PROJECT_ROOT / "results" / "plots" / "eda_quality_distributions.png",
        "Figure 1: Distributions of face size, Laplacian sharpness, brightness, and 8x8 blockiness across conditions.",
    )
    add_figure(
        doc,
        PROJECT_ROOT / "results" / "plots" / "eda_bias_and_errors.png",
        "Figure 2: Opposite failure biases (blur causes false-fake; compression causes false-real) and overconfident error counts.",
    )

    add_body(
        doc,
        "A key finding from Figure 2 is that Xception fails in two opposite ways: blur, low resolution, and darkness "
        "make real skin look smooth, so Xception flags real faces as FAKE (Real Accuracy drops to 5.7% on blur_sev). "
        "Heavy compression (CRF-42) erases deepfake traces, so Xception misses 62.1% of fake videos and calls them REAL. "
        "In both cases, overconfident errors jump up to 38–40 clips out of 280."
    )

    # ---------------- 4. METHODOLOGY ----------------
    add_h1(doc, "4. Methodology")

    add_h2(doc, "4.1 Introduction to Languages and Packages")
    add_body(
        doc,
        "The backend and experiments were written in Python 3.12 using PyTorch 2.15 and torchvision for Xception inference, "
        "facenet-pytorch (MTCNN) for face detection, OpenCV and ffmpeg for video reading and degradation, NumPy, pandas, "
        "and scikit-learn for quality metrics and evaluation, Matplotlib for charts, and Streamlit for the web front-end."
    )

    add_h2(doc, "4.2 Constraints, Assumptions and Dependencies")
    add_bullet(doc, "Face-centric videos: ", "The pipeline assumes at least 3 of the 10 sampled frames contain a visible face.")
    add_bullet(doc, "Pretrained scope: ", "The Xception checkpoint was trained on four FF++ C23 methods and does not cover every unseen generator.")
    add_bullet(doc, "Proxy limits: ", "Quality scores are engineering indicators, not absolute forensic proof (a blurry clip can still be real).")
    add_bullet(doc, "Prototype disclaimer: ", "This system is an academic prototype and must not be used as sole legal or disciplinary evidence.")

    add_h2(doc, "4.3 System Flow and Architecture")
    add_figure(
        doc,
        PROJECT_ROOT / "results" / "plots" / "system_architecture.png",
        "Figure 3: Eight-stage QAD-SD processing pipeline from video upload to 3-way selective output.",
    )
    add_body(
        doc,
        "Each uploaded video passes through eight modular stages in src/: (1) VideoInput checks the file and metadata; "
        "(2) FrameSampler extracts 10 evenly spaced RGB frames; (3) FaceProcessor runs MTCNN and builds both a tight face "
        "crop and a 1.3x padded 256x256 crop; (4) QualityAnalyzer measures face resolution, Laplacian blur variance, "
        "brightness, and 8x8 macroblock blockiness; (5) DeepfakeDetector runs Xception (mean=0.5, std=0.5) to get per-frame "
        "P(FAKE); (6) PredictionAggregator averages frame scores; (7) ReliabilityGate decides REAL, FAKE, or INSUFFICIENT EVIDENCE; "
        "and (8) ResultReporter outputs scores, explanations, and JSON logs to the Streamlit UI."
    )

    add_h2(doc, "4.4 Algorithm Discussion and Implementation")
    add_body(
        doc,
        "During validation testing, we found an important detail for compression measurement: computing 8x8 blockiness "
        "after resizing a face crop to 256x256 shifts macroblock boundaries away from multiples of 8 and hides compression. "
        "Measuring 8x8 pixel-jump ratios on the unresized tight face box (aligned to original image coordinates) solved this "
        "and separated clean (0.004) from CRF-42 (0.244). We also combined the four normalized metrics using a bottleneck-aware "
        "score (60% weighted average + 40% minimum indicator) so one severe defect pulls overall quality down."
    )
    add_body(
        doc,
        "To test whether visual quality helps beyond model uncertainty, we implemented and compared four policies: "
        "(1) No Abstention (always predicts REAL or FAKE), (2) Confidence-Only (abstains when |P(FAKE) - 0.5| < margin), "
        "(3) Quality + Confidence Rule Gate (abstains if usable faces < 3, confidence margin < 0.18, quality score < 0.48, "
        "face size < 45 px, Laplacian blur < 15, brightness outside [35, 225], or blockiness > 0.09), and (4) Calibrated Logistic "
        "Gate (a Logistic Regression model fit strictly on the Validation set to predict P(correct | confidence, quality))."
    )

    # ---------------- 5. RESULTS ----------------
    add_h1(doc, "5. Results")
    add_body(
        doc,
        "All batch evaluations ran on the college DGX H200 MIG GPU pod (35 GB VRAM). On the 280 clean held-out test videos, "
        "the baseline Xception detector achieved 92.86% Accuracy, 90.54% Precision, 95.71% Recall, 93.06% F1, and 0.9852 ROC-AUC. "
        "On the separate 280 clean FaceShifter videos (an unseen forgery method), accuracy fell to 52.14% (14.29% Fake Recall), "
        "showing that quality gating addresses visual degradation rather than unseen generation algorithms."
    )

    add_table(
        doc,
        "Table 4: Overall 4-Policy Comparison on Held-Out Test Split (n = 1,960 across 7 conditions)",
        ["Decision Policy", "Accepted / Total", "Coverage", "Selective Acc", "Balanced Acc", "F1 Score"],
        [
            ("No Abstention (Baseline)", "1,960 / 1,960", "100.00%", "66.43%", "66.43%", "70.86%"),
            ("Confidence-Only (margin = 0.43)", "390 / 1,960", "19.90%", "91.54%", "91.86%", "93.97%"),
            ("Quality + Confidence (Rule Gate)", "360 / 1,960", "18.37%", "88.61%", "88.59%", "89.51%"),
            ("Quality + Confidence (Calibrated Logistic)", "362 / 1,960", "18.47%", "92.82%", "92.96%", "94.04%"),
        ],
    )

    add_figure(
        doc,
        PROJECT_ROOT / "results" / "plots" / "degradation_accuracy_comparison.png",
        "Figure 4: Selective accuracy across clean and six degraded conditions (0% bar = 100% abstained on dark_sev).",
    )
    add_figure(
        doc,
        PROJECT_ROOT / "results" / "plots" / "coverage_by_condition.png",
        "Figure 5: Prediction coverage by condition. QAD-SD keeps 77.1% of clean clips while abstaining on severe degradation.",
    )

    add_body(
        doc,
        "Figures 4 and 5 explain why the Confidence-Only baseline is misleading on its own. To match ~19% coverage, Confidence-Only "
        "rejected 50.0% of clean videos (while QAD-SD kept 77.14% of clean videos at 95.83% accuracy). On blur_sev and dark_sev, "
        "Confidence-Only only kept FAKE guesses (50.0% Balanced Accuracy), and on comp_crf42 its F1 dropped to 11.11%. When quality "
        "and confidence were combined in the Calibrated Logistic Gate, it beat Confidence-Only overall (92.82% vs. 91.54%) and at "
        "every matched coverage level in Table 5 and Figure 6 (AURC 0.2092 vs. 0.2159). Removing the 8x8 blockiness check in the "
        "ablation study (Table 5, Figure 7) dropped rule-gate accuracy by 5.77% (88.61% to 82.84%)."
    )

    add_table(
        doc,
        "Table 5: Matched-Coverage Comparison and Rule-Gate Feature Ablation (Test Split, n = 1,960)",
        ["Experiment", "Setting / Variant", "Result A", "Result B"],
        [
            ("Matched Coverage (80%)", "Confidence-Only vs. Calibrated Q+C", "Conf-Only: 70.03% (F1 75.00%)", "Calibrated Q+C: 70.47% (F1 75.20%)"),
            ("Matched Coverage (60%)", "Confidence-Only vs. Calibrated Q+C", "Conf-Only: 77.13% (F1 81.71%)", "Calibrated Q+C: 77.81% (F1 81.86%)"),
            ("Matched Coverage (40%)", "Confidence-Only vs. Calibrated Q+C", "Conf-Only: 83.67% (F1 87.55%)", "Calibrated Q+C: 85.08% (F1 88.15%)"),
            ("Risk–Coverage AURC", "Lower error area is better", "Conf-Only AURC: 0.2159", "Quality+Conf AURC: 0.2092"),
            ("Ablation (Full vs. No Blockiness)", "Removing 8x8 blockiness check", "Full Gate: 88.61% (18.4% cov)", "w/o Blockiness: 82.84% (29.4% cov)"),
        ],
    )

    add_figure(
        doc,
        PROJECT_ROOT / "results" / "plots" / "risk_coverage_curve.png",
        "Figure 6: Risk–Coverage curve across test conditions (lower error rate is better).",
        width_in=5.4,
    )
    add_figure(
        doc,
        PROJECT_ROOT / "results" / "plots" / "feature_ablation.png",
        "Figure 7: Effect of disabling each quality indicator on rule-gate selective accuracy.",
        width_in=5.6,
    )

    # ---------------- 6. CONCLUSION AND FUTURE SCOPE ----------------
    add_h1(doc, "6. Conclusion and Future Scope")

    add_h2(doc, "6.1 Conclusion")
    add_body(
        doc,
        "In this project, we built QAD-SD, an eight-stage quality-aware deepfake detection prototype with a Streamlit interface. "
        "Testing across 1,960 held-out FaceForensics++ C23 videos showed that Xception drops from 92.86% on clean videos to 52.50%–71.79% "
        "under visual degradations while producing overconfident wrong predictions. Adding visual quality assessment and a validation-tuned "
        "selective gate avoids forcing unreliable binary guesses, preserves 77.14% coverage on clean clips, and achieves higher selective "
        "accuracy (92.82%) and lower Risk–Coverage error (AURC 0.2092 vs. 0.2159) than Confidence-Only abstention."
    )

    add_h2(doc, "6.2 Future Scope")
    add_bullet(
        doc,
        "1. Merging with Audio Quality and Audio-Visual Detection: ",
        "The same quality-aware idea can be extended to the audio track of a video by measuring audio signal-to-noise ratio, "
        "background noise, clipping, and codec bitrate loss alongside a speech spoof detector (such as AASIST). When the face "
        "is blurry but speech is clear (or vice versa), a combined gate can rely on the cleaner modality and abstain only when "
        "both audio and video quality are too weak."
    )
    add_bullet(
        doc,
        "2. Testing Additional Backbones: ",
        "Evaluating EfficientNet-B4 (effnb4_best.pth) and transformer-based detectors inside the same pipeline."
    )
    add_bullet(
        doc,
        "3. Temporal & Cross-Dataset Checks: ",
        "Adding frame-to-frame lip-sync/blink consistency and testing on Celeb-DF-v2 and DFDC."
    )

    # ---------------- 7. REFERENCES ----------------
    add_h1(doc, "7. References")
    refs = [
        "[1] L. A. Motalib, M. Oujaoura, and M. Hedabou, \"Compression-Aware Hybrid Framework for Deep Fake Detection in Low-Quality Video,\" IEEE Access, 2025. https://ieeexplore.ieee.org/abstract/document/11095666",
        "[2] G. Perelli, M. Micheletto, S. Concas, G. Puglisi, and G. L. Marcialis, \"Robust deepfake detection in compressed videos with scalable network strategies,\" Expert Systems with Applications, 2026. https://www.sciencedirect.com/science/article/pii/S0957417426006743",
        "[3] F.-Z. Ou, H. Guo, and S. Kwong, \"Towards Unified Face Verification Against Quality Variations and Deepfake,\" IEEE MLMC, 2025. https://ieeexplore.ieee.org/abstract/document/11189881",
        "[4] Y. Zhu, C. Zhang, J. Gao, X. Sun, Z. Rui, and X. Zhou, \"High-compressed deepfake video detection with contrastive spatiotemporal distillation,\" Neurocomputing, vol. 565, 2024. https://www.sciencedirect.com/science/article/abs/pii/S0925231223009955",
        "[5] Y. Wang, Q. Sun, D. Rong, and R. Geng, \"Multi-Domain Awareness for Compressed Deepfake Videos Detection over Social Networks Guided by Common Mechanisms Between Artifacts,\" Computer Vision and Image Understanding, 2024. https://www.sciencedirect.com/science/article/abs/pii/S107731422400153X",
        "[6] S. Chhabra, K. Thakral, S. Mittal, M. Vatsa, and R. Singh, \"Low-Quality Deepfake Detection via Unseen Artifacts,\" IEEE Trans. on Artificial Intelligence, vol. 5, no. 4, pp. 1573–1585, 2024. https://ieeexplore.ieee.org/document/10197527",
        "[7] J. Gao, Z. Xia, G. L. Marcialis, C. Dang, J. Dai, and X. Feng, \"DeepFake detection based on high-frequency enhancement network for highly compressed content,\" Expert Systems with Applications, vol. 249, 2024. https://www.sciencedirect.com/science/article/abs/pii/S0957417424005980",
        "[8] M. S. Midhun, R. Visakh, and S. Reji, \"Low-light Image Enhancement Techniques for Deepfake Video Detection,\" IEEE ICCSPCI, 2025. https://ieeexplore.ieee.org/document/11451469",
        "[9] Y.-H. Han et al., \"Towards More General Video-based Deepfake Detection through Facial Component Guided Adaptation for Foundation Model,\" IEEE, 2025. https://ieeexplore.ieee.org/document/11093395",
        "[10] M. S. U. M. Antor, I. H. Tayesh, M. A. Sakib, N. K. Podder, and I. Khan, \"Robust, Explainable Cross-Dataset Deepfake Video Detection: Attention-Pooled Face Sequences with Compression-Aware UDA-DANN and Interactive GUI,\" IEEE PECCII, 2026. https://ieeexplore.ieee.org/abstract/document/11661959",
        "[11] A. Rossler et al., \"FaceForensics++: Learning to Detect Manipulated Facial Images,\" ICCV, 2019. https://arxiv.org/abs/1901.08971",
        "[12] F. Chollet, \"Xception: Deep Learning with Depthwise Separable Convolutions,\" CVPR, 2017. https://arxiv.org/abs/1610.02357",
        "[13] Z. Yan et al., \"DeepfakeBench: A Comprehensive Benchmark of Deepfake Detection,\" NeurIPS, 2023. https://github.com/SCLBD/DeepfakeBench",
    ]
    for ref in refs:
        p = doc.add_paragraph(style="List Paragraph")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.left_indent = Inches(0.25)
        p.paragraph_format.first_line_indent = Inches(-0.25)
        r = p.add_run(ref)
        r.font.name = "Times New Roman"
        r.font.size = Pt(11)

    out_path = PROJECT_ROOT / "docs" / "QAD_SD_College_Format_Report.docx"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_path)
    return out_path


if __name__ == "__main__":
    p = build_report()
    print(f"[DONE] Saved college-format report to: {p}")
