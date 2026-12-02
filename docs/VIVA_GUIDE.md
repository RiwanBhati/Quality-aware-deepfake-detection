# QAD-SD Viva Preparation Guide (BTech 5th Sem)

## 1. One-Minute Summary
Standard deepfake detectors always force `REAL` or `FAKE`, even when blur, darkness, low resolution, or heavy compression destroys facial artifacts. **QAD-SD** combines a pretrained Xception detector (`weights/xception_best.pth`) with four measurable face-quality indicators (`face_size_px`, `laplacian_var`, `brightness_mean`, modulo-8 `blockiness`) and a validation-tuned selective gate that returns `REAL`, `FAKE`, or `INSUFFICIENT EVIDENCE`.

## 2. Key Measured Numbers (Held-Out FF++ C23 Test Split)
- **Clean Baseline (`n = 280`):** Accuracy **92.86%**, Precision **90.54%**, Recall **95.71%**, F1 **93.06%**, ROC-AUC **0.9852**.
- **Degradation Stress Test (`n = 1,960`):** Overall No-Abstention accuracy drops to **66.43%** (**52.50%** on `blur_sev`, **60.71%** on `comp_crf42`, **61.43%** on `dark_sev`, **62.14%** on `lowres_sev`).
- **Four-Policy Comparison (`n = 1,960`):**
  - **No Abstention:** `100.0%` coverage | **66.43%** accuracy | **70.86%** F1
  - **Confidence-Only (`margin = 0.43`):** `19.90%` coverage (`50.0%` on Clean) | **91.54%** accuracy | **93.97%** F1
  - **Quality + Confidence Rule Gate:** `18.37%` coverage (**77.14%** on Clean at **95.83%** acc) | **88.61%** accuracy | **89.51%** F1
  - **Calibrated Logistic Gate (Val-fit):** `18.47%` coverage | **92.82%** accuracy | **92.96%** balanced acc | **94.04%** F1
- **Risk–Coverage AURC (lower is better):** **0.2092** (`Quality + Confidence`) vs **0.2159** (`Confidence-Only`).
- **Feature Ablation:** Removing the `8x8` **Blockiness** check drops rule-gate accuracy from **88.61%** to **82.84%** (`-5.77%`).
- **Unseen Manipulation (`FaceShifter`, `n = 280`):** **52.14%** accuracy, **14.29%** Fake Recall, **0.6135** ROC-AUC.
