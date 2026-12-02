# QAD-SD: Quality-Aware Deepfake Detection Using Quality-Conditioned Selective Prediction

A modular, reproducible research prototype that combines a pretrained **Xception** deepfake detector (DeepfakeBench FF++ C23) with an interpretable **visual-quality assessment** module and a **validation-tuned selective prediction gate** returning:

- `REAL`
- `FAKE`
- `INSUFFICIENT EVIDENCE` (abstains when visual quality or classifier confidence is inadequate)

---

## Project Structure

```text
Quality_Aware_DeepFake_Detection/
├── configs/
│   └── config.yaml                     # Central paths, preprocessing, and tuned gate thresholds
├── src/
│   ├── video_input.py                  # Stage 1: Video validation & OpenCV metadata
│   ├── frame_sampler.py                # Stage 2: Uniform frame sampling (RGB)
│   ├── face_processor.py               # Stage 3: MTCNN face detection & 1.3x 256x256 crops
│   ├── quality_analyzer.py             # Stage 4: Resolution, blur, brightness, blockiness proxy
│   ├── xception_backbone.py            # DeepfakeBench Xception architecture
│   ├── deepfake_detector.py            # Stage 5: Pretrained Xception inference (P(FAKE))
│   ├── prediction_aggregator.py        # Stage 6: Frame-to-video score aggregation
│   ├── reliability_gate.py             # Stage 7: 3-policy selective gate (No / Conf / Qual+Conf)
│   ├── result_reporter.py              # Stage 8: Structured JSON & dashboard report
│   ├── degradation.py                  # Controlled ffmpeg degradation suite
│   └── pipeline.py                     # Unified end-to-end QADSDPipeline class
├── scripts/
│   ├── gpu_pod.yaml                    # Kubernetes H200 MIG (35GB) pod spec
│   ├── gpu_session.sh                  # Start / check / stop GPU pod
│   ├── download_ffpp_splits.py         # HTTP-Range extractor for FF++ C23 Val & Test splits
│   ├── generate_dataset_and_manifest.py# Balanced splits + controlled degraded MP4 generation
│   ├── run_inference_eval.py           # GPU batch inference across Val, Test & FaceShifter
│   └── tune_and_evaluate.py            # Val-only tuning + Test 3-policy metrics, AURC & plots
├── app/
│   └── streamlit_app.py                # Interactive Streamlit dashboard + benchmark viewer
├── tests/
│   └── test_pipeline.py                # Unit tests for quality & 3-policy gate logic
└── docs/
    └── VIVA_GUIDE.md                   # Viva preparation notes & Q&A
```

---

## Quick Setup & Commands

```bash
# 0. Install dependencies & download pretrained Xception weights (84 MB)
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/download_weights.sh

# (Optional) Download full FF++ C23 Val+Test splits (2.66 GiB) & regenerate degradations
python scripts/download_ffpp_splits.py
python scripts/generate_dataset_and_manifest.py

# 1. Start dedicated GPU pod (DGX cluster)
./scripts/gpu_session.sh start

# 2. Run GPU inference on Val, Test, and FaceShifter splits
kubectl exec qad-sd-gpu-worker -n dgx-s-bmu-soet-240611-restricted -- \
  /workspace/projects/Quality_Aware_DeepFake_Detection/.venv/bin/python scripts/run_inference_eval.py

# 3. Tune thresholds on Val and run full Test evaluation + plots
.venv/bin/python scripts/tune_and_evaluate.py

# 4. Run unit tests
.venv/bin/python -m unittest discover -s tests -v

# 5. Launch Streamlit dashboard
.venv/bin/streamlit run app/streamlit_app.py --server.port 8501
```
