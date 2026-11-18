Save this content as `README.md` in the root of your repository (`/mnt/d/dev/python/Ai labs/lab3/README.md`), then stage, commit, and push it to GitHub.

```markdown
# Construction Site Safety — PPE Detection (Lab 3)

Object detection pipeline using **YOLOv8** to identify personal protective equipment (PPE) and safety compliance violations across construction site imagery.

## Repository Structure

```text
├── configs/
│   └── ppe.yaml              # Dataset configuration (7 target classes)
├── data/
│   └── README.md             # Dataset description and annotation rules
├── reports/
│   ├── figures/              # PR curves, confusion matrices, and visual artifacts
│   └── lab03-report.md       # Detailed experimental results and 10-case error analysis
├── scripts/
│   ├── collect_errors.py     # Validation error extraction and categorization
│   └── evaluate_latency.py   # Inference speed benchmarking
└── README.md

```

## Hardware & Environment

* **OS:** Windows Subsystem for Linux (WSL2 — Ubuntu)
* **GPU:** NVIDIA GeForce RTX 2060 Super (8 GB VRAM)
* **Python:** 3.13
* **Core Dependencies:** `ultralytics`, `torch` (CUDA-enabled), `opencv-python`, `pyyaml`

## Dataset Preparation

The models are trained and evaluated on the **Construction Site Safety (Roboflow)** dataset across **7 classes** (`0`–`6`):

* `0`: `hardhat`
* `1`: `mask`
* `2`: `no-hardhat`
* `3`: `no-mask`
* `4`: `no-safety vest`
* `5`: `person`
* `6`: `safety vest`

*(Note: Out-of-range label index `9` present in raw test annotations is filtered out during validation so evaluation strictly covers indices `0–6`.)*

## Reproducibility Commands

### 1. Training

Run the baseline (**E1**) and scaled-resolution (**E2**) experiments:

```bash
# Experiment E1: YOLOv8n at 640px
yolo detect train data=configs/ppe.yaml model=yolov8n.pt imgsz=640 epochs=50 name=e1_yolov8n_640

# Experiment E2: YOLOv8s at 800px
yolo detect train data=configs/ppe.yaml model=yolov8s.pt imgsz=800 epochs=50 name=e2_yolov8s_800

```

### 2. Evaluation & Benchmarking

Evaluate the trained E2 weights on the test split and run the diagnostic scripts:

```bash
# Run validation metrics on the test split
yolo detect val data=configs/ppe.yaml model=runs/detect/e2_yolov8s_800/weights/best.pt imgsz=800 split=test

# Collect failure cases for error analysis
python3 scripts/collect_errors.py

# Measure per-image inference latency
python3 scripts/evaluate_latency.py

```

## Summary of Results

| Experiment | Model | Image Size | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Inference Speed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **E2** | `yolov8s.pt` | 800 px | 0.879 | 0.689 | **0.750** | 0.388 | 9.3 ms / image |

Full per-class breakdowns, Precision-Recall curves, and the 10-case error gallery are documented in [`reports/lab03-report.md`](https://www.google.com/search?q=reports/lab03-report.md).

