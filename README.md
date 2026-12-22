# Hard Hat Detection with YOLOv8

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Ultralytics YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8-purple)
![Gradio](https://img.shields.io/badge/UI-Gradio-orange)
![Dataset](https://img.shields.io/badge/Dataset-Kaggle%20Hard%20Hat%20Detection-20BEFF)

An end-to-end computer vision pipeline for **Personal Protective Equipment (PPE) safety monitoring** using **Ultralytics YOLOv8** and **Gradio**. The system detects workers wearing hard hats (`helmet`) versus unprotected workers (`head`) across images, recorded videos, and live webcam feeds.

---

## Industrial Safety Use Case

Head injuries are among the leading causes of severe workplace accidents across construction sites, warehouses, oil & gas facilities, and manufacturing plants. Manual compliance monitoring does not scale continuously across large sites.

This project provides an automated PPE inspection workflow that can:
- Monitor site cameras or uploaded inspection imagery in real time.
- Distinguish compliant workers (**green: `helmet`**) from unprotected workers (**red: `head`**).
- Compute per-frame and per-video **PPE compliance rates** and flag safety alerts automatically.

---

## Project Structure

```text
yolo-hard-hat-detection/
├── prepare_dataset.py        # Pascal VOC XML -> YOLO converter & 70/20/10 splitter
├── data.yaml                 # Ultralytics dataset configuration (relative paths)
├── train.py                  # Training, val/test evaluation & results/ export CLI
├── tune_threshold.py         # Validation confidence calibration (head recall >= 0.95)
├── train_colab_gpu.ipynb     # Ready-to-run Colab/Kaggle GPU notebook (YOLOv8s, 30 epochs)
├── app.py                    # Gradio web app (Image, Video & Live Webcam detection)
├── requirements.txt          # Python dependencies
├── weights/
│   └── best.pt               # Trained YOLOv8 weights (gitignored — download from GitHub Releases)
└── results/
    ├── metrics.json          # Structured validation & test metrics
    ├── metrics_summary.md    # Markdown metrics summary
    ├── threshold_calibration.json # Calibrated default confidence threshold
    ├── results.png           # Training & validation loss/metric curves
    ├── confusion_matrix.png  # Raw confusion matrix
    ├── confusion_matrix_normalized.png
    └── predictions/          # Annotated test-set prediction samples
```

---

## 1. Setup & Installation

```bash
git clone <your-repo-url>
cd yolo-hard-hat-detection

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Download Pretrained Weights (`best.pt`) from GitHub Releases

Trained `.pt` checkpoints are excluded from Git history (`.gitignore`) and distributed via **GitHub Releases** to keep the repository lightweight.

1. Open the repository's **Releases** page (`https://github.com/<owner>/<repo>/releases`) and download the `best.pt` asset from the latest release.
2. Save it to `weights/best.pt`:

```bash
mkdir -p weights
# Option A: GitHub CLI
gh release download --pattern "best.pt" --dir weights

# Option B: Direct download (replace <owner>, <repo>, and <tag>)
curl -L -o weights/best.pt https://github.com/<owner>/<repo>/releases/download/<tag>/best.pt
```

> **Windows PowerShell:**
> ```powershell
> New-Item -ItemType Directory -Force -Path weights | Out-Null
> Invoke-WebRequest -Uri "https://github.com/<owner>/<repo>/releases/download/<tag>/best.pt" -OutFile "weights/best.pt"
> ```

---

## 2. Dataset Preparation (Pascal VOC to YOLO)

This project uses the Kaggle **[Hard Hat Detection](https://www.kaggle.com/datasets/andrewmvd/hard-hat-detection)** dataset (`andrewmvd/hard-hat-detection`), which contains **5,000 PNG images** and **5,000 Pascal VOC XML annotation files** across 3 classes (`head`, `helmet`, `person`).

1. Download and extract the dataset into the repository root so `images/` and `annotations/` sit alongside `prepare_dataset.py`.
2. Run the conversion & splitting script:

```bash
# Keep all 3 classes: head (0), helmet (1), person (2)
python prepare_dataset.py

# Optional: filter to binary PPE compliance only — head (0) vs helmet (1)
python prepare_dataset.py --helmet-head-only
```

### What `prepare_dataset.py` Does
- Parses every Pascal VOC `.xml` file, clamps out-of-bounds pixel boxes safely, and converts `[xmin, ymin, xmax, ymax]` to normalized YOLO format (`class_id x_center y_center width height`).
- Deterministically splits matched pairs (`seed=42`) into **70% train / 20% val / 10% test**, guaranteeing a 1:1 image-to-label match in every split:

| Split | Images | Labels | `head` (0) | `helmet` (1) | `person` (2) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `dataset/train` | 3,500 | 3,500 | 4,055 | 13,422 | 475 |
| `dataset/val` | 1,000 | 1,000 | 1,150 | 3,712 | 217 |
| `dataset/test` | 500 | 500 | 580 | 1,832 | 59 |
| **Total** | **5,000** | **5,000** | **5,785** | **18,966** | **751** |

- Generates the Ultralytics `data.yaml`:

```yaml
path: ./dataset
train: train/images
val: val/images
test: test/images
nc: 3
names:
  0: head
  1: helmet
  2: person
```

---

## 3. Model Training & Hyperparameters

### Full GPU Training (Recommended: YOLOv8s)

On a CUDA GPU (locally or via the included [`train_colab_gpu.ipynb`](train_colab_gpu.ipynb) on Google Colab T4 / Kaggle GPU, ~10–15 minutes):

```bash
python train.py --model yolov8s.pt --data data.yaml --epochs 30 --imgsz 640 --batch 16
```

**Target training configuration:**
- **Architecture:** `yolov8s.pt` (pretrained on COCO)
- **Epochs:** `30`
- **Image size:** `640 x 640`
- **Batch size:** `16`
- **Optimizer:** Ultralytics `auto` (`AdamW`, cosine/linear LR schedule, mosaic augmentation)

### Local CPU Verification Run

On CPU-only machines, `train.py` supports lightweight overrides for fast pipeline verification:

```bash
python train.py --model yolov8n.pt --epochs 2 --imgsz 320 --batch 8 --fraction 0.1 --name hard_hat_yolov8n_smoke
```

Once GPU-trained weights (`best.pt`) are downloaded from GitHub Releases (or Colab/Kaggle), place them at `weights/best.pt`, refresh all local evaluation metrics/visuals, and recalibrate the `head` recall confidence threshold:

```bash
python train.py --eval-only --weights weights/best.pt --imgsz 640
python tune_threshold.py --weights weights/best.pt --min-recall 0.95 --imgsz 640
```

---

## 4. Evaluation Metrics

### Full GPU Run — YOLOv8s (30 Epochs, `imgsz=640`)

> **Status:** Ready to populate after downloading the final 30-epoch `yolov8s.pt` release checkpoint and running `python train.py --eval-only --weights weights/best.pt --imgsz 640` + `python tune_threshold.py --weights weights/best.pt --min-recall 0.95 --imgsz 640`.

#### Overall Metrics (YOLOv8s, 30 Epochs, `640px`)

| Split | Images | mAP50 | mAP50-95 | Precision | Recall |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Validation** | 1,000 | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` |
| **Test** | 500 | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` |

#### Per-Class Test Metrics (YOLOv8s, 30 Epochs, `640px`)

| Class | Instances | mAP50 | mAP50-95 | Precision | Recall |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `head` (no hard hat) | 580 | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` |
| `helmet` (hard hat) | 1,832 | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` |
| `person` | 59 | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` |

#### Safety Threshold Calibration (`dataset/val`, target `head` recall >= 0.95)

| Target Class | Min Recall Target | Calibrated Confidence (`conf`) | Val Recall @ `conf` | Val Precision @ `conf` |
| :--- | ---: | ---: | ---: | ---: |
| `head` | `0.95` | `<TBD>` | `<TBD>` | `<TBD>` |

---

### Baseline CPU Verification Run — YOLOv8n (2 Epochs, `imgsz=320`, `fraction=0.1`)

The currently checked-in baseline metrics in [`results/metrics.json`](results/metrics.json) and [`results/metrics_summary.md`](results/metrics_summary.md) come from the lightweight CPU pipeline verification run (`yolov8n.pt`, `epochs=2`, `imgsz=320`, `fraction=0.1`):

| Split | Images | mAP50 | mAP50-95 | Precision | Recall |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Validation** | 1,000 | **0.3176** | **0.1751** | **0.6679** | **0.3909** |
| **Test** | 500 | **0.3114** | **0.1692** | **0.6896** | **0.3750** |

| Class (Test Split) | Instances | mAP50 | mAP50-95 | Precision | Recall |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `head` (no hard hat) | 580 | 0.2484 | 0.1278 | 0.2353 | 0.6207 |
| `helmet` (hard hat) | 1,832 | 0.6705 | 0.3745 | 0.8335 | 0.5044 |
| `person` | 59 | 0.0153 | 0.0054 | 1.0000 | 0.0000 |

> **Note:** Even after 2 epochs on 10% of the training split (`350` images at `320px`), the smoke-test detector reaches `0.6705` mAP50 on `helmet`. Replace the `<TBD>` tables above once the full 30-epoch `yolov8s.pt` checkpoint from [`train_colab_gpu.ipynb`](train_colab_gpu.ipynb) is evaluated locally.

### Training Curves & Confusion Matrix

| Training & Validation Curves | Normalized Confusion Matrix |
| :---: | :---: |
| ![Training Results](results/results.png) | ![Normalized Confusion Matrix](results/confusion_matrix_normalized.png) |

---

## 5. Sample Predictions

Annotated predictions generated on unseen images from `dataset/test/images` (full set of 12 samples in [`results/predictions/`](results/predictions/)):

| Sample 1 | Sample 2 |
| :---: | :---: |
| ![Prediction 1](results/predictions/pred_hard_hat_workers843.png) | ![Prediction 2](results/predictions/pred_hard_hat_workers3688.png) |
| **Sample 3** | **Sample 4** |
| ![Prediction 3](results/predictions/pred_hard_hat_workers4813.png) | ![Prediction 4](results/predictions/pred_hard_hat_workers3877.png) |

---

## 6. Running Inference & Gradio Web App

### Launch the Gradio Interface

```bash
python app.py
```

By default, `app.py` automatically loads `weights/best.pt` (downloaded from GitHub Releases or trained locally), initializes the confidence sliders from [`results/threshold_calibration.json`](results/threshold_calibration.json) (remaining adjustable in the UI or via `--conf`), and starts on `http://127.0.0.1:7860` with three tabs:
1. **Image Detection** — Upload an image, paste from clipboard, or capture a webcam snapshot; displays color-coded bounding boxes (`helmet` in green, `head` in red), confidence scores, and a PPE compliance table.
2. **Video Detection** — Upload `.mp4` / `.avi` / `.mov` footage for frame-by-frame detection with an on-frame compliance HUD and aggregate safety summary.
3. **Live Webcam** — Real-time hard hat detection directly from your browser webcam.

Optional CLI flags:

```bash
python app.py --weights weights/best.pt --imgsz 640 --port 7860 --share
```

### CLI Inference (Ultralytics)

```bash
yolo predict model=weights/best.pt source=path/to/image_or_video.mp4 conf=0.25 imgsz=640 save=True
```

---

## License & Acknowledgments

- Dataset: [Hard Hat Detection on Kaggle](https://www.kaggle.com/datasets/andrewmvd/hard-hat-detection) (`andrewmvd/hard-hat-detection`)
- Detection Framework: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- Web UI: [Gradio](https://www.gradio.app/)
