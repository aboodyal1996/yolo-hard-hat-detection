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
│   └── best.pt               # Trained YOLOv8s weights (gitignored — download from GitHub Release v1.0.0)
└── results/
    ├── metrics.json          # Structured validation & test metrics (full YOLOv8s run)
    ├── metrics_summary.md    # Markdown metrics summary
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

Model weights are excluded from Git (`.gitignore`). The trained YOLOv8s model (30 epochs, 640px) is available as the `best.pt` asset of the **[GitHub Release v1.0.0](https://github.com/aboodyal1996/yolo-hard-hat-detection/releases/tag/v1.0.0)**. It must be placed at `weights/best.pt`, which is where `app.py` and the commands below expect it:

```bash
mkdir -p weights
# Option A: GitHub CLI
gh release download v1.0.0 --repo aboodyal1996/yolo-hard-hat-detection --pattern "best.pt" --dir weights

# Option B: Direct download
curl -L -o weights/best.pt https://github.com/aboodyal1996/yolo-hard-hat-detection/releases/download/v1.0.0/best.pt
```

> **Windows PowerShell:**
> ```powershell
> New-Item -ItemType Directory -Force -Path weights | Out-Null
> Invoke-WebRequest -Uri "https://github.com/aboodyal1996/yolo-hard-hat-detection/releases/download/v1.0.0/best.pt" -OutFile "weights/best.pt"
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

**Training configuration (used for the results in section 4):**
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

To re-evaluate downloaded weights on the val and test splits (rewrites `results/metrics.json`, `results/metrics_summary.md` and `results/predictions/`):

```bash
python train.py --eval-only --weights weights/best.pt --imgsz 640
```

---

## 4. Results

**Model:** `yolov8s.pt` (COCO-pretrained) | **Epochs:** `30` | **Image size:** `640` | **Batch:** `16` | **Device:** Google Colab T4 GPU

All values below are copied verbatim from [`results/metrics.json`](results/metrics.json) (also summarized in [`results/metrics_summary.md`](results/metrics_summary.md)). Instance counts come from the dataset split table in section 2.

### Overall Metrics

| Split | Images | mAP50 | mAP50-95 | Precision | Recall |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Validation** | 1,000 | 0.6408497141832389 | 0.4243696767244 | 0.9540710254486465 | 0.6025043090803334 |
| **Test** | 500 | 0.6310470008134238 | 0.42463915700665694 | 0.9494636621051401 | 0.5878143351904833 |

### Per-Class Test Metrics

| Class | Instances | mAP50 | mAP50-95 | Precision | Recall |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `head` (no hard hat) | 580 | 0.9157551692659834 | 0.6235121393294808 | 0.9025046295246275 | 0.8655172413793103 |
| `helmet` (hard hat) | 1,832 | 0.9531188814768682 | 0.6391481166420412 | 0.9458863567907928 | 0.8979257641921398 |
| `person` | 59 | 0.024266951697419565 | 0.011257215048448852 | 1.0 | 0.0 |

### What I Learned: Class Imbalance

The dataset is heavily imbalanced: across all splits it has **18,966** `helmet` labels and **5,785** `head` labels, but only **751** `person` labels (475 of them in the training split). The per-class test results follow that imbalance directly:

- `helmet` and `head`, the two classes with thousands of training examples, both reach a test mAP50 above 0.9 (0.9531188814768682 and 0.9157551692659834).
- `person` reaches a test mAP50 of only 0.024266951697419565 and a recall of 0.0: at the confidence threshold used to report precision and recall, the model recovers none of the 59 `person` instances in the test split. Its precision of 1.0 is not a sign of good performance; with zero recall there are no correct detections behind it.
- The overall numbers are the unweighted mean of the three classes, so `person` pulls them down: the overall test recall of 0.5878143351904833 is the mean of 0.8655172413793103, 0.8979257641921398 and 0.0. For the PPE use case (`helmet` vs `head`), the per-class rows are the more meaningful view.

Next steps to address this would be collecting more `person` examples, oversampling images that contain them, or training a two-class `head`/`helmet` model with `python prepare_dataset.py --helmet-head-only`.

---

## 5. Sample Predictions

Annotated predictions on unseen images from `dataset/test/images` (full set of 12 samples in [`results/predictions/`](results/predictions/)):

| No hard hat (`head`) | Mixed hard hat colors | Crowded scene |
| :---: | :---: | :---: |
| ![Prediction: head detections](results/predictions/pred_hard_hat_workers1066.png) | ![Prediction: helmet detections](results/predictions/pred_hard_hat_workers1012.png) | ![Prediction: many helmets](results/predictions/pred_hard_hat_workers105.png) |

---

## 6. Running Inference & Gradio Web App

### Launch the Gradio Interface

```bash
python app.py
```

By default, `app.py` automatically loads `weights/best.pt` (downloaded from GitHub Releases or trained locally), initializes the confidence sliders at `0.25` (adjustable in the UI or via `--conf`), and starts on `http://127.0.0.1:7860` with three tabs:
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
