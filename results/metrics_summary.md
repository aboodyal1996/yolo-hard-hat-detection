# Evaluation Results

- **Weights:** `weights/best.pt` (GitHub Release v1.0.0)
- **Model:** `yolov8s.pt` | **Epochs:** `30` | **Image Size:** `640` | **Device:** Google Colab T4 GPU

Metrics are copied verbatim from [`metrics.json`](metrics.json). Model, epochs and image size come from the training
arguments stored in `best.pt`; the device is not recorded in `metrics.json`.

## Overall Metrics

| Split | mAP50 | mAP50-95 | Precision | Recall |
| :--- | ---: | ---: | ---: | ---: |
| Validation | 0.6408497141832389 | 0.4243696767244 | 0.9540710254486465 | 0.6025043090803334 |
| Test | 0.6310470008134238 | 0.42463915700665694 | 0.9494636621051401 | 0.5878143351904833 |

## Per-Class Test Metrics

| Class | mAP50 | mAP50-95 | Precision | Recall |
| :--- | ---: | ---: | ---: | ---: |
| `head` | 0.9157551692659834 | 0.6235121393294808 | 0.9025046295246275 | 0.8655172413793103 |
| `helmet` | 0.9531188814768682 | 0.6391481166420412 | 0.9458863567907928 | 0.8979257641921398 |
| `person` | 0.024266951697419565 | 0.011257215048448852 | 1.0 | 0.0 |
