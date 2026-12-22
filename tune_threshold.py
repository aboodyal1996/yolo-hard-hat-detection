"""
Calibrate a YOLO confidence threshold on a validation split to guarantee a target
minimum recall for a safety-critical class (default: `head` recall >= 0.95).

Runs a single batched inference pass at a low confidence floor (`--min-conf 0.001`)
with the same NMS IoU (`--iou 0.45`) and image size (`--imgsz 640`) used by `app.py`.
Because greedy NMS and greedy descending-confidence IoU matching are monotonic in
confidence, evaluating once at `min_conf` yields exact TP/FP/FN counts and exact
recall/precision for every threshold `t >= min_conf`.

Usage:
    python tune_threshold.py
    python tune_threshold.py --weights weights/best.pt --min-recall 0.95 --imgsz 640
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import yaml
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = Path("weights/best.pt")
DEFAULT_DATA_YAML = Path("data.yaml")
DEFAULT_CALIBRATION_PATH = Path("results/threshold_calibration.json")
SWEEP_THRESHOLDS: Tuple[float, ...] = (
    0.001,
    0.002,
    0.005,
    0.01,
    0.02,
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.80,
)


def to_relative_posix(path_value: Path | str, base_dir: Path | None = None) -> str:
    """Convert a path to a portable relative POSIX path (never an absolute machine path)."""
    raw = str(path_value).strip()
    if not raw:
        return raw

    is_win_abs = PureWindowsPath(raw).is_absolute() or (len(raw) >= 2 and raw[1] == ":" and raw[0].isalpha())
    is_posix_abs = PurePosixPath(raw).is_absolute()
    local_path = Path(raw)

    if (is_win_abs or is_posix_abs) and not local_path.is_absolute():
        return PurePosixPath(raw.replace("\\", "/")).name

    roots: List[Path] = []
    if base_dir is not None:
        roots.append(base_dir.resolve())
    cwd = Path.cwd().resolve()
    if cwd not in roots:
        roots.append(cwd)
    if PROJECT_ROOT not in roots:
        roots.append(PROJECT_ROOT)

    if local_path.is_absolute():
        resolved = local_path.resolve()
        for root in roots:
            try:
                return resolved.relative_to(root).as_posix()
            except ValueError:
                continue
        if resolved.exists():
            try:
                return Path(os.path.relpath(resolved, roots[0])).as_posix()
            except ValueError:
                return resolved.name
        return resolved.name

    resolved = (roots[0] / local_path).resolve()
    for root in roots:
        try:
            return resolved.relative_to(root).as_posix()
        except ValueError:
            continue
    return PurePosixPath(raw.replace("\\", "/")).as_posix()


def load_calibrated_threshold(
    calibration_path: Path = DEFAULT_CALIBRATION_PATH,
    fallback: float = 0.25,
) -> float:
    """Load the calibrated confidence threshold from JSON if available, else return fallback."""
    candidates = [calibration_path]
    if not calibration_path.is_absolute():
        project_candidate = PROJECT_ROOT / calibration_path
        if project_candidate not in candidates:
            candidates.append(project_candidate)

    for path in candidates:
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            val = payload.get("calibrated_conf")
            if isinstance(val, (int, float)) and not isinstance(val, bool) and 0.0 < float(val) < 1.0:
                return float(val)
        except (OSError, ValueError, TypeError):
            continue
    return float(fallback)


def resolve_class_id(data_cfg: Dict[str, Any], target_class: str) -> int:
    raw_names = data_cfg.get("names", {})
    if isinstance(raw_names, dict):
        name_to_id = {str(v).strip().lower(): int(k) for k, v in raw_names.items()}
    else:
        name_to_id = {str(v).strip().lower(): idx for idx, v in enumerate(raw_names)}

    key = target_class.strip().lower()
    if key not in name_to_id:
        raise ValueError(f"Target class '{target_class}' not found in data.yaml names: {raw_names}")
    return name_to_id[key]


def box_iou_xyxy(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between boxes_a (N, 4) and boxes_b (M, 4) in xyxy pixel coordinates."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

    lt = np.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
    rb = np.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    wh = np.clip(rb - lt, 0.0, None)
    inter = wh[:, :, 0] * wh[:, :, 1]

    area_a = np.clip(boxes_a[:, 2] - boxes_a[:, 0], 0.0, None) * np.clip(boxes_a[:, 3] - boxes_a[:, 1], 0.0, None)
    area_b = np.clip(boxes_b[:, 2] - boxes_b[:, 0], 0.0, None) * np.clip(boxes_b[:, 3] - boxes_b[:, 1], 0.0, None)
    union = np.clip(area_a[:, None] + area_b[None, :] - inter, 1e-9, None)
    return inter / union


def yolo_to_xyxy(yolo_boxes: np.ndarray, img_w: int, img_h: int) -> np.ndarray:
    """Convert normalized YOLO [x_center, y_center, width, height] boxes to pixel [x1, y1, x2, y2]."""
    if len(yolo_boxes) == 0:
        return np.zeros((0, 4), dtype=np.float64)
    xc = yolo_boxes[:, 0] * img_w
    yc = yolo_boxes[:, 1] * img_h
    bw = yolo_boxes[:, 2] * img_w
    bh = yolo_boxes[:, 3] * img_h
    return np.stack([xc - bw / 2.0, yc - bh / 2.0, xc + bw / 2.0, yc + bh / 2.0], axis=1)


def match_predictions_to_gt(
    pred_xyxy: np.ndarray,
    pred_confs: np.ndarray,
    gt_xyxy: np.ndarray,
    match_iou: float = 0.50,
) -> Tuple[List[float], List[float]]:
    """
    Greedily match predictions (sorted descending by confidence) to ground-truth boxes.

    Returns (tp_confs, fp_confs).
    """
    if len(pred_confs) == 0:
        return [], []

    order = np.argsort(-pred_confs, kind="mergesort")
    pred_xyxy = pred_xyxy[order]
    pred_confs = pred_confs[order]

    if len(gt_xyxy) == 0:
        return [], [float(c) for c in pred_confs]

    ious = box_iou_xyxy(pred_xyxy, gt_xyxy)
    matched_gt = np.zeros(len(gt_xyxy), dtype=bool)
    tp_confs: List[float] = []
    fp_confs: List[float] = []

    for pred_idx in range(len(pred_confs)):
        row = ious[pred_idx]
        best_gt = -1
        best_iou = match_iou
        for gt_idx in range(len(gt_xyxy)):
            if matched_gt[gt_idx]:
                continue
            if row[gt_idx] >= best_iou:
                best_iou = float(row[gt_idx])
                best_gt = gt_idx
        conf_val = float(pred_confs[pred_idx])
        if best_gt >= 0:
            matched_gt[best_gt] = True
            tp_confs.append(conf_val)
        else:
            fp_confs.append(conf_val)

    return tp_confs, fp_confs


def metrics_at_threshold(
    tp_confs: np.ndarray,
    fp_confs: np.ndarray,
    total_gt: int,
    threshold: float,
) -> Dict[str, Any]:
    """Compute exact TP/FP/FN, recall, precision, and F1 at a given confidence threshold."""
    tp = int(np.sum(tp_confs >= threshold))
    fp = int(np.sum(fp_confs >= threshold))
    fn = int(total_gt - tp)
    recall = float(tp / total_gt) if total_gt > 0 else 0.0
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 1.0
    f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "conf": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "gt_total": int(total_gt),
    }


def _floor_decimals(value: float, decimals: int) -> float:
    scale = 10**decimals
    return math.floor(value * scale) / scale


def find_highest_conf_for_min_recall(
    tp_confs: Sequence[float],
    fp_confs: Sequence[float],
    total_gt: int,
    min_recall: float = 0.95,
    min_conf: float = 0.001,
    decimals: int = 4,
    sweep_thresholds: Sequence[float] = SWEEP_THRESHOLDS,
) -> Dict[str, Any]:
    """
    Find the highest confidence threshold `t >= min_conf` keeping recall >= `min_recall`.

    Floors the selected threshold to `decimals` places so rounding never drops recall below
    the target. If the model cannot reach `min_recall` even at `min_conf`, selects the
    highest threshold preserving the maximum achievable recall and sets
    `achieved_min_recall = False`.
    """
    if total_gt <= 0:
        raise ValueError("total_gt must be positive.")

    tp_arr = np.sort(np.asarray(tp_confs, dtype=np.float64))[::-1]
    fp_arr = np.asarray(fp_confs, dtype=np.float64)

    max_achievable_recall = float(len(tp_arr) / total_gt)
    needed_tp = int(math.ceil(round(min_recall * total_gt, 12)))
    needed_tp = max(1, min(total_gt, needed_tp))

    if len(tp_arr) >= needed_tp:
        achieved = True
        exact_conf = float(tp_arr[needed_tp - 1])
        calibrated_conf = max(min_conf, _floor_decimals(exact_conf, decimals))
    else:
        achieved = False
        exact_conf = float(tp_arr[-1]) if len(tp_arr) > 0 else float(min_conf)
        calibrated_conf = max(min_conf, _floor_decimals(exact_conf, decimals))

    calibrated_metrics = metrics_at_threshold(tp_arr, fp_arr, total_gt, calibrated_conf)
    sweep = [metrics_at_threshold(tp_arr, fp_arr, total_gt, t) for t in sweep_thresholds if t >= min_conf - 1e-12]

    return {
        "achieved_min_recall": achieved,
        "max_achievable_recall": max_achievable_recall,
        "exact_threshold": exact_conf,
        "calibrated_conf": calibrated_conf,
        "metrics_at_calibrated_conf": calibrated_metrics,
        "sweep": sweep,
    }


def load_split_gt(
    data_yaml: Path,
    split: str,
    target_class_id: int,
    recall_only: bool = False,
) -> List[Tuple[Path, np.ndarray]]:
    """Load `(image_path, gt_yolo_boxes)` pairs for `split` and `target_class_id`."""
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    dataset_root = (data_yaml.parent / cfg.get("path", ".")).resolve()
    split_rel = cfg.get(split)
    if not split_rel:
        raise ValueError(f"Split '{split}' not found in {data_yaml}")

    images_dir = dataset_root / split_rel
    labels_dir = dataset_root / Path(split_rel).parent / "labels"
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    items: List[Tuple[Path, np.ndarray]] = []
    for img_path in sorted(p for p in images_dir.iterdir() if p.is_file()):
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        boxes: List[List[float]] = []
        if lbl_path.is_file():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) >= 5 and int(parts[0]) == target_class_id:
                    boxes.append([float(x) for x in parts[1:5]])
        if recall_only and not boxes:
            continue
        arr = np.asarray(boxes, dtype=np.float64) if boxes else np.zeros((0, 4), dtype=np.float64)
        items.append((img_path, arr))
    return items


def tune_confidence_threshold(
    weights: Path = DEFAULT_WEIGHTS,
    data_yaml: Path = DEFAULT_DATA_YAML,
    split: str = "val",
    target_class: str = "head",
    min_recall: float = 0.95,
    imgsz: int = 640,
    nms_iou: float = 0.45,
    match_iou: float = 0.50,
    min_conf: float = 0.001,
    batch: int = 16,
    device: str | None = None,
    recall_only: bool = False,
    output_path: Path | None = DEFAULT_CALIBRATION_PATH,
) -> Dict[str, Any]:
    """Run a single-pass validation sweep and return calibration results."""
    if not weights.is_file():
        raise FileNotFoundError(f"Weights not found: {weights}")
    if not data_yaml.is_file():
        raise FileNotFoundError(f"data.yaml not found: {data_yaml}")

    data_cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    target_class_id = resolve_class_id(data_cfg, target_class)
    items = load_split_gt(data_yaml, split, target_class_id, recall_only=recall_only)

    total_gt = sum(len(gt) for _, gt in items)
    if total_gt == 0:
        raise RuntimeError(f"No ground-truth instances found for class '{target_class}' in split '{split}'.")

    resolved_device = device if device is not None else ("0" if torch.cuda.is_available() else "cpu")
    print(
        f"Tuning confidence threshold for '{target_class}' (id={target_class_id}) on '{split}' "
        f"({len(items)} images, {total_gt} GT boxes, imgsz={imgsz}, nms_iou={nms_iou}, "
        f"match_iou={match_iou}, min_recall={min_recall:.2f}, batch={batch}, device={resolved_device})...",
        flush=True,
    )

    model = YOLO(str(weights))
    all_tp_confs: List[float] = []
    all_fp_confs: List[float] = []

    chunk_size = max(1, int(batch))
    processed = 0
    for start in range(0, len(items), chunk_size):
        chunk = items[start : start + chunk_size]
        results = model.predict(
            source=[str(p) for p, _ in chunk],
            imgsz=imgsz,
            conf=min_conf,
            iou=nms_iou,
            max_det=300,
            device=resolved_device,
            verbose=False,
        )
        for (_, gt_yolo), result in zip(chunk, results):
            img_h, img_w = result.orig_shape
            gt_xyxy = yolo_to_xyxy(gt_yolo, img_w=img_w, img_h=img_h)

            boxes = result.boxes
            if boxes is not None and len(boxes) > 0:
                cls_ids = boxes.cls.cpu().numpy().astype(int)
                mask = cls_ids == target_class_id
                pred_xyxy = boxes.xyxy.cpu().numpy()[mask].astype(np.float64)
                pred_confs = boxes.conf.cpu().numpy()[mask].astype(np.float64)
            else:
                pred_xyxy = np.zeros((0, 4), dtype=np.float64)
                pred_confs = np.zeros((0,), dtype=np.float64)

            tp_c, fp_c = match_predictions_to_gt(pred_xyxy, pred_confs, gt_xyxy, match_iou=match_iou)
            all_tp_confs.extend(tp_c)
            all_fp_confs.extend(fp_c)

        processed += len(chunk)
        if processed % (chunk_size * 4) == 0 or processed == len(items):
            print(f"  Processed {processed}/{len(items)} images...", flush=True)

    tuning = find_highest_conf_for_min_recall(
        tp_confs=all_tp_confs,
        fp_confs=all_fp_confs,
        total_gt=total_gt,
        min_recall=min_recall,
        min_conf=min_conf,
    )

    payload: Dict[str, Any] = {
        "weights": to_relative_posix(weights),
        "data": to_relative_posix(data_yaml),
        "split": split,
        "images_evaluated": len(items),
        "recall_only": recall_only,
        "target_class": target_class,
        "target_class_id": target_class_id,
        "target_min_recall": float(min_recall),
        "imgsz": int(imgsz),
        "nms_iou": float(nms_iou),
        "match_iou": float(match_iou),
        "min_conf": float(min_conf),
        "device": resolved_device,
        **tuning,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")

    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Find the highest confidence threshold on dataset/val that keeps target-class recall >= min_recall."
    )
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="Path to YOLO weights (default: weights/best.pt).")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_YAML, help="Path to data.yaml (default: data.yaml).")
    parser.add_argument("--split", type=str, default="val", choices=("val", "test", "train"), help="Dataset split to calibrate on (default: val).")
    parser.add_argument("--target-class", type=str, default="head", help="Class name to calibrate recall for (default: head).")
    parser.add_argument("--min-recall", type=float, default=0.95, help="Minimum required recall for target class (default: 0.95).")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size (default: 640, matching app.py).")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold (default: 0.45, matching app.py).")
    parser.add_argument("--match-iou", type=float, default=0.50, help="IoU threshold for matching predictions to ground truth (default: 0.50).")
    parser.add_argument("--min-conf", type=float, default=0.001, help="Low confidence floor for single-pass sweep (default: 0.001).")
    parser.add_argument("--batch", type=int, default=16, help="Inference batch size (default: 16).")
    parser.add_argument("--device", type=str, default=None, help="Inference device ('0' or 'cpu'). Auto-detects by default.")
    parser.add_argument(
        "--recall-only",
        action="store_true",
        help="Evaluate only images containing target-class GT boxes (identical recall/threshold, faster on CPU; precision is over that subset).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_CALIBRATION_PATH,
        help=f"Output JSON path (default: {DEFAULT_CALIBRATION_PATH.as_posix()}).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = tune_confidence_threshold(
        weights=args.weights,
        data_yaml=args.data,
        split=args.split,
        target_class=args.target_class,
        min_recall=args.min_recall,
        imgsz=args.imgsz,
        nms_iou=args.iou,
        match_iou=args.match_iou,
        min_conf=args.min_conf,
        batch=args.batch,
        device=args.device,
        recall_only=args.recall_only,
        output_path=args.output,
    )

    m = result["metrics_at_calibrated_conf"]
    print("\n=== Threshold Calibration Summary ===")
    print(f"  Weights            : {result['weights']}")
    print(f"  Target             : {result['target_class']} recall >= {result['target_min_recall']:.2f} on {result['split']}")
    print(f"  Max achievable rec : {result['max_achievable_recall']:.4f}")
    print(f"  Target met         : {result['achieved_min_recall']}")
    print(f"  Calibrated conf    : {result['calibrated_conf']:.4f} (exact: {result['exact_threshold']:.6f})")
    print(
        f"  Metrics @ conf     : recall={m['recall']:.4f} ({m['tp']}/{m['gt_total']}), "
        f"precision={m['precision']:.4f}, f1={m['f1']:.4f}, fp={m['fp']}"
    )
    if args.output is not None:
        print(f"  Saved report       : {to_relative_posix(args.output)}")


if __name__ == "__main__":
    main()
