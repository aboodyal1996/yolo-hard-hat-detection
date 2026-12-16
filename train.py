"""
Train and evaluate a YOLOv8 Hard Hat Detection model and export GitHub-ready results.

Usage:
    # Full training (default: yolov8s.pt, 30 epochs, imgsz 640)
    python train.py

    # Custom / faster CPU-friendly run
    python train.py --model yolov8n.pt --epochs 10 --imgsz 416 --batch 8

    # Evaluate existing best.pt weights and regenerate results/
    python train.py --eval-only --weights runs/detect/hard_hat_yolov8s/weights/best.pt
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List

import torch
import yaml
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train YOLOv8 on the Hard Hat Detection dataset, evaluate best.pt, and save sample predictions."
    )
    parser.add_argument("--model", type=str, default="yolov8s.pt", help="Pretrained YOLO model checkpoint (default: yolov8s.pt).")
    parser.add_argument("--data", type=Path, default=Path("data.yaml"), help="Path to data.yaml (default: data.yaml).")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs (default: 30).")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size (default: 640).")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (default: 16).")
    parser.add_argument("--fraction", type=float, default=1.0, help="Fraction of training data to use (0.0-1.0, default: 1.0).")
    parser.add_argument("--device", type=str, default=None, help="Training device (e.g. '0' or 'cpu'). Auto-detects by default.")
    parser.add_argument("--workers", type=int, default=None, help="Dataloader worker count (default: 0 on CPU, 2 on GPU).")
    parser.add_argument("--project", type=str, default=None, help="Ultralytics project output directory (default: Ultralytics runs/detect).")
    parser.add_argument("--name", type=str, default="hard_hat_yolov8s", help="Run name inside project directory.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"), help="Directory for evaluation summary and sample predictions.")
    parser.add_argument("--num-samples", type=int, default=12, help="Number of sample test predictions to save (default: 12).")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold for sample predictions (default: 0.25).")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and only evaluate/predict using --weights.")
    parser.add_argument("--weights", type=Path, default=None, help="Path to best.pt when using --eval-only.")
    return parser.parse_args()


def resolve_device(requested: str | None) -> str:
    if requested is not None:
        return requested
    return "0" if torch.cuda.is_available() else "cpu"


def extract_metrics(val_results: Any, class_names: Dict[int, str]) -> Dict[str, Any]:
    """Extract overall and per-class detection metrics from Ultralytics val output."""
    box = val_results.box
    metrics: Dict[str, Any] = {
        "mAP50": float(box.map50),
        "mAP50-95": float(box.map),
        "precision": float(box.mp),
        "recall": float(box.mr),
        "per_class": {},
    }

    ap_class_index = list(getattr(box, "ap_class_index", []))
    for pos, cls_idx in enumerate(ap_class_index):
        cls_name = class_names.get(int(cls_idx), str(cls_idx))
        p, r, ap50, ap = box.class_result(pos)
        metrics["per_class"][cls_name] = {
            "precision": float(p),
            "recall": float(r),
            "mAP50": float(ap50),
            "mAP50-95": float(ap),
        }

    return metrics


def select_sample_test_images(data_yaml: Path, num_samples: int) -> List[Path]:
    """Select diverse sample images from the test split (preferring images with multiple classes)."""
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    dataset_root = (data_yaml.parent / cfg.get("path", ".")).resolve()
    test_images_dir = dataset_root / cfg.get("test", "test/images")
    test_labels_dir = dataset_root / Path(cfg.get("test", "test/images")).parent / "labels"

    all_images = sorted(p for p in test_images_dir.iterdir() if p.is_file())
    if len(all_images) <= num_samples:
        return all_images

    # Prioritize images covering diverse classes (especially head + helmet + person)
    scored: List[tuple[int, int, Path]] = []
    for img_path in all_images:
        lbl_path = test_labels_dir / f"{img_path.stem}.txt"
        classes_present = set()
        box_count = 0
        if lbl_path.exists():
            lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            box_count = len(lines)
            for ln in lines:
                classes_present.add(ln.split()[0])
        scored.append((len(classes_present), box_count, img_path))

    # Sort descending by class diversity, then reasonable box count (prefer 3-12 boxes for clean visuals)
    scored.sort(key=lambda item: (item[0], -abs(item[1] - 6), item[2].name), reverse=True)
    return [item[2] for item in scored[:num_samples]]


def write_metrics_markdown(
    results_dir: Path,
    weights_path: Path,
    val_metrics: Dict[str, Any],
    test_metrics: Dict[str, Any],
    train_config: Dict[str, Any],
) -> None:
    """Write a clean Markdown evaluation report inside results/."""
    lines = [
        "# Evaluation Results",
        "",
        f"- **Weights:** `{weights_path.as_posix()}`",
        f"- **Model:** `{train_config.get('model')}` | **Epochs:** `{train_config.get('epochs')}` | **Image Size:** `{train_config.get('imgsz')}` | **Device:** `{train_config.get('device')}`",
        "",
        "## Overall Metrics",
        "",
        "| Split | mAP50 | mAP50-95 | Precision | Recall |",
        "| :--- | ---: | ---: | ---: | ---: |",
        f"| Validation | {val_metrics['mAP50']:.4f} | {val_metrics['mAP50-95']:.4f} | {val_metrics['precision']:.4f} | {val_metrics['recall']:.4f} |",
        f"| Test | {test_metrics['mAP50']:.4f} | {test_metrics['mAP50-95']:.4f} | {test_metrics['precision']:.4f} | {test_metrics['recall']:.4f} |",
        "",
        "## Per-Class Test Metrics",
        "",
        "| Class | mAP50 | mAP50-95 | Precision | Recall |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for cls_name, cls_m in test_metrics.get("per_class", {}).items():
        lines.append(
            f"| `{cls_name}` | {cls_m['mAP50']:.4f} | {cls_m['mAP50-95']:.4f} | {cls_m['precision']:.4f} | {cls_m['recall']:.4f} |"
        )

    (results_dir / "metrics_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    workers = args.workers if args.workers is not None else (0 if device == "cpu" else 2)
    print(f"Using device: {device} (CUDA available: {torch.cuda.is_available()}, workers: {workers})")

    run_dir: Path | None = None

    if args.eval_only:
        if args.weights is None or not args.weights.exists():
            raise FileNotFoundError(f"Weights not found: {args.weights}")
        best_weights = args.weights
        run_dir = best_weights.parent.parent
    else:
        print(
            f"Starting training: model={args.model}, data={args.data}, "
            f"epochs={args.epochs}, imgsz={args.imgsz}, batch={args.batch}, fraction={args.fraction}"
        )
        model = YOLO(args.model)
        train_results = model.train(
            data=str(args.data),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            fraction=args.fraction,
            device=device,
            workers=workers,
            project=args.project,
            name=args.name,
            exist_ok=True,
            plots=True,
        )
        run_dir = Path(getattr(train_results, "save_dir", None) or model.trainer.save_dir)
        best_weights = run_dir / "weights" / "best.pt"
        if not best_weights.exists():
            best_weights = run_dir / "weights" / "last.pt"

    print(f"\nEvaluating best weights: {best_weights}")
    best_model = YOLO(str(best_weights))

    cfg = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    raw_names = cfg.get("names", {})
    class_names = (
        {int(k): str(v) for k, v in raw_names.items()}
        if isinstance(raw_names, dict)
        else {i: str(v) for i, v in enumerate(raw_names)}
    )

    val_res = best_model.val(data=str(args.data), split="val", imgsz=args.imgsz, device=device, workers=workers)
    test_res = best_model.val(data=str(args.data), split="test", imgsz=args.imgsz, device=device, workers=workers)

    val_metrics = extract_metrics(val_res, class_names)
    test_metrics = extract_metrics(test_res, class_names)

    # Prepare results/ folder for GitHub documentation
    args.results_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = args.results_dir / "predictions"
    if pred_dir.exists():
        shutil.rmtree(pred_dir)
    pred_dir.mkdir(parents=True, exist_ok=True)

    # Copy key training plots if present
    if run_dir is not None and run_dir.exists():
        for plot_name in ("results.png", "confusion_matrix.png", "confusion_matrix_normalized.png", "PR_curve.png"):
            src_plot = run_dir / plot_name
            if src_plot.exists():
                shutil.copy2(src_plot, args.results_dir / plot_name)

    # Save sample predictions with bounding boxes directly into results/predictions/
    sample_images = select_sample_test_images(args.data, args.num_samples)
    print(f"\nGenerating {len(sample_images)} sample predictions in {pred_dir.as_posix()}...")
    pred_results = best_model.predict(
        source=[str(p) for p in sample_images],
        imgsz=args.imgsz,
        conf=args.conf,
        device=device,
        verbose=False,
    )
    for img_path, res in zip(sample_images, pred_results):
        out_path = pred_dir / f"pred_{img_path.name}"
        res.save(filename=str(out_path))

    train_config = {
        "model": args.model,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "fraction": args.fraction,
        "device": device,
        "weights": best_weights.as_posix(),
    }

    summary_payload = {
        "config": train_config,
        "val": val_metrics,
        "test": test_metrics,
        "sample_predictions": [f"predictions/pred_{p.name}" for p in sample_images],
    }
    (args.results_dir / "metrics.json").write_text(
        json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    write_metrics_markdown(args.results_dir, best_weights, val_metrics, test_metrics, train_config)

    print("\n=== Evaluation Summary ===")
    for label, m in (("Validation", val_metrics), ("Test", test_metrics)):
        print(
            f"  {label:<10} | mAP50: {m['mAP50']:.4f} | mAP50-95: {m['mAP50-95']:.4f} "
            f"| Precision: {m['precision']:.4f} | Recall: {m['recall']:.4f}"
        )
    print(f"\nSaved metrics and {len(sample_images)} annotated predictions to: {args.results_dir.as_posix()}/")


if __name__ == "__main__":
    main()
