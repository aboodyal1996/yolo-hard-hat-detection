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
import csv
import json
import os
import shutil
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Dict, List

import torch
import yaml
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = "yolov8s.pt"
DEFAULT_EPOCHS = 30
DEFAULT_IMGSZ = 640
DEFAULT_BATCH = 16
DEFAULT_FRACTION = 1.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train YOLOv8 on the Hard Hat Detection dataset, evaluate best.pt, and save sample predictions."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=f"Pretrained YOLO model checkpoint (default: {DEFAULT_MODEL} when training; inferred from checkpoint in --eval-only).",
    )
    parser.add_argument("--data", type=Path, default=Path("data.yaml"), help="Path to data.yaml (default: data.yaml).")
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help=f"Number of training epochs (default: {DEFAULT_EPOCHS} when training; inferred from checkpoint in --eval-only).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=None,
        help=f"Input image size (default: {DEFAULT_IMGSZ} when training; inferred from checkpoint in --eval-only).",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=None,
        help=f"Batch size (default: {DEFAULT_BATCH} when training; inferred from checkpoint in --eval-only).",
    )
    parser.add_argument(
        "--fraction",
        type=float,
        default=None,
        help=f"Fraction of training data to use (0.0-1.0, default: {DEFAULT_FRACTION} when training; inferred from checkpoint in --eval-only).",
    )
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


def to_relative_posix(path_value: Path | str, base_dir: Path | None = None) -> str:
    """Convert a path or model reference to a portable relative POSIX path (never absolute)."""
    raw = str(path_value).strip()
    if not raw:
        return raw

    is_win_abs = PureWindowsPath(raw).is_absolute() or (len(raw) >= 2 and raw[1] == ":" and raw[0].isalpha())
    is_posix_abs = PurePosixPath(raw).is_absolute()
    local_path = Path(raw)

    # Foreign OS absolute path (e.g. '/content/yolov8s.pt' on Windows or 'C:\\...' on Linux)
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


def resolve_eval_run_dir(weights_path: Path) -> Path | None:
    """Locate the Ultralytics training run directory associated with a weights file, if present."""
    resolved = weights_path.resolve()
    if resolved.parent.name == "weights":
        candidate = resolved.parent.parent
        if any((candidate / name).is_file() for name in ("args.yaml", "results.csv", "results.png")):
            return candidate
    if any((resolved.parent / name).is_file() for name in ("args.yaml", "results.csv")):
        return resolved.parent
    return None


def _coerce_imgsz(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, (list, tuple)) and value:
        return _coerce_imgsz(value[0])
    return None


def _read_epochs_from_results_csv(run_dir: Path | None) -> int | None:
    if run_dir is None:
        return None
    csv_path = run_dir / "results.csv"
    if not csv_path.is_file():
        return None
    try:
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            epochs_seen: List[int] = []
            for row in reader:
                cleaned = {k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in row.items() if k}
                if "epoch" in cleaned and cleaned["epoch"]:
                    epochs_seen.append(int(float(cleaned["epoch"])))
            if epochs_seen:
                return max(epochs_seen)
    except (OSError, ValueError):
        return None
    return None


def extract_checkpoint_metadata(
    model: YOLO,
    run_dir: Path | None,
) -> Dict[str, Any]:
    """Extract training metadata (model, epochs, imgsz, batch, fraction) from a checkpoint and/or run dir."""
    ckpt = getattr(model, "ckpt", None)
    ckpt_dict = ckpt if isinstance(ckpt, dict) else {}
    ckpt_args = ckpt_dict.get("train_args")
    ckpt_train_args = ckpt_args if isinstance(ckpt_args, dict) else {}

    run_args: Dict[str, Any] = {}
    if run_dir is not None:
        args_yaml_path = run_dir / "args.yaml"
        if args_yaml_path.is_file():
            try:
                loaded = yaml.safe_load(args_yaml_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    run_args = loaded
            except (OSError, yaml.YAMLError):
                run_args = {}

    def pick(key: str) -> Any:
        val = ckpt_train_args.get(key)
        if val is not None:
            return val
        return run_args.get(key)

    raw_model = pick("model")
    if raw_model is None:
        raw_model = getattr(getattr(model, "model", None), "yaml_file", None)
    model_ref = to_relative_posix(raw_model) if raw_model is not None else None

    epochs = pick("epochs")
    if epochs is not None:
        epochs = int(epochs)
    else:
        train_results = ckpt_dict.get("train_results")
        if isinstance(train_results, dict) and train_results.get("epoch"):
            try:
                epochs = int(max(train_results["epoch"]))
            except (TypeError, ValueError):
                epochs = None
        if epochs is None:
            ckpt_epoch = ckpt_dict.get("epoch")
            if isinstance(ckpt_epoch, int) and ckpt_epoch >= 0:
                epochs = ckpt_epoch + 1
        if epochs is None:
            epochs = _read_epochs_from_results_csv(run_dir)

    imgsz = _coerce_imgsz(pick("imgsz"))
    if imgsz is None:
        overrides = getattr(model, "overrides", None)
        if isinstance(overrides, dict):
            imgsz = _coerce_imgsz(overrides.get("imgsz"))

    batch = pick("batch")
    if isinstance(batch, (int, float)) and not isinstance(batch, bool):
        batch = int(batch)

    fraction = pick("fraction")
    if isinstance(fraction, (int, float)) and not isinstance(fraction, bool):
        fraction = float(fraction)

    return {
        "model": model_ref,
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "fraction": fraction,
    }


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


def _fmt_meta(value: Any, fallback: str = "unknown") -> str:
    return fallback if value is None else str(value)


def build_train_config(
    args: argparse.Namespace,
    best_weights: Path,
    device: str,
    eval_imgsz: int,
    checkpoint_meta: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Assemble exportable config metadata using relative paths and accurate run/checkpoint info."""
    if args.eval_only:
        meta = checkpoint_meta or {}
        model_val = args.model if args.model is not None else meta.get("model")
        epochs_val = args.epochs if args.epochs is not None else meta.get("epochs")
        batch_val = args.batch if args.batch is not None else meta.get("batch")
        fraction_val = args.fraction if args.fraction is not None else meta.get("fraction")
    else:
        model_val = args.model if args.model is not None else DEFAULT_MODEL
        epochs_val = args.epochs if args.epochs is not None else DEFAULT_EPOCHS
        batch_val = args.batch if args.batch is not None else DEFAULT_BATCH
        fraction_val = args.fraction if args.fraction is not None else DEFAULT_FRACTION

    return {
        "model": to_relative_posix(model_val) if model_val is not None else None,
        "epochs": epochs_val,
        "imgsz": eval_imgsz,
        "batch": batch_val,
        "fraction": fraction_val,
        "device": device,
        "weights": to_relative_posix(best_weights),
    }


def write_metrics_markdown(
    results_dir: Path,
    weights_path: Path | str,
    val_metrics: Dict[str, Any],
    test_metrics: Dict[str, Any],
    train_config: Dict[str, Any],
) -> None:
    """Write a clean Markdown evaluation report inside results/."""
    rel_weights = to_relative_posix(train_config.get("weights") or weights_path)
    lines = [
        "# Evaluation Results",
        "",
        f"- **Weights:** `{rel_weights}`",
        (
            f"- **Model:** `{_fmt_meta(train_config.get('model'))}` | "
            f"**Epochs:** `{_fmt_meta(train_config.get('epochs'))}` | "
            f"**Image Size:** `{_fmt_meta(train_config.get('imgsz'))}` | "
            f"**Device:** `{_fmt_meta(train_config.get('device'))}`"
        ),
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
        run_dir = resolve_eval_run_dir(best_weights)
    else:
        train_model = args.model if args.model is not None else DEFAULT_MODEL
        train_epochs = args.epochs if args.epochs is not None else DEFAULT_EPOCHS
        train_imgsz = args.imgsz if args.imgsz is not None else DEFAULT_IMGSZ
        train_batch = args.batch if args.batch is not None else DEFAULT_BATCH
        train_fraction = args.fraction if args.fraction is not None else DEFAULT_FRACTION
        print(
            f"Starting training: model={train_model}, data={args.data}, "
            f"epochs={train_epochs}, imgsz={train_imgsz}, batch={train_batch}, fraction={train_fraction}"
        )
        model = YOLO(train_model)
        train_results = model.train(
            data=str(args.data),
            epochs=train_epochs,
            imgsz=train_imgsz,
            batch=train_batch,
            fraction=train_fraction,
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

    print(f"\nEvaluating best weights: {to_relative_posix(best_weights)}")
    best_model = YOLO(str(best_weights))

    checkpoint_meta: Dict[str, Any] | None = None
    if args.eval_only:
        checkpoint_meta = extract_checkpoint_metadata(best_model, run_dir)
        eval_imgsz = args.imgsz if args.imgsz is not None else (checkpoint_meta.get("imgsz") or DEFAULT_IMGSZ)
    else:
        eval_imgsz = args.imgsz if args.imgsz is not None else DEFAULT_IMGSZ

    cfg = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    raw_names = cfg.get("names", {})
    class_names = (
        {int(k): str(v) for k, v in raw_names.items()}
        if isinstance(raw_names, dict)
        else {i: str(v) for i, v in enumerate(raw_names)}
    )

    val_res = best_model.val(data=str(args.data), split="val", imgsz=eval_imgsz, device=device, workers=workers)
    test_res = best_model.val(data=str(args.data), split="test", imgsz=eval_imgsz, device=device, workers=workers)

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
            dst_plot = args.results_dir / plot_name
            if src_plot.exists() and src_plot.resolve() != dst_plot.resolve():
                shutil.copy2(src_plot, dst_plot)

    # Save sample predictions with bounding boxes directly into results/predictions/
    sample_images = select_sample_test_images(args.data, args.num_samples)
    print(f"\nGenerating {len(sample_images)} sample predictions in {to_relative_posix(pred_dir)}...")
    pred_results = best_model.predict(
        source=[str(p) for p in sample_images],
        imgsz=eval_imgsz,
        conf=args.conf,
        device=device,
        verbose=False,
    )
    for img_path, res in zip(sample_images, pred_results):
        out_path = pred_dir / f"pred_{img_path.name}"
        res.save(filename=str(out_path))

    train_config = build_train_config(
        args=args,
        best_weights=best_weights,
        device=device,
        eval_imgsz=eval_imgsz,
        checkpoint_meta=checkpoint_meta,
    )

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
    print(f"\nSaved metrics and {len(sample_images)} annotated predictions to: {to_relative_posix(args.results_dir)}/")


if __name__ == "__main__":
    main()
