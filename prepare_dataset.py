"""
Prepare the Kaggle Hard Hat Detection dataset (Pascal VOC XML -> YOLO format).

Converts XML annotations in `annotations/` paired with images in `images/` into:
  dataset/
    train/{images,labels}  (70%)
    val/{images,labels}    (20%)
    test/{images,labels}   (10%)

And writes a matching `data.yaml` for Ultralytics YOLO training.
"""

from __future__ import annotations

import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import yaml

# ---------------------------------------------------------------------------
# Configuration (override via CLI flags if desired)
# ---------------------------------------------------------------------------
ALL_CLASSES: List[str] = ["head", "helmet", "person"]
HELMET_HEAD_CLASSES: List[str] = ["head", "helmet"]

# Set to True (or pass --helmet-head-only) to keep only 'head' and 'helmet'
FILTER_HELMET_HEAD_ONLY: bool = False

IMAGES_DIR = Path("images")
ANNOTATIONS_DIR = Path("annotations")
OUTPUT_DIR = Path("dataset")
DATA_YAML_PATH = Path("data.yaml")

SPLIT_RATIOS: Tuple[float, float, float] = (0.70, 0.20, 0.10)  # train, val, test
RANDOM_SEED: int = 42
MAX_WORKERS: int = 8


def get_class_list(helmet_head_only: bool) -> List[str]:
    """Return the active ordered class list based on the filter flag."""
    return list(HELMET_HEAD_CLASSES if helmet_head_only else ALL_CLASSES)


def voc_to_yolo_bbox(
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
    img_width: int,
    img_height: int,
) -> Tuple[float, float, float, float] | None:
    """Convert Pascal VOC pixel box to normalized YOLO (x_center, y_center, w, h)."""
    if img_width <= 0 or img_height <= 0:
        return None

    # Clamp coordinates to image boundaries
    xmin = max(0.0, min(float(img_width), xmin))
    ymin = max(0.0, min(float(img_height), ymin))
    xmax = max(0.0, min(float(img_width), xmax))
    ymax = max(0.0, min(float(img_height), ymax))

    box_w = xmax - xmin
    box_h = ymax - ymin
    if box_w <= 0.0 or box_h <= 0.0:
        return None

    x_center = (xmin + xmax) / 2.0 / img_width
    y_center = (ymin + ymax) / 2.0 / img_height
    norm_w = box_w / img_width
    norm_h = box_h / img_height

    # Clamp normalized outputs to [0.0, 1.0] for float precision safety
    x_center = max(0.0, min(1.0, x_center))
    y_center = max(0.0, min(1.0, y_center))
    norm_w = max(0.0, min(1.0, norm_w))
    norm_h = max(0.0, min(1.0, norm_h))

    return x_center, y_center, norm_w, norm_h


def parse_voc_xml(
    xml_path: Path,
    class_to_id: Dict[str, int],
) -> Tuple[str, List[str], Counter, int]:
    """
    Parse one Pascal VOC XML file into YOLO label lines.

    Returns:
        (image_filename, yolo_lines, class_counts, skipped_invalid_boxes)
    """
    root = ET.parse(xml_path).getroot()
    filename = (root.findtext("filename") or "").strip()

    size_node = root.find("size")
    if size_node is None:
        raise ValueError(f"Missing <size> tag in {xml_path}")
    img_w = int(float(size_node.findtext("width", "0")))
    img_h = int(float(size_node.findtext("height", "0")))

    yolo_lines: List[str] = []
    class_counts: Counter = Counter()
    skipped_boxes = 0

    for obj in root.findall("object"):
        class_name = (obj.findtext("name") or "").strip()
        if class_name not in class_to_id:
            continue

        bndbox = obj.find("bndbox")
        if bndbox is None:
            skipped_boxes += 1
            continue

        xmin = float(bndbox.findtext("xmin", "0"))
        ymin = float(bndbox.findtext("ymin", "0"))
        xmax = float(bndbox.findtext("xmax", "0"))
        ymax = float(bndbox.findtext("ymax", "0"))

        yolo_box = voc_to_yolo_bbox(xmin, ymin, xmax, ymax, img_w, img_h)
        if yolo_box is None:
            skipped_boxes += 1
            continue

        class_id = class_to_id[class_name]
        xc, yc, bw, bh = yolo_box
        yolo_lines.append(f"{class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        class_counts[class_name] += 1

    return filename, yolo_lines, class_counts, skipped_boxes


def discover_pairs(images_dir: Path, annotations_dir: Path) -> List[Tuple[Path, Path]]:
    """Match every XML annotation in `annotations_dir` to its image in `images_dir`."""
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir.resolve()}")
    if not annotations_dir.is_dir():
        raise FileNotFoundError(f"Annotations directory not found: {annotations_dir.resolve()}")

    images_by_name = {p.name: p for p in images_dir.iterdir() if p.is_file()}
    images_by_stem = {p.stem: p for p in images_by_name.values()}

    xml_files = sorted(p for p in annotations_dir.iterdir() if p.is_file() and p.suffix.lower() == ".xml")
    pairs: List[Tuple[Path, Path]] = []
    missing_images: List[str] = []

    for xml_path in xml_files:
        img_path = images_by_stem.get(xml_path.stem)
        if img_path is None:
            # Fallback to <filename> inside XML
            root = ET.parse(xml_path).getroot()
            fname = (root.findtext("filename") or "").strip()
            img_path = images_by_name.get(fname)

        if img_path is None:
            missing_images.append(xml_path.name)
            continue

        pairs.append((img_path, xml_path))

    if missing_images:
        print(f"Warning: {len(missing_images)} annotations had no matching image (first 5: {missing_images[:5]})")

    return pairs


def split_pairs(
    pairs: Sequence[Tuple[Path, Path]],
    ratios: Tuple[float, float, float],
    seed: int,
) -> Dict[str, List[Tuple[Path, Path]]]:
    """Deterministically shuffle and split pairs into train / val / test."""
    train_ratio, val_ratio, test_ratio = ratios
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")

    shuffled = list(pairs)
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    total = len(shuffled)
    n_train = int(total * train_ratio)
    n_val = int(total * val_ratio)

    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }


def write_data_yaml(data_yaml_path: Path, output_dir: Path, classes: Sequence[str]) -> None:
    """Write a standard Ultralytics YOLO `data.yaml` with relative paths."""
    rel_dataset_path = output_dir.as_posix()
    if not rel_dataset_path.startswith("./") and not output_dir.is_absolute():
        rel_dataset_path = f"./{rel_dataset_path}"

    config = {
        "path": rel_dataset_path,
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(classes),
        "names": {idx: name for idx, name in enumerate(classes)},
    }

    with data_yaml_path.open("w", encoding="utf-8", newline="\n") as f:
        yaml.safe_dump(config, f, sort_keys=False)


def process_single_item(
    img_path: Path,
    xml_path: Path,
    dst_images_dir: Path,
    dst_labels_dir: Path,
    class_to_id: Dict[str, int],
) -> Tuple[Counter, int, bool]:
    """Convert one XML to YOLO `.txt` and copy its corresponding image."""
    _, yolo_lines, class_counts, skipped_boxes = parse_voc_xml(xml_path, class_to_id)

    dst_img_path = dst_images_dir / img_path.name
    dst_lbl_path = dst_labels_dir / f"{img_path.stem}.txt"

    shutil.copyfile(img_path, dst_img_path)
    label_content = "\n".join(yolo_lines) + ("\n" if yolo_lines else "")
    dst_lbl_path.write_text(label_content, encoding="utf-8", newline="\n")

    return class_counts, skipped_boxes, len(yolo_lines) == 0


def verify_output(output_dir: Path, sample_count: int = 3) -> None:
    """Verify 1-to-1 image/label alignment in every split and print sample labels."""
    print("\nVerification:")
    for split in ("train", "val", "test"):
        img_dir = output_dir / split / "images"
        lbl_dir = output_dir / split / "labels"

        img_stems = {p.stem for p in img_dir.iterdir() if p.is_file()}
        lbl_stems = {p.stem for p in lbl_dir.iterdir() if p.is_file() and p.suffix == ".txt"}

        missing_labels = img_stems - lbl_stems
        orphan_labels = lbl_stems - img_stems
        if missing_labels or orphan_labels:
            raise RuntimeError(
                f"Mismatch in '{split}': {len(missing_labels)} missing labels, "
                f"{len(orphan_labels)} orphan labels."
            )
        print(f"  {split:<5}: {len(img_stems):>4} images | {len(lbl_stems):>4} labels | 1:1 match OK")

    train_labels = sorted((output_dir / "train" / "labels").glob("*.txt"))
    print(f"\nSample YOLO labels (first {min(sample_count, len(train_labels))} from train):")
    for lbl_path in train_labels[:sample_count]:
        lines = lbl_path.read_text(encoding="utf-8").strip().splitlines()
        preview = lines[:5]
        extra = f" ... (+{len(lines) - 5} more)" if len(lines) > 5 else ""
        print(f"  {lbl_path.as_posix()} ({len(lines)} boxes):")
        for line in preview:
            print(f"    {line}")
        if extra:
            print(f"   {extra}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert Pascal VOC Hard Hat Detection dataset to YOLO format and split train/val/test."
    )
    parser.add_argument(
        "--helmet-head-only",
        action="store_true",
        default=FILTER_HELMET_HEAD_ONLY,
        help="Filter classes to only 'head' and 'helmet' (excludes 'person').",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=IMAGES_DIR,
        help=f"Source images directory (default: {IMAGES_DIR}).",
    )
    parser.add_argument(
        "--annotations-dir",
        type=Path,
        default=ANNOTATIONS_DIR,
        help=f"Source XML annotations directory (default: {ANNOTATIONS_DIR}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help=f"Output YOLO dataset directory (default: {OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--data-yaml",
        type=Path,
        default=DATA_YAML_PATH,
        help=f"Path to generated data.yaml (default: {DATA_YAML_PATH}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help=f"Random seed for deterministic splitting (default: {RANDOM_SEED}).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=MAX_WORKERS,
        help=f"Worker threads for parallel conversion/copying (default: {MAX_WORKERS}).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    classes = get_class_list(args.helmet_head_only)
    class_to_id = {name: idx for idx, name in enumerate(classes)}

    print(f"Classes ({len(classes)}): {class_to_id}")
    print(f"Discovering image/XML pairs from '{args.images_dir}' and '{args.annotations_dir}'...")
    pairs = discover_pairs(args.images_dir, args.annotations_dir)
    print(f"Found {len(pairs)} matched image/XML pairs.")

    splits = split_pairs(pairs, SPLIT_RATIOS, seed=args.seed)

    # Recreate split directories cleanly so re-runs never leave stale files behind
    for split_name in ("train", "val", "test"):
        split_root = args.output_dir / split_name
        if split_root.exists():
            shutil.rmtree(split_root)
        (split_root / "images").mkdir(parents=True, exist_ok=True)
        (split_root / "labels").mkdir(parents=True, exist_ok=True)

    total_skipped = 0
    total_empty_labels = 0
    split_class_counts: Dict[str, Counter] = {}

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        for split_name in ("train", "val", "test"):
            dst_images_dir = args.output_dir / split_name / "images"
            dst_labels_dir = args.output_dir / split_name / "labels"

            futures = [
                executor.submit(
                    process_single_item,
                    img_path,
                    xml_path,
                    dst_images_dir,
                    dst_labels_dir,
                    class_to_id,
                )
                for img_path, xml_path in splits[split_name]
            ]

            split_counter: Counter = Counter()
            for fut in futures:
                counts, skipped, is_empty = fut.result()
                split_counter.update(counts)
                total_skipped += skipped
                if is_empty:
                    total_empty_labels += 1

            split_class_counts[split_name] = split_counter

    write_data_yaml(args.data_yaml, args.output_dir, classes)
    print(f"\nWrote {args.data_yaml.as_posix()} successfully.")

    print("\nClass distribution by split:")
    for split_name in ("train", "val", "test"):
        counts_str = ", ".join(f"{c}: {split_class_counts[split_name][c]}" for c in classes)
        print(f"  {split_name:<5} ({len(splits[split_name]):>4} images) -> {counts_str}")

    if total_skipped:
        print(f"\nSkipped invalid bounding boxes: {total_skipped}")
    if total_empty_labels:
        print(f"Images with empty label files (after class filtering): {total_empty_labels}")

    verify_output(args.output_dir)


if __name__ == "__main__":
    main()
