"""
Gradio Web Application for Hard Hat (PPE) Safety Detection using YOLOv8.

Supports:
  - Image upload / clipboard / webcam snapshot
  - Video upload with frame-by-frame bounding boxes and safety HUD
  - Live webcam stream detection

Usage:
    python app.py
    python app.py --weights weights/best.pt --port 7860
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import gradio as gr
import numpy as np
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CALIBRATION_PATH = Path("results/threshold_calibration.json")
CALIBRATION_CONF_KEY = "calibrated_conf"
CONF_MIN: float = 0.05
CONF_MAX: float = 0.95
CONF_STEP: float = 0.01
FALLBACK_DEFAULT_CONF: float = 0.25


def _parse_valid_conf(value: Any) -> float | None:
    """Return a validated float strictly > 0 and within [CONF_MIN, CONF_MAX], else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    conf = float(value)
    if not math.isfinite(conf) or conf <= 0.0 or not (CONF_MIN <= conf <= CONF_MAX):
        return None
    return conf


def resolve_default_conf(
    cli_conf: float | None = None,
    calibration_path: Path = DEFAULT_CALIBRATION_PATH,
    fallback: float = FALLBACK_DEFAULT_CONF,
) -> float:
    """Resolve and validate the default confidence threshold from CLI or calibration JSON."""
    safe_fallback = _parse_valid_conf(fallback)
    if safe_fallback is None:
        safe_fallback = FALLBACK_DEFAULT_CONF

    if cli_conf is not None:
        valid_cli = _parse_valid_conf(cli_conf)
        if valid_cli is not None:
            return valid_cli
        print(
            f"Warning: --conf={cli_conf!r} is outside [{CONF_MIN}, {CONF_MAX}] or invalid; "
            f"falling back to {safe_fallback:.2f}."
        )
        return safe_fallback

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
        except (OSError, ValueError):
            continue
        if isinstance(payload, dict):
            valid_cal = _parse_valid_conf(payload.get(CALIBRATION_CONF_KEY))
            if valid_cal is not None:
                return valid_cal

    return safe_fallback

# Semantic BGR colors for OpenCV drawing (high contrast for safety monitoring)
CLASS_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "helmet": (94, 197, 34),   # Green — compliant (wearing hard hat)
    "head": (68, 68, 239),     # Red   — safety alert (no hard hat)
    "person": (246, 130, 59),  # Blue  — person bounding box
}
DEFAULT_COLOR_BGR: Tuple[int, int, int] = (0, 191, 255)


def discover_weights(explicit_path: str | None = None) -> Path:
    """Locate trained best.pt weights cleanly across standard project locations."""
    candidates: List[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    env_path = os.environ.get("HARD_HAT_WEIGHTS")
    if env_path:
        candidates.append(Path(env_path))

    candidates.extend([
        Path("weights/best.pt"),
        Path("best.pt"),
        Path("results/best.pt"),
    ])

    for path in candidates:
        if path.is_file():
            return path

    runs_dir = Path("runs")
    if runs_dir.is_dir():
        found = sorted(
            runs_dir.rglob("weights/best.pt"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if found:
            return found[0]

    raise FileNotFoundError(
        "Could not find trained 'best.pt' weights. Place 'best.pt' in 'weights/best.pt' "
        "or pass --weights path/to/best.pt."
    )


def annotate_frame_bgr(
    frame_bgr: np.ndarray,
    result,
    draw_hud: bool = False,
) -> Tuple[np.ndarray, Counter]:
    """Draw color-coded bounding boxes, confidence scores, and optional safety HUD."""
    annotated = frame_bgr.copy()
    counts: Counter = Counter()
    names = result.names

    h, w = annotated.shape[:2]
    thickness = max(2, int(round(min(h, w) / 250)))
    font_scale = max(0.5, min(h, w) / 700.0)

    if result.boxes is not None and len(result.boxes) > 0:
        boxes_xyxy = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        cls_ids = result.boxes.cls.cpu().numpy().astype(int)

        for (x1, y1, x2, y2), conf, cls_id in zip(boxes_xyxy, confs, cls_ids):
            cls_name = str(names.get(int(cls_id), cls_id))
            counts[cls_name] += 1
            color = CLASS_COLORS_BGR.get(cls_name.lower(), DEFAULT_COLOR_BGR)

            p1 = (max(0, int(x1)), max(0, int(y1)))
            p2 = (min(w - 1, int(x2)), min(h - 1, int(y2)))
            cv2.rectangle(annotated, p1, p2, color, thickness)

            label = f"{cls_name} {conf:.2f}"
            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness - 1)
            )
            label_y = max(th + baseline + 4, p1[1])
            bg_top_left = (p1[0], label_y - th - baseline - 4)
            bg_bottom_right = (min(w - 1, p1[0] + tw + 6), label_y)
            cv2.rectangle(annotated, bg_top_left, bg_bottom_right, color, -1)
            cv2.putText(
                annotated,
                label,
                (p1[0] + 3, label_y - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                max(1, thickness - 1),
                cv2.LINE_AA,
            )

    if draw_hud:
        helmets = counts.get("helmet", 0)
        heads = counts.get("head", 0)
        hud_text = f"Hard Hat: {helmets} | No Hard Hat: {heads}"
        hud_color = (68, 68, 239) if heads > 0 else (94, 197, 34)
        cv2.rectangle(annotated, (8, 8), (min(w - 8, 360), 42), (20, 20, 20), -1)
        cv2.rectangle(annotated, (8, 8), (min(w - 8, 360), 42), hud_color, 2)
        cv2.putText(
            annotated,
            hud_text,
            (16, 31),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return annotated, counts


def format_safety_summary(counts: Counter) -> str:
    """Format a Markdown PPE compliance summary from class counts."""
    helmets = counts.get("helmet", 0)
    heads = counts.get("head", 0)
    persons = counts.get("person", 0)
    workers = helmets + heads

    if heads > 0:
        status = f"### Safety Alert: {heads} worker(s) detected without a hard hat"
    elif helmets > 0:
        status = f"### Compliant: All {helmets} detected worker(s) are wearing hard hats"
    else:
        status = "### No workers detected above the confidence threshold"

    compliance_str = f"{(helmets / workers) * 100:.1f}%" if workers > 0 else "N/A"
    return "\n".join([
        status,
        "",
        "| Metric | Count |",
        "| :--- | ---: |",
        f"| Wearing Hard Hat (`helmet`) | {helmets} |",
        f"| No Hard Hat (`head`) | {heads} |",
        f"| Person (`person`) | {persons} |",
        f"| **PPE Compliance Rate** | **{compliance_str}** |",
    ])


def build_demo(
    model: YOLO,
    weights_path: Path,
    device: str,
    imgsz: int,
    default_conf: float = FALLBACK_DEFAULT_CONF,
) -> gr.Blocks:
    """Create the multi-tab Gradio Blocks interface."""
    default_conf = _parse_valid_conf(default_conf) or FALLBACK_DEFAULT_CONF

    def detect_image(image_rgb: np.ndarray | None, conf: float, iou: float):
        if image_rgb is None:
            return None, "Upload an image or take a snapshot to run detection."

        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        results = model.predict(
            source=image_bgr,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            device=device,
            verbose=False,
        )
        annotated_bgr, counts = annotate_frame_bgr(image_bgr, results[0], draw_hud=False)
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
        return annotated_rgb, format_safety_summary(counts)

    def detect_video(video_path: str | None, conf: float, iou: float, frame_stride: int):
        if not video_path:
            return None, "Upload a video file (`.mp4`, `.avi`, `.mov`) to run detection."

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None, f"Failed to open video file: `{video_path}`"

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        stride = max(1, int(frame_stride))

        out_file = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
        out_path = out_file.name
        out_file.close()

        writer = cv2.VideoWriter(
            out_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps / stride,
            (width, height),
        )

        processed_frames = 0
        alert_frames = 0
        max_heads = 0
        total_counts: Counter = Counter()
        frame_idx = 0

        try:
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                if frame_idx % stride == 0:
                    results = model.predict(
                        source=frame_bgr,
                        conf=conf,
                        iou=iou,
                        imgsz=imgsz,
                        device=device,
                        verbose=False,
                    )
                    annotated_bgr, counts = annotate_frame_bgr(frame_bgr, results[0], draw_hud=True)
                    writer.write(annotated_bgr)
                    processed_frames += 1
                    total_counts.update(counts)
                    heads_in_frame = counts.get("head", 0)
                    if heads_in_frame > 0:
                        alert_frames += 1
                        max_heads = max(max_heads, heads_in_frame)
                frame_idx += 1
        finally:
            cap.release()
            writer.release()

        summary = "\n".join([
            "### Video Detection Summary",
            "",
            "| Metric | Value |",
            "| :--- | ---: |",
            f"| Frames Analyzed | {processed_frames} (stride={stride}) |",
            f"| Frames With No-Hard-Hat Alert | {alert_frames} |",
            f"| Peak Unprotected Workers in a Frame | {max_heads} |",
            f"| Cumulative `helmet` Detections | {total_counts.get('helmet', 0)} |",
            f"| Cumulative `head` Detections | {total_counts.get('head', 0)} |",
        ])
        return out_path, summary

    def detect_webcam_stream(frame_rgb: np.ndarray | None, conf: float, iou: float):
        if frame_rgb is None:
            return None
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        results = model.predict(
            source=frame_bgr,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            device=device,
            verbose=False,
        )
        annotated_bgr, _ = annotate_frame_bgr(frame_bgr, results[0], draw_hud=True)
        return cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    # Optional local example images (if dataset/test/images exists locally)
    example_images: List[List[object]] = []
    test_img_dir = Path("dataset/test/images")
    if test_img_dir.is_dir():
        for sample_name in ("hard_hat_workers843.png", "hard_hat_workers3688.png", "hard_hat_workers4813.png"):
            sample_path = test_img_dir / sample_name
            if sample_path.is_file():
                example_images.append([str(sample_path), default_conf, 0.45])

    with gr.Blocks(title="Hard Hat (PPE) Detection — YOLOv8") as demo:
        gr.Markdown(
            f"""
            # Hard Hat (PPE) Safety Detection — YOLOv8
            Detect workers wearing hard hats (**green: `helmet`**) vs. workers without hard hats (**red: `head`**)
            across images, videos, and live webcam feeds.

            **Loaded weights:** `{weights_path.as_posix()}` | **Device:** `{device.upper()}` | **Inference size:** `{imgsz}px` | **Default conf:** `{default_conf:.2f}`
            """
        )

        with gr.Tab("Image Detection"):
            with gr.Row():
                with gr.Column(scale=1):
                    img_input = gr.Image(
                        type="numpy",
                        sources=["upload", "webcam", "clipboard"],
                        label="Input Image",
                    )
                    img_conf = gr.Slider(
                        CONF_MIN,
                        CONF_MAX,
                        value=default_conf,
                        step=CONF_STEP,
                        label="Confidence Threshold",
                    )
                    img_iou = gr.Slider(0.10, 0.95, value=0.45, step=0.05, label="IoU Threshold (NMS)")
                    img_btn = gr.Button("Detect Hard Hats", variant="primary")
                with gr.Column(scale=1):
                    img_output = gr.Image(type="numpy", label="Annotated Output")
                    img_summary = gr.Markdown("Upload an image to inspect PPE compliance.")

            img_btn.click(
                fn=detect_image,
                inputs=[img_input, img_conf, img_iou],
                outputs=[img_output, img_summary],
            )
            img_input.change(
                fn=detect_image,
                inputs=[img_input, img_conf, img_iou],
                outputs=[img_output, img_summary],
            )
            if example_images:
                gr.Examples(
                    examples=example_images,
                    inputs=[img_input, img_conf, img_iou],
                    outputs=[img_output, img_summary],
                    fn=detect_image,
                    label="Sample Test Images",
                )

        with gr.Tab("Video Detection"):
            with gr.Row():
                with gr.Column(scale=1):
                    vid_input = gr.Video(label="Upload Video")
                    vid_conf = gr.Slider(
                        CONF_MIN,
                        CONF_MAX,
                        value=default_conf,
                        step=CONF_STEP,
                        label="Confidence Threshold",
                    )
                    vid_iou = gr.Slider(0.10, 0.95, value=0.45, step=0.05, label="IoU Threshold (NMS)")
                    vid_stride = gr.Slider(1, 10, value=2, step=1, label="Frame Stride (process every Nth frame)")
                    vid_btn = gr.Button("Analyze Video", variant="primary")
                with gr.Column(scale=1):
                    vid_output = gr.Video(label="Annotated Video")
                    vid_summary = gr.Markdown("Upload a video and click **Analyze Video**.")

            vid_btn.click(
                fn=detect_video,
                inputs=[vid_input, vid_conf, vid_iou, vid_stride],
                outputs=[vid_output, vid_summary],
            )

        with gr.Tab("Live Webcam"):
            with gr.Row():
                with gr.Column(scale=1):
                    cam_input = gr.Image(
                        sources=["webcam"],
                        streaming=True,
                        type="numpy",
                        label="Webcam Input",
                    )
                    cam_conf = gr.Slider(
                        CONF_MIN,
                        CONF_MAX,
                        value=default_conf,
                        step=CONF_STEP,
                        label="Confidence Threshold",
                    )
                    cam_iou = gr.Slider(0.10, 0.95, value=0.45, step=0.05, label="IoU Threshold (NMS)")
                with gr.Column(scale=1):
                    cam_output = gr.Image(type="numpy", label="Live Safety Detection")

            cam_input.stream(
                fn=detect_webcam_stream,
                inputs=[cam_input, cam_conf, cam_iou],
                outputs=[cam_output],
                time_limit=120,
            )

    return demo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the Gradio Hard Hat Detection app.")
    parser.add_argument("--weights", type=str, default=None, help="Path to trained best.pt weights.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size (default: 640).")
    parser.add_argument(
        "--conf",
        type=float,
        default=None,
        help="Default confidence threshold (defaults to calibrated threshold from results/threshold_calibration.json).",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=DEFAULT_CALIBRATION_PATH,
        help=f"Path to threshold calibration JSON (default: {DEFAULT_CALIBRATION_PATH.as_posix()}).",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Server host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=None, help="Server port (default: auto-select starting at 7860).")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    weights_path = discover_weights(args.weights)
    device = "0" if torch.cuda.is_available() else "cpu"
    default_conf = resolve_default_conf(
        cli_conf=args.conf,
        calibration_path=args.calibration,
        fallback=FALLBACK_DEFAULT_CONF,
    )
    print(f"Loading YOLOv8 weights from: {weights_path} (device={device}, default_conf={default_conf:.2f})")

    model = YOLO(str(weights_path))
    demo = build_demo(
        model=model,
        weights_path=weights_path,
        device=device,
        imgsz=args.imgsz,
        default_conf=default_conf,
    )
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        theme=gr.themes.Soft(),
    )


if __name__ == "__main__":
    main()
