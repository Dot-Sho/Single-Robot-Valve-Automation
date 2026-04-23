#!/usr/bin/env python3
"""Standalone Grounding DINO offline test for valve handwheel localization.

This script does not depend on Dora. It runs an open-source Grounding DINO
model on a local image, saves all detections, and renders the best box.

Typical usage:
  python Det_Single_Robot/scripts/test_grounding_dino_on_images.py \
    --image Det_Single_Robot/out/camera_debug/raw_image_once.png
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


DEFAULT_MODEL_ID = "IDEA-Research/grounding-dino-base"
DEFAULT_TEXT_PROMPT = "valve handwheel . circular handwheel . metal handwheel . valve wheel ."


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def score_detection_heuristic(det, image_shape):
    h, w = image_shape[:2]
    x1, y1, x2, y2 = [float(v) for v in det["box"]]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    area_ratio = (bw * bh) / max(float(w * h), 1.0)
    center_x = 0.5 * (x1 + x2)
    center_y = 0.5 * (y1 + y2)
    dx = (center_x - (w / 2.0)) / max(w / 2.0, 1.0)
    dy = (center_y - (h / 2.0)) / max(h / 2.0, 1.0)
    center_dist = float(np.hypot(dx, dy))
    center_score = clamp01(1.0 - center_dist / 0.85)
    aspect = bw / bh
    aspect_score = clamp01(1.0 - abs(aspect - 1.0) / 0.9)
    area_score = clamp01((area_ratio - 0.015) / 0.12)

    label = str(det.get("label", "")).lower()
    label_score = 0.0
    if "handwheel" in label:
        label_score += 0.70
    if "circular" in label or "circle" in label:
        label_score += 0.20
    if "valve" in label:
        label_score += 0.10
    label_score = clamp01(label_score)

    raw_score = float(det.get("score", 0.0))
    heuristic = (
        0.38 * raw_score
        + 0.27 * label_score
        + 0.20 * area_score
        + 0.10 * center_score
        + 0.05 * aspect_score
    )
    return {
        "raw_score": raw_score,
        "label_score": float(label_score),
        "area_ratio": float(area_ratio),
        "area_score": float(area_score),
        "center_score": float(center_score),
        "aspect": float(aspect),
        "aspect_score": float(aspect_score),
        "heuristic_score": float(heuristic),
    }


def load_grounding_dino():
    try:
        import torch
        from transformers import AutoModelForZeroShotObjectDetection
        from transformers import AutoProcessor
    except Exception as exc:
        raise RuntimeError(
            "Grounding DINO dependencies are unavailable. "
            "Please run this script in an environment with torch and transformers installed. "
            "Recommended packages: torch torchvision transformers pillow opencv-python safetensors"
        ) from exc
    return torch, AutoProcessor, AutoModelForZeroShotObjectDetection


def draw_boxes(image_bgr, detections, top_index):
    canvas = image_bgr.copy()
    for idx, det in enumerate(detections):
        x1, y1, x2, y2 = [int(round(v)) for v in det["box"]]
        color = (0, 255, 0) if idx == top_index else (255, 180, 0)
        thickness = 3 if idx == top_index else 2
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        rank_score = det.get("ranking", {}).get("heuristic_score", 0.0)
        label = f"{det['label']} s={det['score']:.3f} h={rank_score:.3f}"
        cv2.putText(
            canvas,
            label[:100],
            (max(10, x1), max(25, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )
    return canvas


def run_detection(
    image_path: Path,
    model_id: str,
    text_prompt: str,
    box_threshold: float,
    text_threshold: float,
    device: str,
):
    torch, AutoProcessor, AutoModelForZeroShotObjectDetection = load_grounding_dino()

    pil_image = Image.open(image_path).convert("RGB")
    image_bgr = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device)

    inputs = processor(images=pil_image, text=text_prompt, return_tensors="pt")
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs["input_ids"],
        threshold=box_threshold,
        text_threshold=text_threshold,
        target_sizes=[pil_image.size[::-1]],
    )[0]

    detections = []
    boxes = results.get("boxes", [])
    scores = results.get("scores", [])
    labels = results.get("labels", [])
    for box, score, label in zip(boxes, scores, labels):
        det = {
            "box": [float(v) for v in box.tolist()],
            "score": float(score),
            "label": str(label),
        }
        det["ranking"] = score_detection_heuristic(det, image_bgr.shape)
        detections.append(det)

    top_index = None
    if detections:
        top_index = max(
            range(len(detections)),
            key=lambda i: detections[i].get("ranking", {}).get("heuristic_score", 0.0),
        )

    return image_bgr, detections, top_index


def parse_args():
    parser = argparse.ArgumentParser(description="Offline Grounding DINO test on local images.")
    parser.add_argument(
        "--image",
        default="Det_Single_Robot/out/camera_debug/raw_image_once.png",
        help="Input image path.",
    )
    parser.add_argument(
        "--output-dir",
        default="",
        help="Directory to save outputs. Defaults to a timestamped folder under Det_Single_Robot/out.",
    )
    parser.add_argument(
        "--model-id",
        default=DEFAULT_MODEL_ID,
        help="Hugging Face model id for Grounding DINO.",
    )
    parser.add_argument(
        "--text-prompt",
        default=DEFAULT_TEXT_PROMPT,
        help="Grounding prompt text. Use period-separated phrases for better recall.",
    )
    parser.add_argument("--box-threshold", type=float, default=0.20, help="Box confidence threshold.")
    parser.add_argument("--text-threshold", type=float, default=0.20, help="Text matching threshold.")
    parser.add_argument(
        "--device",
        default="cuda",
        help="Torch device, for example cuda or cpu. If cuda is unavailable, the script falls back to cpu.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    image_path = Path(args.image)
    if not image_path.is_file():
        raise RuntimeError(f"input image not found: {image_path}")

    output_dir = Path(args.output_dir) if args.output_dir else Path("Det_Single_Robot/out") / (
        f"grounding_dino_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        import torch

        device = args.device
        if device.startswith("cuda") and not torch.cuda.is_available():
            print("[grounding-dino] cuda unavailable, fallback to cpu")
            device = "cpu"
    except Exception:
        device = "cpu"

    print(
        f"[grounding-dino] start model={args.model_id} image={image_path} "
        f"device={device} output_dir={output_dir}"
    )

    image_bgr, detections, top_index = run_detection(
        image_path=image_path,
        model_id=args.model_id,
        text_prompt=args.text_prompt,
        box_threshold=args.box_threshold,
        text_threshold=args.text_threshold,
        device=device,
    )

    annotated = draw_boxes(image_bgr, detections, top_index)
    stem = image_path.stem
    annotated_path = output_dir / f"{stem}.annotated.png"
    result_path = output_dir / f"{stem}.result.json"
    prompt_path = output_dir / f"{stem}.prompt.txt"
    cv2.imwrite(str(annotated_path), annotated)

    best = detections[top_index] if top_index is not None else None
    result_path.write_text(
        json.dumps(
            {
                "image": str(image_path),
                "model_id": args.model_id,
                "device": device,
                "text_prompt": args.text_prompt,
                "box_threshold": args.box_threshold,
                "text_threshold": args.text_threshold,
                "best_detection": best,
                "ranking_policy": {
                    "summary": "prefer handwheel/circular labels, larger area, near image center, and near-square boxes",
                    "weights": {
                        "raw_score": 0.38,
                        "label_score": 0.27,
                        "area_score": 0.20,
                        "center_score": 0.10,
                        "aspect_score": 0.05,
                    },
                },
                "detections": detections,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    prompt_path.write_text(args.text_prompt, encoding="utf-8")

    print(
        f"[grounding-dino] done detections={len(detections)} "
        f"best={best} annotated={annotated_path}"
    )


if __name__ == "__main__":
    main()
