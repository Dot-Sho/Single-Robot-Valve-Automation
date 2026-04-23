#!/usr/bin/env python3
"""Visualize coarse ROI windows on a saved raw camera image.

This is a simple offline helper to check whether a coarse region-based ROI
would fully contain the valve handwheel before wiring it into the pipeline.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2


ROI_PRESETS = {
    "tight_square": (0.30, 0.18, 0.70, 0.82),
    "balanced_square": (0.25, 0.16, 0.75, 0.86),
    "safe_square": (0.22, 0.14, 0.78, 0.90),
    "wide_safe": (0.18, 0.12, 0.82, 0.92),
}


def draw_roi(image_bgr, name: str, roi, color):
    h, w = image_bgr.shape[:2]
    x1 = int(round(w * roi[0]))
    y1 = int(round(h * roi[1]))
    x2 = int(round(w * roi[2]))
    y2 = int(round(h * roi[3]))
    cv2.rectangle(image_bgr, (x1, y1), (x2, y2), color, 3)
    label = f"{name} [{x1},{y1},{x2},{y2}]"
    cv2.putText(
        image_bgr,
        label,
        (max(10, x1), max(30, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2,
        cv2.LINE_AA,
    )


def main():
    parser = argparse.ArgumentParser(description="Visualize coarse ROI presets on an image.")
    parser.add_argument(
        "--image",
        default="Det_Single_Robot/out/camera_debug/raw_image_once.png",
        help="Input image path.",
    )
    parser.add_argument(
        "--output",
        default="Det_Single_Robot/out/coarse_roi_debug/raw_image_once.coarse_roi.png",
        help="Output visualization path.",
    )
    args = parser.parse_args()

    image_path = Path(args.image)
    output_path = Path(args.output)

    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise RuntimeError(f"failed to read image: {image_path}")

    canvas = image_bgr.copy()
    colors = {
        "tight_square": (0, 255, 0),
        "balanced_square": (0, 255, 255),
        "safe_square": (255, 200, 0),
        "wide_safe": (255, 0, 255),
    }

    for name, roi in ROI_PRESETS.items():
        draw_roi(canvas, name, roi, colors[name])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), canvas):
        raise RuntimeError(f"failed to save output image: {output_path}")

    print(f"[coarse-roi] saved visualization to {output_path}")


if __name__ == "__main__":
    main()
