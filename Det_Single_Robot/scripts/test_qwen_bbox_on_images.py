#!/usr/bin/env python3
"""Standalone local-image bbox test for the Qwen valve-handwheel detector.

This script uses the same remote VLM request pattern as the dora-qwen node,
but reads images from a local folder instead of Dora camera inputs.

Example:
  python Det_Single_Robot/scripts/test_qwen_bbox_on_images.py

  python Det_Single_Robot/scripts/test_qwen_bbox_on_images.py \
    --image "Det_Single_Robot/Pic/example.png" \
    --model "Qwen/Qwen3-VL-8B-Instruct"
"""

from __future__ import annotations

import argparse
import base64
import json
import numpy as np
import os
import re
import sys
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

try:
    import cv2
except Exception as exc:  # pragma: no cover
    raise RuntimeError("cv2 is required for local image testing") from exc


DEFAULT_BBOX_SYSTEM_PROMPT = """You are a vision detector for industrial valve handwheels.
Return JSON only.
Schema:
{
  "label": "valve_handwheel",
  "bbox_2d": [x1, y1, x2, y2],
  "score": 0.0
}
Rules:
- Detect the circular handwheel only.
- The target is the outer circular rim of the valve handwheel.
- Do NOT include the center shaft, center hub, lower support post, valve stem, table, or background.
- The box must tightly enclose the circular rim itself.
- Prefer a near-square box centered on the circle.
- If no circular handwheel is visible, return:
  {"label":"valve_handwheel","bbox_2d":null,"score":0.0,"reason":"not_found"}
"""

DEFAULT_CENTER_POINT_SYSTEM_PROMPT = """You are a vision detector for industrial valve handwheels.
Return JSON only.
Schema:
{
  "label": "valve_handwheel",
  "center_2d": [x, y],
  "score": 0.0
}
Rules:
- Detect the circular handwheel only.
- Return the pixel center of the outer circular rim of the valve handwheel.
- Do NOT return the center of the lower support post, valve stem, table, or background.
- If no circular handwheel is visible, return:
  {"label":"valve_handwheel","center_2d":null,"score":0.0,"reason":"not_found"}
"""

DEFAULT_REGION_SYSTEM_PROMPT = """You are a vision detector for industrial valve handwheels.
Return JSON only.
Schema:
{
  "label": "valve_handwheel",
  "region_3x3": "left_top | center_top | right_top | left_middle | center_middle | right_middle | left_bottom | center_bottom | right_bottom | not_found",
  "score": 0.0
}
Rules:
- Detect the circular valve handwheel only.
- Report which 3x3 image region contains the center of the handwheel.
- Do NOT use the lower support post, shaft, table, or background as the target.
- If no circular handwheel is visible, return:
  {"label":"valve_handwheel","region_3x3":"not_found","score":0.0,"reason":"not_found"}
"""

MODELSCOPE_DEFAULT_API_URL = "https://api-inference.modelscope.cn/v1"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def normalize_api_url(url: str) -> str:
    url = str(url or "").strip().rstrip("/")
    if not url:
        return ""
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1"):
        return url + "/chat/completions"
    return url


def clamp_bbox(bbox, width: int, height: int):
    if bbox is None or len(bbox) < 4:
        return None
    x1 = int(round(float(bbox[0])))
    y1 = int(round(float(bbox[1])))
    x2 = int(round(float(bbox[2])))
    y2 = int(round(float(bbox[3])))
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(0, min(x2, width - 1))
    y2 = max(0, min(y2, height - 1))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def clamp_bbox_with_status(bbox, width: int, height: int):
    if bbox is None or len(bbox) < 4:
        return None, False
    raw = [int(round(float(v))) for v in bbox[:4]]
    clamped = clamp_bbox(raw, width, height)
    if clamped is None:
        return None, False
    return clamped, bool(clamped != raw)


def bbox_metrics(bbox, width: int, height: int):
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    area = bw * bh
    img_area = max(1.0, float(width * height))
    return {
        "w": bw,
        "h": bh,
        "aspect": bw / bh,
        "area_ratio": area / img_area,
        "touch_edge": bool(x1 <= 0 or y1 <= 0 or x2 >= (width - 1) or y2 >= (height - 1)),
    }


def crop_image(image_bgr, x1, y1, x2, y2):
    height, width = image_bgr.shape[:2]
    x1 = max(0, min(int(round(x1)), width - 1))
    y1 = max(0, min(int(round(y1)), height - 1))
    x2 = max(0, min(int(round(x2)), width))
    y2 = max(0, min(int(round(y2)), height))
    if x2 <= x1 or y2 <= y1:
        return None
    return image_bgr[y1:y2, x1:x2].copy()


def apply_image_variant(image_bgr, variant: str):
    mode = str(variant or "none").strip().lower()
    if mode == "none":
        return image_bgr, "none"
    if mode == "flip_horizontal":
        return cv2.flip(image_bgr, 1), "flip_horizontal"
    if mode == "blank_white":
        return np.full_like(image_bgr, 255), "blank_white"
    if mode == "blank_black":
        return np.zeros_like(image_bgr), "blank_black"
    if mode == "center_crop_resize":
        h, w = image_bgr.shape[:2]
        x1 = int(round(w * 0.22))
        x2 = int(round(w * 0.78))
        y1 = int(round(h * 0.18))
        y2 = int(round(h * 0.90))
        cropped = crop_image(image_bgr, x1, y1, x2, y2)
        if cropped is None:
            return image_bgr, "none"
        resized = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
        return resized, "center_crop_resize"
    raise RuntimeError(f"unsupported image_variant={variant}")


def build_center_guidance_crop(image_bgr):
    height, width = image_bgr.shape[:2]
    x_margin = int(round(width * 0.18))
    y_top = int(round(height * 0.18))
    y_bottom = int(round(height * 0.96))
    crop = crop_image(image_bgr, x_margin, y_top, width - x_margin, y_bottom)
    if crop is None:
        return None, None
    return crop, {
        "x1": int(x_margin),
        "y1": int(y_top),
        "x2": int(width - x_margin),
        "y2": int(y_bottom),
    }


def encode_image_as_data_url(image_bgr, upload_format: str = "jpeg", jpeg_quality: int = 92):
    fmt = str(upload_format or "jpeg").strip().lower()
    if fmt in {"jpg", "jpeg"}:
        ext = ".jpg"
        params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
        mime = "image/jpeg"
    elif fmt == "png":
        ext = ".png"
        params = [int(cv2.IMWRITE_PNG_COMPRESSION), 3]
        mime = "image/png"
    else:
        raise RuntimeError(f"unsupported upload_format={upload_format}")

    ok, encoded = cv2.imencode(ext, image_bgr, params)
    if not ok:
        raise RuntimeError(f"failed to encode image as {fmt}")
    payload = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:{mime};base64,{payload}", encoded.tobytes()


def extract_content_text(response_body) -> str:
    choices = response_body.get("choices", [])
    if not choices:
        raise RuntimeError(f"no choices in response: {response_body}")
    message = choices[0].get("message", {})
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if "text" in item:
                    parts.append(str(item["text"]))
                elif item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
        return "\n".join(parts)
    return str(content)


def extract_json_candidate(text: str) -> str:
    fence_match = re.search(r"```(?:json)?\s*(.*?)```", text, re.IGNORECASE | re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()

    stripped = text.strip()
    if stripped.startswith("{") or stripped.startswith("["):
        return stripped

    start_obj = stripped.find("{")
    end_obj = stripped.rfind("}")
    if start_obj != -1 and end_obj != -1 and end_obj > start_obj:
        return stripped[start_obj : end_obj + 1]

    start_arr = stripped.find("[")
    end_arr = stripped.rfind("]")
    if start_arr != -1 and end_arr != -1 and end_arr > start_arr:
        return stripped[start_arr : end_arr + 1]

    return stripped


def parse_bbox_response(text: str, width: int, height: int):
    candidate = extract_json_candidate(text)
    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError as exc:
        compact = " ".join(str(text).split())
        raise RuntimeError(
            "model response is not valid JSON for bbox parsing; "
            f"candidate_head={candidate[:160]!r}; raw_head={compact[:240]!r}; error={exc}"
        ) from exc

    if isinstance(payload, list):
        if not payload:
            return None, 0.0, "empty_list", False
        payload = payload[0]

    if not isinstance(payload, dict):
        raise RuntimeError(f"unexpected response payload type: {type(payload)}")

    bbox = (
        payload.get("bbox_2d")
        or payload.get("bbox")
        or payload.get("xyxy")
        or payload.get("box")
    )
    score = payload.get("score", payload.get("confidence", 0.0))
    reason = str(payload.get("reason", "ok"))

    if bbox is None:
        return None, float(score), reason, False

    bbox, clipped = clamp_bbox_with_status(bbox, width, height)
    if bbox is None:
        return None, float(score), "invalid_bbox", False
    return bbox, float(score), reason, bool(clipped)


def clamp_center_point(point, width: int, height: int):
    if point is None or len(point) < 2:
        return None
    x = int(round(float(point[0])))
    y = int(round(float(point[1])))
    x = max(0, min(x, width - 1))
    y = max(0, min(y, height - 1))
    return [x, y]


def parse_center_point_response(text: str, width: int, height: int):
    candidate = extract_json_candidate(text)
    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError as exc:
        compact = " ".join(str(text).split())
        raise RuntimeError(
            "model response is not valid JSON for center-point parsing; "
            f"candidate_head={candidate[:160]!r}; raw_head={compact[:240]!r}; error={exc}"
        ) from exc

    if isinstance(payload, list):
        if not payload:
            return None, 0.0, "empty_list"
        payload = payload[0]

    if not isinstance(payload, dict):
        raise RuntimeError(f"unexpected response payload type: {type(payload)}")

    center = (
        payload.get("center_2d")
        or payload.get("center")
        or payload.get("point_2d")
        or payload.get("point")
        or payload.get("xy")
    )
    score = payload.get("score", payload.get("confidence", 0.0))
    reason = str(payload.get("reason", "ok"))

    if center is None:
        return None, float(score), reason

    center = clamp_center_point(center, width, height)
    if center is None:
        return None, float(score), "invalid_center_point"
    return center, float(score), reason


def parse_region_response(text: str):
    candidate = extract_json_candidate(text)
    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError as exc:
        compact = " ".join(str(text).split())
        raise RuntimeError(
            "model response is not valid JSON for region parsing; "
            f"candidate_head={candidate[:160]!r}; raw_head={compact[:240]!r}; error={exc}"
        ) from exc

    if isinstance(payload, list):
        if not payload:
            return None, 0.0, "empty_list"
        payload = payload[0]

    if not isinstance(payload, dict):
        raise RuntimeError(f"unexpected response payload type: {type(payload)}")

    region = payload.get("region_3x3") or payload.get("region")
    score = payload.get("score", payload.get("confidence", 0.0))
    reason = str(payload.get("reason", "ok"))
    if region is None:
        return None, float(score), reason
    return str(region), float(score), reason


@dataclass
class DetectResult:
    image_path: Path
    task_mode: str
    image_variant: str
    bbox: list[int] | None
    center_point: list[int] | None
    region_3x3: str | None
    upload_format: str
    jpeg_quality: int
    score: float
    reason: str
    raw_text: str
    source: str
    clipped: bool
    metrics: dict | None
    encoded_assets: dict | None
    error: str = ""


class RemoteQwenImageTester:
    def __init__(
        self,
        api_url: str,
        api_key: str,
        model: str,
        task_mode: str = "bbox",
        image_variant: str = "none",
        timeout_s: float = 30.0,
        max_tokens: int = 240,
        temperature: float = 0.1,
        system_prompt: str = DEFAULT_BBOX_SYSTEM_PROMPT,
        upload_format: str = "jpeg",
        jpeg_quality: int = 92,
        enable_center_crop_guidance: bool = True,
        debug_raw_response: bool = True,
    ):
        self.api_url = normalize_api_url(api_url)
        self.api_key = str(api_key or "").strip()
        self.model = str(model or "").strip()
        self.task_mode = str(task_mode or "bbox").strip().lower()
        self.image_variant = str(image_variant or "none").strip().lower()
        self.timeout_s = float(timeout_s)
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.system_prompt = system_prompt
        self.upload_format = str(upload_format or "jpeg").strip().lower()
        self.jpeg_quality = int(jpeg_quality)
        self.enable_center_crop_guidance = bool(enable_center_crop_guidance)
        self.debug_raw_response = bool(debug_raw_response)
        if not self.api_url or not self.api_key or not self.model:
            raise RuntimeError("api_url, api_key, and model are required")
        if self.task_mode not in {"bbox", "center_point", "region_description"}:
            raise RuntimeError(f"unsupported task_mode={self.task_mode}")

    def _build_prompt(self, stage: str, direction: str) -> str:
        if self.task_mode == "region_description":
            return (
                "Detect one valve handwheel. "
                f"Current stage is '{stage}', intended rotation direction is '{direction}'. "
                "Return exactly one 3x3 image region. "
                "Split the image into left/center/right and top/middle/bottom. "
                "Report which region contains the center of the circular handwheel. "
                "Do not use the lower support structure, shaft, valve stem, or background as the target."
            )
        if self.task_mode == "center_point":
            return (
                "Detect one valve handwheel. "
                f"Current stage is '{stage}', intended rotation direction is '{direction}'. "
                "Return exactly one center point. "
                "The target is the circular handwheel near the image center. "
                "Return the center point of the outer circular rim only. "
                "Do not return the center of the shaft, lower support structure, valve stem, or background."
            )
        return (
            "Detect one valve handwheel. "
            f"Current stage is '{stage}', intended rotation direction is '{direction}'. "
            "Return exactly one bbox. "
            "The target is the circular handwheel near the image center. "
            "Box the outer circular rim only. "
            "Do not include the center shaft, lower support structure, valve stem, or background. "
            "Make the box tight and near-square around the circle."
        )

    def _build_messages(self, image_bgr, stage: str, direction: str):
        data_url, encoded_main = encode_image_as_data_url(
            image_bgr,
            upload_format=self.upload_format,
            jpeg_quality=self.jpeg_quality,
        )
        content = [{"type": "text", "text": self._build_prompt(stage, direction)}]
        encoded_assets = {"main": encoded_main}

        if self.enable_center_crop_guidance:
            crop_image_bgr, crop_meta = build_center_guidance_crop(image_bgr)
            if crop_image_bgr is not None and crop_meta is not None:
                crop_url, encoded_crop = encode_image_as_data_url(
                    crop_image_bgr,
                    upload_format=self.upload_format,
                    jpeg_quality=self.jpeg_quality,
                )
                encoded_assets["crop"] = encoded_crop
                content.append(
                    {
                        "type": "text",
                        "text": (
                            "Image 1 is the full frame. Image 2 is a center guidance crop from the same frame "
                            f"covering x={crop_meta['x1']}..{crop_meta['x2']}, y={crop_meta['y1']}..{crop_meta['y2']}. "
                            "Use Image 2 only to identify the correct handwheel, but return coordinates in Image 1 original coordinates."
                        ),
                    }
                )
                content.append({"type": "image_url", "image_url": {"url": data_url}})
                content.append({"type": "image_url", "image_url": {"url": crop_url}})
                return [
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": content},
                ], encoded_assets

        content.append({"type": "image_url", "image_url": {"url": data_url}})
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": content},
        ], encoded_assets

    def detect(self, image_path: Path, stage: str, direction: str) -> DetectResult:
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            return DetectResult(
                image_path=image_path,
                task_mode=self.task_mode,
                image_variant=self.image_variant,
                bbox=None,
                center_point=None,
                region_3x3=None,
                upload_format=self.upload_format,
                jpeg_quality=self.jpeg_quality,
                score=0.0,
                reason="read_failed",
                raw_text="",
                source=self.model,
                clipped=False,
                metrics=None,
                encoded_assets=None,
                error=f"failed to read image: {image_path}",
            )

        image_bgr, applied_variant = apply_image_variant(image_bgr, self.image_variant)
        height, width = image_bgr.shape[:2]
        messages, encoded_assets = self._build_messages(image_bgr, stage=stage, direction=direction)
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": messages,
        }
        req = urllib.request.Request(
            self.api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )

        raw_text = ""
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                response_body = json.loads(resp.read().decode("utf-8"))
            raw_text = extract_content_text(response_body)
            if self.debug_raw_response:
                compact = " ".join(str(raw_text).split())
                print(f"[qwen-test] raw response for {image_path.name}: {compact[:400]}")
            bbox = None
            center_point = None
            region_3x3 = None
            clipped = False
            metrics = None
            if self.task_mode == "region_description":
                region_3x3, score, reason = parse_region_response(raw_text)
            elif self.task_mode == "center_point":
                center_point, score, reason = parse_center_point_response(raw_text, width, height)
            else:
                bbox, score, reason, clipped = parse_bbox_response(raw_text, width, height)
                metrics = bbox_metrics(bbox, width, height) if bbox is not None else None
            return DetectResult(
                image_path=image_path,
                task_mode=self.task_mode,
                image_variant=applied_variant,
                bbox=bbox,
                center_point=center_point,
                region_3x3=region_3x3,
                upload_format=self.upload_format,
                jpeg_quality=self.jpeg_quality,
                score=float(score),
                reason=str(reason),
                raw_text=raw_text,
                source=self.model,
                clipped=bool(clipped),
                metrics=metrics,
                encoded_assets=encoded_assets,
            )
        except Exception as exc:
            return DetectResult(
                image_path=image_path,
                task_mode=self.task_mode,
                image_variant=applied_variant,
                bbox=None,
                center_point=None,
                region_3x3=None,
                upload_format=self.upload_format,
                jpeg_quality=self.jpeg_quality,
                score=0.0,
                reason="request_or_parse_failed",
                raw_text=raw_text,
                source=self.model,
                clipped=False,
                metrics=None,
                encoded_assets=encoded_assets,
                error=str(exc),
            )


def discover_images(image_path: str, input_dir: str):
    images = []
    if image_path:
        path = Path(image_path)
        if path.is_file():
            images.append(path)
    else:
        base = Path(input_dir)
        if base.is_dir():
            for path in sorted(base.iterdir()):
                if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
                    images.append(path)
    return images


def draw_result_image(image_path: Path, result: DetectResult, output_path: Path):
    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        return

    if result.bbox is not None:
        x1, y1, x2, y2 = result.bbox
        cv2.rectangle(image_bgr, (x1, y1), (x2, y2), (0, 255, 0), 3)
        label = f"{result.source} score={result.score:.2f} reason={result.reason}"
        cv2.putText(
            image_bgr,
            label[:100],
            (max(10, x1), max(30, y1 - 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
    elif result.center_point is not None:
        cx, cy = result.center_point
        cv2.circle(image_bgr, (cx, cy), 8, (0, 255, 255), -1)
        cv2.circle(image_bgr, (cx, cy), 22, (0, 255, 255), 2)
        label = f"{result.source} center={result.center_point} score={result.score:.2f} reason={result.reason}"
        cv2.putText(
            image_bgr,
            label[:100],
            (max(10, cx + 12), max(30, cy - 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
    elif result.region_3x3 is not None:
        h, w = image_bgr.shape[:2]
        thirds_x = [w // 3, (2 * w) // 3]
        thirds_y = [h // 3, (2 * h) // 3]
        cv2.line(image_bgr, (thirds_x[0], 0), (thirds_x[0], h), (255, 255, 0), 2)
        cv2.line(image_bgr, (thirds_x[1], 0), (thirds_x[1], h), (255, 255, 0), 2)
        cv2.line(image_bgr, (0, thirds_y[0]), (w, thirds_y[0]), (255, 255, 0), 2)
        cv2.line(image_bgr, (0, thirds_y[1]), (w, thirds_y[1]), (255, 255, 0), 2)
        label = f"{result.source} region={result.region_3x3} score={result.score:.2f} reason={result.reason}"
        cv2.putText(
            image_bgr,
            label[:110],
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2,
            cv2.LINE_AA,
        )
    else:
        cv2.putText(
            image_bgr,
            f"FAILED: {result.error[:120]}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image_bgr)


def save_result_files(result: DetectResult, output_dir: Path):
    stem = result.image_path.stem
    payload = {
        "image": str(result.image_path),
        "task_mode": result.task_mode,
        "image_variant": result.image_variant,
        "model": result.source,
        "upload_format": result.upload_format,
        "jpeg_quality": result.jpeg_quality,
        "bbox": result.bbox,
        "center_point": result.center_point,
        "region_3x3": result.region_3x3,
        "score": result.score,
        "reason": result.reason,
        "clipped": result.clipped,
        "metrics": result.metrics,
        "error": result.error,
        "raw_text": result.raw_text,
    }
    json_path = output_dir / f"{stem}.result.json"
    txt_path = output_dir / f"{stem}.raw.txt"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    txt_path.write_text(result.raw_text or result.error or "", encoding="utf-8")
    if result.encoded_assets:
        suffix = ".jpg" if result.upload_format in {"jpg", "jpeg"} else ".png"
        for name, blob in result.encoded_assets.items():
            encoded_path = output_dir / f"{stem}.sent_{name}{suffix}"
            encoded_path.write_bytes(blob)


def parse_args():
    parser = argparse.ArgumentParser(description="Test Qwen bbox detection on local images.")
    parser.add_argument(
        "--task-mode",
        choices=["bbox", "center_point", "region_description"],
        default="bbox",
        help="Choose whether the model should return a bbox, a center point, or only a coarse 3x3 region.",
    )
    parser.add_argument(
        "--image",
        default="",
        help="Single image path. If omitted, all images under --input-dir are used.",
    )
    parser.add_argument(
        "--image-variant",
        choices=["none", "flip_horizontal", "blank_white", "blank_black", "center_crop_resize"],
        default="none",
        help="Apply a deterministic image transform before uploading to the VLM.",
    )
    parser.add_argument(
        "--input-dir",
        default="Det_Single_Robot/Pic",
        help="Directory containing input images.",
    )
    parser.add_argument(
        "--output-dir",
        default="",
        help="Directory to save annotated images and raw results. Defaults to a timestamped out folder.",
    )
    parser.add_argument("--stage", default="junction_probe", help="Vision stage passed to the VLM prompt.")
    parser.add_argument("--direction", default="ccw", help="Valve direction passed to the VLM prompt.")
    parser.add_argument(
        "--model",
        default=os.getenv("QWEN_MODEL", "Qwen/Qwen3-VL-8B-Instruct"),
        help="ModelScope model id.",
    )
    parser.add_argument(
        "--api-url",
        default=os.getenv("QWEN_API_URL", MODELSCOPE_DEFAULT_API_URL),
        help="ModelScope compatible chat completions endpoint.",
    )
    parser.add_argument(
        "--api-key",
        default=(
            os.getenv("QWEN_API_KEY", "").strip()
            or os.getenv("MODELSCOPE_SDK_TOKEN", "").strip()
            or os.getenv("MODELSCOPE_API_TOKEN", "").strip()
        ),
        help="API key. Defaults to environment variables.",
    )
    parser.add_argument("--timeout-s", type=float, default=30.0, help="HTTP request timeout.")
    parser.add_argument("--max-tokens", type=int, default=240, help="max_tokens for the model request.")
    parser.add_argument("--temperature", type=float, default=0.1, help="temperature for the model request.")
    parser.add_argument(
        "--upload-format",
        choices=["jpeg", "png"],
        default="jpeg",
        help="Image encoding format used before upload to the VLM API.",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=92,
        help="JPEG quality when --upload-format=jpeg.",
    )
    parser.add_argument(
        "--disable-center-crop-guidance",
        action="store_true",
        help="Disable the second center guidance crop image.",
    )
    parser.add_argument(
        "--quiet-raw",
        action="store_true",
        help="Do not print the raw model response preview in terminal.",
    )
    parser.add_argument(
        "--system-prompt-file",
        default="",
        help="Optional text file used to override the default system prompt.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    images = discover_images(args.image, args.input_dir)
    if not images:
        print(f"[qwen-test] no images found. image={args.image!r} input_dir={args.input_dir!r}")
        return 1

    if not args.api_key:
        print("[qwen-test] missing API key. Set --api-key or QWEN_API_KEY / MODELSCOPE_SDK_TOKEN.")
        return 1

    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path("Det_Single_Robot/out") / f"qwen_bbox_eval_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.task_mode == "center_point":
        system_prompt = DEFAULT_CENTER_POINT_SYSTEM_PROMPT
    elif args.task_mode == "region_description":
        system_prompt = DEFAULT_REGION_SYSTEM_PROMPT
    else:
        system_prompt = DEFAULT_BBOX_SYSTEM_PROMPT
    if args.system_prompt_file:
        system_prompt = Path(args.system_prompt_file).read_text(encoding="utf-8")

    tester = RemoteQwenImageTester(
        api_url=args.api_url,
        api_key=args.api_key,
        model=args.model,
        task_mode=args.task_mode,
        image_variant=args.image_variant,
        timeout_s=args.timeout_s,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        system_prompt=system_prompt,
        upload_format=args.upload_format,
        jpeg_quality=args.jpeg_quality,
        enable_center_crop_guidance=not args.disable_center_crop_guidance,
        debug_raw_response=not args.quiet_raw,
    )

    print(
        f"[qwen-test] start model={tester.model} task_mode={tester.task_mode} "
        f"image_variant={tester.image_variant} upload_format={tester.upload_format} images={len(images)} "
        f"input_dir={args.input_dir} output_dir={output_dir}"
    )
    failed = 0
    for image_path in images:
        result = tester.detect(image_path, stage=args.stage, direction=args.direction)
        draw_result_path = output_dir / f"{image_path.stem}.annotated.png"
        draw_result_image(image_path, result, draw_result_path)
        save_result_files(result, output_dir)
        if result.error:
            failed += 1
            print(f"[qwen-test] FAIL {image_path.name}: {result.error}")
        else:
            if result.task_mode == "center_point":
                print(
                    f"[qwen-test] OK   {image_path.name}: variant={result.image_variant} center_point={result.center_point} "
                    f"score={result.score:.2f} reason={result.reason}"
                )
            elif result.task_mode == "region_description":
                print(
                    f"[qwen-test] OK   {image_path.name}: variant={result.image_variant} region_3x3={result.region_3x3} "
                    f"score={result.score:.2f} reason={result.reason}"
                )
            else:
                print(
                    f"[qwen-test] OK   {image_path.name}: variant={result.image_variant} bbox={result.bbox} "
                    f"score={result.score:.2f} reason={result.reason} clipped={int(result.clipped)}"
                )

    print(f"[qwen-test] done total={len(images)} failed={failed} output_dir={output_dir}")
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
