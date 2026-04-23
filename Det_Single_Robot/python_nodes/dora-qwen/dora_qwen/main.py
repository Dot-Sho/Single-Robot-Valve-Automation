import base64
import json
import os
import re
import urllib.request

import numpy as np
import pyarrow as pa
from dora import Node

try:
    import cv2
except Exception:
    cv2 = None


DEFAULT_SYSTEM_PROMPT = """You are a vision detector for industrial valve handwheels.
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

MODELSCOPE_DEFAULT_API_URL = "https://api-inference.modelscope.cn/v1"


def decode_bgr_image(event):
    meta = event.get("metadata", {})
    width = int(meta.get("width", 0))
    height = int(meta.get("height", 0))
    if width <= 0 or height <= 0:
        return None, None

    raw = event["value"].to_numpy(zero_copy_only=False)
    arr = np.array(raw, dtype=np.uint8).ravel()
    if arr.size != width * height * 3:
        return None, None

    image = arr.reshape((height, width, 3))
    encoding = str(meta.get("encoding", "bgr8")).lower()
    if encoding == "rgb8":
        image = image[:, :, ::-1]
    return image, meta


def clamp_bbox(bbox, width, height):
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


def clamp_bbox_with_status(bbox, width, height):
    if bbox is None or len(bbox) < 4:
        return None, False
    raw = [int(round(float(v))) for v in bbox[:4]]
    clamped = clamp_bbox(raw, width, height)
    if clamped is None:
        return None, False
    return clamped, bool(clamped != raw)


def bbox_metrics(bbox, width, height):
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
    if image_bgr is None:
        return None
    height, width = image_bgr.shape[:2]
    x1 = max(0, min(int(round(x1)), width - 1))
    y1 = max(0, min(int(round(y1)), height - 1))
    x2 = max(0, min(int(round(x2)), width))
    y2 = max(0, min(int(round(y2)), height))
    if x2 <= x1 or y2 <= y1:
        return None
    return image_bgr[y1:y2, x1:x2].copy()


def build_center_guidance_crop(image_bgr):
    if image_bgr is None:
        return None, None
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


def normalize_api_url(url):
    url = str(url or "").strip().rstrip("/")
    if not url:
        return ""
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1"):
        return url + "/chat/completions"
    return url


def encode_image_as_data_url(image_bgr):
    if cv2 is None:
        raise RuntimeError("cv2 is required to encode request images for remote VLM calls")
    ok, encoded = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise RuntimeError("failed to encode image as jpeg")
    payload = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{payload}"


def extract_content_text(response_body):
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


def extract_json_candidate(text):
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


def parse_bbox_response(text, width, height):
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
            return None, 0.0, "empty_list"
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


class RemoteQwenDetector:
    def __init__(self):
        self.mode = str(os.getenv("QWEN_MODE", "api")).strip().lower()
        api_url = os.getenv("QWEN_API_URL", MODELSCOPE_DEFAULT_API_URL)
        self.api_url = normalize_api_url(api_url)
        self.api_key = (
            str(os.getenv("QWEN_API_KEY", "")).strip()
            or str(os.getenv("MODELSCOPE_SDK_TOKEN", "")).strip()
            or str(os.getenv("MODELSCOPE_API_TOKEN", "")).strip()
        )
        self.model = (
            str(os.getenv("QWEN_MODEL", "")).strip()
            or str(os.getenv("MODELSCOPE_MODEL_ID", "")).strip()
        )
        self.timeout_s = float(os.getenv("QWEN_REQUEST_TIMEOUT_S", "30.0"))
        self.max_tokens = int(os.getenv("QWEN_MAX_TOKENS", "240"))
        self.temperature = float(os.getenv("QWEN_TEMPERATURE", "0.1"))
        self.min_score = float(os.getenv("QWEN_MIN_SCORE", "0.20"))
        self.bbox_min_side_px = float(os.getenv("QWEN_BBOX_MIN_SIDE_PX", "50"))
        self.bbox_min_aspect = float(os.getenv("QWEN_BBOX_ASPECT_MIN", "0.60"))
        self.bbox_max_aspect = float(os.getenv("QWEN_BBOX_ASPECT_MAX", "1.60"))
        self.bbox_min_area_ratio = float(os.getenv("QWEN_BBOX_MIN_AREA_RATIO", "0.01"))
        self.bbox_max_area_ratio = float(os.getenv("QWEN_BBOX_MAX_AREA_RATIO", "0.70"))
        self.enable_center_crop_guidance = str(os.getenv("QWEN_ENABLE_CENTER_CROP_GUIDANCE", "1")).strip().lower() in [
            "1",
            "true",
            "yes",
        ]
        self.enable_retry_refine = str(os.getenv("QWEN_ENABLE_RETRY_REFINE", "1")).strip().lower() in [
            "1",
            "true",
            "yes",
        ]
        self.reject_edge_touch = str(os.getenv("QWEN_REJECT_EDGE_TOUCH", "0")).strip().lower() in [
            "1",
            "true",
            "yes",
        ]
        self.debug_raw_response = str(os.getenv("QWEN_DEBUG_RAW_RESPONSE", "1")).strip().lower() in [
            "1",
            "true",
            "yes",
        ]
        self.system_prompt = os.getenv("QWEN_SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT)

        if self.mode != "api":
            raise RuntimeError(f"unsupported QWEN_MODE={self.mode}; only 'api' is allowed")
        if not self.is_configured():
            raise RuntimeError(
                "Qwen API is not configured: "
                "QWEN_API_URL(or default ModelScope URL), "
                "QWEN_API_KEY or MODELSCOPE_SDK_TOKEN, "
                "QWEN_MODEL or MODELSCOPE_MODEL_ID are required"
            )

    def is_configured(self):
        return bool(self.api_url and self.api_key and self.model)

    def _build_prompt(self, trigger):
        stage = str(trigger.get("stage", "junction_probe"))
        direction = str(trigger.get("direction", "ccw")).lower()
        return (
            "Detect one valve handwheel. "
            f"Current stage is '{stage}', intended rotation direction is '{direction}'. "
            "Return exactly one bbox. "
            "The target is the circular handwheel near the image center. "
            "Box the outer circular rim only. "
            "Do not include the center shaft, lower support structure, valve stem, or background. "
            "Make the box tight and near-square around the circle."
        )

    def _validate_bbox_quality(self, bbox, width, height):
        m = bbox_metrics(bbox, width, height)
        if m["w"] < self.bbox_min_side_px or m["h"] < self.bbox_min_side_px:
            return False, f"bbox_too_small(w={m['w']:.1f},h={m['h']:.1f})"
        if m["aspect"] < self.bbox_min_aspect or m["aspect"] > self.bbox_max_aspect:
            return False, f"bbox_bad_aspect({m['aspect']:.2f})"
        if m["area_ratio"] < self.bbox_min_area_ratio or m["area_ratio"] > self.bbox_max_area_ratio:
            return False, f"bbox_bad_area_ratio({m['area_ratio']:.3f})"
        if self.reject_edge_touch and m["touch_edge"]:
            return False, "bbox_touch_image_edge"
        return True, "ok"

    def _build_messages(self, image_bgr, trigger, retry_reason="", previous_bbox=None):
        data_url = encode_image_as_data_url(image_bgr)
        content = [{"type": "text", "text": self._build_prompt(trigger)}]
        if retry_reason:
            retry_text = (
                f"Previous bbox was unreliable: {retry_reason}. "
                "Re-evaluate from scratch and return a corrected bbox only if it encloses the full outer rim."
            )
            if previous_bbox is not None:
                retry_text += f" Previous bbox was {previous_bbox}."
            content.append({"type": "text", "text": retry_text})

        if self.enable_center_crop_guidance:
            crop_image_bgr, crop_meta = build_center_guidance_crop(image_bgr)
            if crop_image_bgr is not None and crop_meta is not None:
                crop_url = encode_image_as_data_url(crop_image_bgr)
                content.append(
                    {
                        "type": "text",
                        "text": (
                            "Image 1 is the full frame. Image 2 is a center guidance crop from the same frame "
                            f"covering x={crop_meta['x1']}..{crop_meta['x2']}, y={crop_meta['y1']}..{crop_meta['y2']}. "
                            "Use Image 2 only to identify the correct handwheel, but return bbox_2d in Image 1 original coordinates."
                        ),
                    }
                )
                content.append({"type": "image_url", "image_url": {"url": data_url}})
                content.append({"type": "image_url", "image_url": {"url": crop_url}})
                return [
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": content},
                ]

        content.append({"type": "image_url", "image_url": {"url": data_url}})
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": content},
        ]

    def _request_remote_bbox(self, image_bgr, trigger, retry_reason="", previous_bbox=None):
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": self._build_messages(
                image_bgr,
                trigger,
                retry_reason=retry_reason,
                previous_bbox=previous_bbox,
            ),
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
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            response_body = json.loads(resp.read().decode("utf-8"))
        return extract_content_text(response_body)

    def _detect_once(self, image_bgr, width, height, trigger, retry_reason="", previous_bbox=None):
        text = self._request_remote_bbox(
            image_bgr,
            trigger,
            retry_reason=retry_reason,
            previous_bbox=previous_bbox,
        )
        if self.debug_raw_response:
            compact = " ".join(str(text).split())
            print(f"[qwen] raw response: {compact[:320]}")
        bbox, score, reason, clipped = parse_bbox_response(text, width, height)
        return bbox, float(score), str(reason), bool(clipped)

    def detect(self, image_bgr, width, height, trigger):
        bbox, score, reason, clipped = self._detect_once(image_bgr, width, height, trigger)
        retry_reason = ""
        if bbox is None:
            retry_reason = f"no_bbox:{reason}"
        elif float(score) < self.min_score:
            retry_reason = f"low_score:{score:.2f}:{reason}"
        else:
            valid, gate_reason = self._validate_bbox_quality(bbox, width, height)
            if clipped:
                retry_reason = f"bbox_clipped:{bbox}:{reason}"
            elif not valid:
                retry_reason = f"{gate_reason}:{bbox}:{reason}"

        if retry_reason and self.enable_retry_refine:
            print(f"[qwen] retry refine triggered: {retry_reason}")
            retry_bbox, retry_score, retry_reason_text, retry_clipped = self._detect_once(
                image_bgr,
                width,
                height,
                trigger,
                retry_reason=retry_reason,
                previous_bbox=bbox,
            )
            if retry_bbox is not None:
                bbox = retry_bbox
                score = retry_score
                reason = retry_reason_text
                clipped = retry_clipped

        if bbox is None:
            raise RuntimeError(f"remote detector returned no bbox: reason={reason}, score={score}")
        if float(score) < self.min_score:
            raise RuntimeError(f"remote detector score too low: score={score}, reason={reason}")
        valid, gate_reason = self._validate_bbox_quality(bbox, width, height)
        if not valid:
            raise RuntimeError(
                f"remote detector bbox quality rejected: {gate_reason}, bbox={bbox}, score={score}, reason={reason}"
            )
        return bbox, float(score), reason, "api"


def main():
    node = Node()
    detector = RemoteQwenDetector()
    latest_image = None
    latest_image_meta = None

    print(
        "[qwen] started "
        f"mode={detector.mode} configured={int(detector.is_configured())} "
        f"min_score={detector.min_score:.2f}"
    )

    for event in node:
        if event["type"] != "INPUT":
            continue

        if event["id"] == "image_depth":
            latest_image, latest_image_meta = decode_bgr_image(event)
            continue

        if event["id"] != "vision_trigger":
            continue

        if latest_image is None or latest_image_meta is None:
            print("[qwen] no image frame yet, skip trigger")
            continue

        try:
            trigger = json.loads(event["value"][0].as_py())
        except Exception:
            trigger = {"task_id": "unknown", "valve_id": -1}

        width = int(latest_image_meta.get("width", latest_image.shape[1]))
        height = int(latest_image_meta.get("height", latest_image.shape[0]))

        try:
            bbox, score, reason, source = detector.detect(latest_image, width, height, trigger)
        except Exception as exc:
            print(f"[qwen] detect failed: {exc}")
            continue

        node.send_output(
            "bbox",
            pa.array(bbox),
            metadata={
                "encoding": "xyxy",
                "image_id": "image_depth",
                "task_id": str(trigger.get("task_id", "unknown")),
                "valve_id": int(trigger.get("valve_id", -1)),
                "vision_stage": str(trigger.get("stage", "align")),
                "direction": str(trigger.get("direction", "ccw")).lower(),
                "detector_source": str(source),
                "detector_reason": str(reason),
                "detector_score": float(score),
                "detector_model": str(detector.model),
            },
        )
        print(
            f"[qwen] bbox -> {bbox}, source={source}, score={score:.2f}, "
            f"reason={reason}, trigger={trigger}"
        )


if __name__ == "__main__":
    main()
