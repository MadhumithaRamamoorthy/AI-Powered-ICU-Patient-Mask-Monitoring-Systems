import base64
import io
import uuid
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = Path(__file__).resolve().parent.parent
UPLOADS_DIR = BASE_DIR / "uploads"
RESULTS_DIR = BASE_DIR / "results"

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

# Color palette (BGR for OpenCV / RGB for PIL) matching ICU dark-navy & cyan clinical theme
CLASS_COLOR_MAP = {
    "correct": (16, 185, 129),       # emerald
    "displaced": (245, 158, 11),     # amber
    "partially_covered": (249, 115, 22),  # orange
    "removed": (239, 68, 68),        # red
    "uncertain": (168, 85, 247),     # purple
    "patient_face": (6, 182, 212),   # cyan
}


def ensure_dirs() -> None:
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def color_for_class(class_name: str) -> Tuple[int, int, int]:
    norm = class_name.strip().lower().replace("-", "_").replace(" ", "_")
    for key, rgb in CLASS_COLOR_MAP.items():
        if key in norm:
            return rgb
    # Deterministic bright clinical accent for other detected classes
    palette = [
        (34, 211, 238),   # cyan-400
        (45, 212, 191),   # teal-400
        (56, 189, 248),   # sky-400
        (129, 140, 248),  # indigo-400
    ]
    return palette[sum(ord(c) for c in norm) % len(palette)]


def validate_image_bytes(data: bytes, filename: str, max_bytes: int) -> Tuple[int, int]:
    if not data:
        raise ValueError("Uploaded image file is empty.")
    if len(data) > max_bytes:
        raise ValueError(f"Image exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB.")
    ext = Path(filename or "frame.jpg").suffix.lower()
    if ext and ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported image format '{ext}'. Allowed: {', '.join(sorted(ALLOWED_IMAGE_EXTENSIONS))}.")
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.verify()
        with Image.open(io.BytesIO(data)) as img:
            return img.size  # (width, height)
    except Exception as exc:
        raise ValueError(f"Invalid or corrupted image file: {exc}") from exc


def image_bytes_to_base64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def save_original_and_annotated(
    *,
    image_bytes: bytes,
    predictions: List[Dict[str, Any]],
    prefix: str = "img",
    ext: str = ".jpg",
) -> Tuple[str, str]:
    ensure_dirs()
    uid = uuid.uuid4().hex[:12]
    safe_ext = ext.lower() if ext.lower() in {".jpg", ".jpeg", ".png", ".webp"} else ".jpg"
    orig_name = f"{prefix}_{uid}_orig{safe_ext}"
    ann_name = f"{prefix}_{uid}_annotated.jpg"

    orig_path = RESULTS_DIR / orig_name
    orig_path.write_bytes(image_bytes)

    with Image.open(io.BytesIO(image_bytes)) as pil_img:
        rgb_img = pil_img.convert("RGB")
        draw = ImageDraw.Draw(rgb_img)
        font = ImageFont.load_default()
        line_w = max(2, min(rgb_img.size) // 250)

        for pred in predictions:
            x1 = float(pred.get("x1", 0))
            y1 = float(pred.get("y1", 0))
            x2 = float(pred.get("x2", 0))
            y2 = float(pred.get("y2", 0))
            cls_name = str(pred.get("class", "object"))
            conf = float(pred.get("confidence", 0.0))
            rgb = color_for_class(cls_name)

            draw.rectangle([x1, y1, x2, y2], outline=rgb, width=line_w)
            label = f"{cls_name} {conf * 100:.1f}%"
            bbox = draw.textbbox((x1, max(0.0, y1 - 16)), label, font=font)
            pad = 3
            draw.rectangle(
                [bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad],
                fill=rgb,
            )
            draw.text((bbox[0], bbox[1]), label, fill=(10, 15, 28), font=font)

        ann_path = RESULTS_DIR / ann_name
        rgb_img.save(ann_path, format="JPEG", quality=92)

    return orig_name, ann_name


def save_base64_image(b64_str: str, prefix: str = "rf_ann") -> str:
    ensure_dirs()
    if "," in b64_str and b64_str.strip().startswith("data:"):
        b64_str = b64_str.split(",", 1)[1]
    raw = base64.b64decode(b64_str)
    filename = f"{prefix}_{uuid.uuid4().hex[:12]}.jpg"
    (RESULTS_DIR / filename).write_bytes(raw)
    return filename


def extract_video_frames(
    video_path: Path,
    *,
    sample_interval_sec: float = 2.0,
    max_frames: int = 8,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Could not open uploaded video file.")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration_sec = (total_frames / fps) if fps > 0 and total_frames > 0 else 0.0

        step_frames = max(1, int(round(fps * max(0.5, sample_interval_sec))))
        if total_frames > 0 and max_frames > 0:
            min_step = max(1, total_frames // max_frames)
            step_frames = max(step_frames, min_step)

        sampled: List[Dict[str, Any]] = []
        frame_idx = 0

        while len(sampled) < max_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            if ok_enc:
                sampled.append(
                    {
                        "frame_index": frame_idx,
                        "timestamp_sec": round(frame_idx / fps, 2) if fps > 0 else 0.0,
                        "image_bytes": buf.tobytes(),
                        "width": frame.shape[1],
                        "height": frame.shape[0],
                    }
                )
            frame_idx += step_frames
            if total_frames > 0 and frame_idx >= total_frames:
                break

        meta = {
            "fps": round(float(fps), 2),
            "total_frames": total_frames,
            "duration_sec": round(float(duration_sec), 2),
            "width": width,
            "height": height,
        }
        return sampled, meta
    finally:
        cap.release()
