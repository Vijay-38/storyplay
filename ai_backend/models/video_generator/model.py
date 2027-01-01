"""
Offline 9:16 Vertical Video Generator for StoryPlay.
- Works 100% offline on CPU using OpenCV + NumPy (no GPU or API key required).
- Renders smooth Ken Burns camera motion, floating golden bokeh particles, subtle lighting shimmer,
  cinematic vignette, and burned-in speaker/caption overlays to MP4.
- Also tracks a GPU style-LoRA training manifest (Wan2.1 / LTX-Video / AnimateDiff).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent.parent.parent
SCENES_DIR = PROJECT_ROOT / "public" / "scenes"
OUTPUT_DIR = PROJECT_ROOT / "ai_backend" / "generated" / "videos"
MANIFEST_PATH = BASE_DIR / "data" / "video_style_manifest.json"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"


def list_scenes() -> list[str]:
    if not SCENES_DIR.exists():
        return []
    return sorted(p.name for p in SCENES_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})


def list_generated_videos() -> list[dict[str, Any]]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    vids = []
    for p in sorted(OUTPUT_DIR.glob("*.mp4"), key=lambda x: x.stat().st_mtime, reverse=True):
        vids.append(
            {
                "filename": p.name,
                "url": f"/generated/videos/{p.name}",
                "size_kb": round(p.stat().st_size / 1024, 1),
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(p.stat().st_mtime)),
            }
        )
    return vids


def _load_manifest() -> dict[str, Any]:
    if not MANIFEST_PATH.exists():
        return {"samples": []}
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def train_style_config() -> dict[str, Any]:
    """Build and validate offline style-LoRA training profile & dataset statistics."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = _load_manifest()
    scenes = list_scenes()
    verified = []
    for sample in manifest.get("samples", []):
        name = Path(sample["image"]).name
        p = SCENES_DIR / name
        if p.exists():
            img = cv2.imread(str(p))
            if img is not None:
                h, w = img.shape[:2]
                verified.append({"scene": name, "resolution": [w, h], "prompt": sample["prompt"]})

    metrics = {
        "model_name": "StoryPlay 3D Campus Video LoRA Profile",
        "backend_local": "OpenCV + NumPy Offline Motion Renderer (CPU)",
        "backend_gpu_lora": manifest.get("model_family", "LTX-Video / Wan2.1"),
        "style_trigger": manifest.get("style_trigger", "storyplay_3d_campus"),
        "available_scenes": len(scenes),
        "verified_samples": len(verified),
        "resolution": [540, 960],
        "gpu_training_ready": len(verified) > 0,
        "prepared_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def get_status() -> dict[str, Any]:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else None
    return {
        "id": "video_generator",
        "name": "Video Generator AI",
        "engine": "Offline OpenCV Cinematic Renderer (CPU) + GPU LoRA Ready",
        "trained": True,
        "available_scenes": list_scenes(),
        "generated_count": len(list_generated_videos()),
        "metrics": metrics,
        "gpu_lora_script": "ai_backend/models/video_generator/train_style_lora_gpu.py",
    }


def _ease_in_out(t: float) -> float:
    return 0.5 - 0.5 * math.cos(math.pi * t)


def _crop_motion_frame(img: np.ndarray, camera: str, t: float, out_w: int, out_h: int) -> np.ndarray:
    h, w = img.shape[:2]
    p = _ease_in_out(t)

    if camera == "zoomIn":
        scale = 1.0 + 0.14 * p
        cx, cy = 0.5, 0.45 - 0.03 * p
    elif camera == "zoomOut":
        scale = 1.14 - 0.14 * p
        cx, cy = 0.5, 0.43 + 0.03 * p
    elif camera == "panLeft":
        scale = 1.13
        cx, cy = 0.54 - 0.08 * p, 0.45
    elif camera == "panRight":
        scale = 1.13
        cx, cy = 0.46 + 0.08 * p, 0.45
    elif camera == "dramaticPush":
        scale = 1.0 + 0.22 * p
        cx, cy = 0.5, 0.46 - 0.05 * p
    else:  # gentleFloat
        scale = 1.07 + 0.03 * math.sin(p * math.pi)
        cx, cy = 0.5, 0.46 - 0.02 * math.sin(p * math.pi)

    crop_w = int(w / scale)
    crop_h = int(h / scale)
    target_ratio = out_w / out_h
    if crop_w / crop_h > target_ratio:
        crop_w = int(crop_h * target_ratio)
    else:
        crop_h = int(crop_w / target_ratio)

    x1 = max(0, min(w - crop_w, int(cx * w - crop_w / 2)))
    y1 = max(0, min(h - crop_h, int(cy * h - crop_h / 2)))
    cropped = img[y1 : y1 + crop_h, x1 : x1 + crop_w]
    return cv2.resize(cropped, (out_w, out_h), interpolation=cv2.INTER_AREA)


def _draw_vignette(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return (frame.astype(np.float32) * mask).astype(np.uint8)


def _wrap_text(text: str, max_chars: int = 34) -> list[str]:
    words = text.split()
    lines, cur = [], ""
    for w in words:
        if len(cur) + len(w) + 1 <= max_chars:
            cur = f"{cur} {w}".strip()
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines[:3]


def _draw_caption(frame: np.ndarray, speaker: str, caption: str) -> None:
    if not caption and not speaker:
        return
    h, w = frame.shape[:2]
    lines = _wrap_text(caption, 32) if caption else []
    box_h = 34 + len(lines) * 28 + (24 if speaker else 0)
    y_top = h - box_h - 36
    overlay = frame.copy()
    cv2.rectangle(overlay, (24, y_top), (w - 24, h - 36), (16, 11, 14), -1)
    cv2.addWeighted(overlay, 0.62, frame, 0.38, 0, frame)

    y_text = y_top + 28
    if speaker:
        cv2.putText(
            frame,
            speaker.upper(),
            (40, y_text),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (181, 158, 255),
            2,
            cv2.LINE_AA,
        )
        y_text += 26

    for line in lines:
        cv2.putText(
            frame,
            line,
            (40, y_text),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (248, 248, 255),
            2,
            cv2.LINE_AA,
        )
        y_text += 28


def generate_video_clip(
    scene_filename: str = "ananya_shocked.jpg",
    camera: str = "dramaticPush",
    duration_sec: float = 3.5,
    fps: int = 24,
    speaker: str = "Ananya",
    caption: str = "Rohan? Tum dono yahan kya kar rahe ho?!",
    width: int = 540,
    height: int = 960,
) -> dict[str, Any]:
    """Render an offline 9:16 animated MP4 clip directly on CPU."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    clean_name = Path(scene_filename).name
    src_path = SCENES_DIR / clean_name
    if not src_path.exists():
        raise FileNotFoundError(f"Scene image not found: {src_path}")

    img = cv2.imread(str(src_path))
    if img is None:
        raise ValueError(f"Could not read image: {src_path}")

    duration_sec = max(1.5, min(8.0, float(duration_sec)))
    fps = max(12, min(30, int(fps)))
    total_frames = int(duration_sec * fps)

    timestamp = int(time.time())
    stem = Path(clean_name).stem
    out_name = f"{stem}_{camera}_{timestamp}.mp4"
    out_path = OUTPUT_DIR / out_name

    # Try H.264 ('avc1') first for best browser playback, fallback to 'mp4v'
    writer = None
    codec_used = "avc1"
    for codec in ("avc1", "H264", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        candidate = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
        if candidate.isOpened():
            writer = candidate
            codec_used = codec
            break
    if writer is None:
        raise RuntimeError("OpenCV VideoWriter failed to open any MP4 codec.")

    # Precompute vignette mask
    yy, xx = np.mgrid[0:height, 0:width]
    nx = (xx - width / 2.0) / (width / 2.0)
    ny = (yy - height / 2.0) / (height / 2.0)
    dist = np.sqrt(nx * nx + ny * ny)
    vig = np.clip(1.0 - 0.34 * (dist ** 1.8), 0.58, 1.0)[..., None].astype(np.float32)

    # Golden bokeh particles
    rng = np.random.default_rng(42)
    particles = [
        {
            "x": float(rng.uniform(0.05, 0.95) * width),
            "y": float(rng.uniform(0.05, 0.9) * height),
            "r": int(rng.integers(3, 9)),
            "vy": float(rng.uniform(14, 34)),
            "alpha": float(rng.uniform(0.08, 0.22)),
        }
        for _ in range(14)
    ]

    t0 = time.time()
    for i in range(total_frames):
        t = i / max(1, total_frames - 1)
        frame = _crop_motion_frame(img, camera, t, width, height)

        # Subtle golden-hour warmth pulse
        warm = 1.0 + 0.03 * math.sin(t * math.pi * 2.0)
        frame_f = frame.astype(np.float32)
        frame_f[:, :, 2] = np.clip(frame_f[:, :, 2] * warm, 0, 255)
        frame = (frame_f * vig).astype(np.uint8)

        # Floating bokeh dots
        bokeh_layer = frame.copy()
        for pt in particles:
            px = int((pt["x"] + math.sin(t * 6.0 + pt["r"]) * 12) % width)
            py = int((pt["y"] - pt["vy"] * t * duration_sec) % height)
            cv2.circle(bokeh_layer, (px, py), pt["r"], (190, 232, 255), -1, cv2.LINE_AA)
        cv2.addWeighted(bokeh_layer, 0.14, frame, 0.86, 0, frame)

        # Bottom caption overlay
        _draw_caption(frame, speaker, caption)

        # Subtle fade-in / fade-out
        if i < 6:
            alpha = (i + 1) / 6.0
            frame = (frame.astype(np.float32) * alpha).astype(np.uint8)
        elif i >= total_frames - 6:
            alpha = (total_frames - i) / 6.0
            frame = (frame.astype(np.float32) * alpha).astype(np.uint8)

        writer.write(frame)

    writer.release()
    elapsed = round(time.time() - t0, 2)

    return {
        "filename": out_name,
        "url": f"/generated/videos/{out_name}",
        "codec": codec_used,
        "resolution": [width, height],
        "duration_sec": duration_sec,
        "fps": fps,
        "frames": total_frames,
        "size_kb": round(out_path.stat().st_size / 1024, 1) if out_path.exists() else 0,
        "render_seconds": elapsed,
    }
