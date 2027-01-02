"""
StoryPlay Unified Offline AI Backend (FastAPI)
Serves all 3 offline AI models:
  1. Story Generator AI      (/api/story/*)
  2. Conversation Generator  (/api/conversation/*)
  3. Video Generator AI      (/api/video/*)
Plus one-click full pipeline (/api/pipeline/generate-episode).
"""

from __future__ import annotations

import platform
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from models.story_generator import model as story_model
from models.conversation_generator import model as conv_model
from models.video_generator import model as video_model

BASE_DIR = Path(__file__).resolve().parent
GENERATED_DIR = BASE_DIR / "generated"
GENERATED_DIR.mkdir(parents=True, exist_ok=True)
(GENERATED_DIR / "videos").mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="StoryPlay Offline AI Backend",
    description="Unified FastAPI backend for Story Generator, Conversation Generator, and Video Generator AI models.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/generated", StaticFiles(directory=str(GENERATED_DIR)), name="generated")


# --- Request Schemas ---
class StoryTrainRequest(BaseModel):
    epochs: int = Field(default=35, ge=5, le=200)
    lr: float = Field(default=0.01, gt=0.0, le=0.2)


class StoryGenerateRequest(BaseModel):
    vibe: str = "jealousy_drama"
    custom_title: str | None = None
    protagonist: str = "Ananya"
    rival_boy: str = "Ranbir"
    ex_boy: str = "Rohan"


class ConversationTrainRequest(BaseModel):
    epochs: int = Field(default=80, ge=10, le=300)
    lr: float = Field(default=0.03, gt=0.0, le=0.2)


class ConversationGenerateRequest(BaseModel):
    character: str = "Ranbir"
    emotion: str = "charming"
    context: str = "coffee date in hallway"
    num_suggestions: int = Field(default=3, ge=1, le=5)


class VideoGenerateRequest(BaseModel):
    scene_filename: str = "ananya_shocked.jpg"
    camera: str = "dramaticPush"
    duration_sec: float = Field(default=3.5, ge=1.5, le=8.0)
    fps: int = Field(default=24, ge=12, le=30)
    speaker: str = "Ananya"
    caption: str = "Rohan? Tum dono yahan kya kar rahe ho?!"


# --- Health & Status ---
@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "hardware": {
            "platform": platform.system(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "device": "cuda" if torch.cuda.is_available() else "cpu",
        },
        "models": {
            "story_generator": story_model.get_status(),
            "conversation_generator": conv_model.get_status(),
            "video_generator": video_model.get_status(),
        },
    }


# --- 1. Story Generator Endpoints ---
@app.get("/api/story/status")
def story_status():
    return story_model.get_status()


@app.post("/api/story/train")
def story_train(req: StoryTrainRequest):
    try:
        metrics = story_model.train_story_model(epochs=req.epochs, lr=req.lr)
        return {"ok": True, "metrics": metrics}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/story/generate")
def story_generate(req: StoryGenerateRequest):
    return story_model.generate_episode(
        vibe=req.vibe,
        custom_title=req.custom_title,
        protagonist=req.protagonist,
        rival_boy=req.rival_boy,
        ex_boy=req.ex_boy,
    )


# --- 2. Conversation Generator Endpoints ---
@app.get("/api/conversation/status")
def conv_status():
    return conv_model.get_status()


@app.post("/api/conversation/train")
def conv_train(req: ConversationTrainRequest):
    try:
        metrics = conv_model.train_conversation_model(epochs=req.epochs, lr=req.lr)
        return {"ok": True, "metrics": metrics}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/conversation/generate")
def conv_generate(req: ConversationGenerateRequest):
    return conv_model.generate_dialogue(
        character=req.character,
        emotion=req.emotion,
        context=req.context,
        num_suggestions=req.num_suggestions,
    )


# --- 3. Video Generator Endpoints ---
@app.get("/api/video/status")
def vid_status():
    return video_model.get_status()


@app.get("/api/video/list")
def vid_list():
    return {"videos": video_model.list_generated_videos()}


@app.post("/api/video/train")
def vid_train():
    try:
        metrics = video_model.train_style_config()
        return {"ok": True, "metrics": metrics}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/video/generate")
def vid_generate(req: VideoGenerateRequest):
    try:
        clip = video_model.generate_video_clip(
            scene_filename=req.scene_filename,
            camera=req.camera,
            duration_sec=req.duration_sec,
            fps=req.fps,
            speaker=req.speaker,
            caption=req.caption,
        )
        return {"ok": True, "video": clip}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# --- Full Pipeline ---
@app.post("/api/pipeline/generate-episode")
def pipeline_generate_episode(req: StoryGenerateRequest):
    episode = story_model.generate_episode(
        vibe=req.vibe,
        custom_title=req.custom_title,
        protagonist=req.protagonist,
        rival_boy=req.rival_boy,
        ex_boy=req.ex_boy,
    )
    opening_dialogue = conv_model.generate_dialogue(
        character=req.rival_boy,
        emotion="charming",
        context=req.vibe.replace("_", " "),
        num_suggestions=1,
    )
    if opening_dialogue["suggestions"] and "rival_entry" in episode["nodes"]:
        episode["nodes"]["rival_entry"]["line"] = opening_dialogue["suggestions"][0]["text"]
    return {"ok": True, "episode": episode}


# --- Kaggle Live Image Generation Proxy ---
KAGGLE_LIVE_STATE: dict[str, Any] = {"url": "", "connected": False, "gpu": "", "model": ""}


class KaggleConnectRequest(BaseModel):
    url: str


class KaggleGenerateLiveRequest(BaseModel):
    prompt: str
    character: str = "None"
    width: int = Field(default=768, ge=512, le=1024)
    height: int = Field(default=1344, ge=768, le=1536)
    steps: int = Field(default=8, ge=4, le=35)
    guidance_scale: float = Field(default=2.0, ge=1.0, le=12.0)
    seed: int = -1


@app.get("/api/kaggle/prompts")
def kaggle_prompts():
    import json

    prompt_path = BASE_DIR.parent / "kaggle" / "story_prompts.json"
    if not prompt_path.exists():
        raise HTTPException(status_code=404, detail="kaggle/story_prompts.json not found")
    return json.loads(prompt_path.read_text(encoding="utf-8"))


@app.get("/api/kaggle/status")
def kaggle_status():
    return KAGGLE_LIVE_STATE


@app.post("/api/kaggle/connect")
def kaggle_connect(req: KaggleConnectRequest):
    import json
    import urllib.request

    url = req.url.strip().rstrip("/")
    if not url.startswith("http"):
        raise HTTPException(status_code=400, detail="Enter a valid https://... tunnel URL from Kaggle.")
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        KAGGLE_LIVE_STATE.update(
            {
                "url": url,
                "connected": True,
                "gpu": data.get("gpu", "Kaggle GPU"),
                "model": data.get("model", "SDXL Turbo"),
            }
        )
        return {"ok": True, **KAGGLE_LIVE_STATE}
    except Exception as exc:
        KAGGLE_LIVE_STATE.update({"url": url, "connected": False, "gpu": "", "model": ""})
        raise HTTPException(status_code=502, detail=f"Could not reach Kaggle server: {exc}")


@app.post("/api/kaggle/generate-live")
def kaggle_generate_live(req: KaggleGenerateLiveRequest):
    import base64
    import json
    import time
    import urllib.request

    if not KAGGLE_LIVE_STATE.get("connected") or not KAGGLE_LIVE_STATE.get("url"):
        raise HTTPException(status_code=400, detail="Connect your Kaggle live tunnel URL first.")

    target = f"{KAGGLE_LIVE_STATE['url']}/generate"
    payload = json.dumps(req.model_dump()).encode("utf-8")
    http_req = urllib.request.Request(
        target,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(http_req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Kaggle generation failed: {exc}")

    img_bytes = base64.b64decode(data["image_base64"])
    scenes_dir = BASE_DIR.parent / "public" / "scenes"
    scenes_dir.mkdir(parents=True, exist_ok=True)
    filename = f"live_{int(time.time())}.jpg"
    out_path = scenes_dir / filename
    out_path.write_bytes(img_bytes)

    return {
        "ok": True,
        "filename": filename,
        "url": f"/scenes/{filename}",
        "seed": data.get("seed"),
        "elapsed_sec": data.get("elapsed_sec"),
        "width": data.get("width", req.width),
        "height": data.get("height", req.height),
    }


# --- Kaggle Live Story & Dialogue LLM Proxy (Qwen2.5-3B-Instruct) ---
KAGGLE_STORY_STATE: dict[str, Any] = {"url": "", "connected": False, "gpu": "", "model": ""}


@app.get("/api/kaggle/story/status")
def kaggle_story_status():
    return KAGGLE_STORY_STATE


@app.post("/api/kaggle/story/connect")
def kaggle_story_connect(req: KaggleConnectRequest):
    import json
    import urllib.request

    url = req.url.strip().rstrip("/")
    if not url.startswith("http"):
        raise HTTPException(status_code=400, detail="Enter a valid https://... tunnel URL from Kaggle.")
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        KAGGLE_STORY_STATE.update(
            {
                "url": url,
                "connected": True,
                "gpu": data.get("gpu", "Kaggle GPU"),
                "model": data.get("model", "Qwen2.5-3B-Instruct"),
            }
        )
        return {"ok": True, **KAGGLE_STORY_STATE}
    except Exception as exc:
        KAGGLE_STORY_STATE.update({"url": url, "connected": False, "gpu": "", "model": ""})
        raise HTTPException(status_code=502, detail=f"Could not reach Kaggle Story LLM server: {exc}")


@app.post("/api/kaggle/story/generate")
def kaggle_story_generate(req: StoryGenerateRequest):
    import json
    import urllib.request

    if not KAGGLE_STORY_STATE.get("connected") or not KAGGLE_STORY_STATE.get("url"):
        raise HTTPException(status_code=400, detail="Connect your Kaggle Story LLM tunnel URL first.")

    target = f"{KAGGLE_STORY_STATE['url']}/generate-story"
    payload = json.dumps(
        {
            "vibe": req.vibe,
            "custom_title": req.custom_title or "",
            "protagonist": req.protagonist,
            "rival_boy": req.rival_boy,
            "ex_boy": req.ex_boy,
            "setting": "Indian college campus hallway",
        }
    ).encode("utf-8")
    http_req = urllib.request.Request(
        target,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(http_req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            # Strip stray markdown bold/italic asterisks emitted by LLMs in labels/dialogue
            def _clean(obj):
                if isinstance(obj, str):
                    return obj.replace("**", "").strip()
                if isinstance(obj, list):
                    return [_clean(i) for i in obj]
                if isinstance(obj, dict):
                    return {k: _clean(v) for k, v in obj.items()}
                return obj
            return _clean(data)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Kaggle Story LLM generation failed: {exc}")
