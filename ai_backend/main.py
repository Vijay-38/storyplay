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


# --- Kaggle Live Story & Dialogue LLM Proxy (Gemma 2 9B / Qwen) ---
KAGGLE_STORY_STATE: dict[str, Any] = {"url": "", "connected": False, "gpu": "", "model": ""}
KAGGLE_TTS_STATE: dict[str, Any] = {"url": "", "connected": False, "gpu": "", "model": ""}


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
                "model": data.get("story_model") or data.get("model", "Gemma 2 9B"),
            }
        )
        # If this is the unified dual/triple Kaggle server, auto-connect Image Gen & TTS too!
        if data.get("image_model"):
            KAGGLE_LIVE_STATE.update(
                {
                    "url": url,
                    "connected": True,
                    "gpu": data.get("gpu", "Kaggle GPU"),
                    "model": data.get("image_model"),
                }
            )
        if data.get("tts_model"):
            KAGGLE_TTS_STATE.update(
                {
                    "url": url,
                    "connected": True,
                    "gpu": data.get("gpu", "Kaggle GPU"),
                    "model": data.get("tts_model"),
                }
            )
        return {
            "ok": True,
            **KAGGLE_STORY_STATE,
            "dual_image_connected": bool(data.get("image_model")),
            "tts_connected": bool(data.get("tts_model")),
        }
    except Exception as exc:
        KAGGLE_STORY_STATE.update({"url": url, "connected": False, "gpu": "", "model": ""})
        raise HTTPException(status_code=502, detail=f"Could not reach Kaggle Story LLM server: {exc}")


@app.post("/api/kaggle/generate-full-episode")
def kaggle_generate_full_episode(req: StoryGenerateRequest):
    """Generate a fresh episode with the live Story LLM AND fresh 9:16 scene images for every beat."""
    import base64
    import json
    import time
    import urllib.request

    if not KAGGLE_STORY_STATE.get("connected") or not KAGGLE_STORY_STATE.get("url"):
        raise HTTPException(status_code=400, detail="Connect your Kaggle Dual Server (or Story LLM) URL first.")

    # 1. Generate fresh story graph
    story_data = kaggle_story_generate(req)
    episode = story_data.get("episode")
    if not episode or not episode.get("nodes"):
        raise HTTPException(status_code=502, detail="Story LLM returned empty episode.")

    if not KAGGLE_LIVE_STATE.get("connected") or not KAGGLE_LIVE_STATE.get("url"):
        return {
            "ok": True,
            "elapsed_sec": story_data.get("elapsed_sec", 0),
            "images_generated": 0,
            "warning": "Image GPU not connected — used existing scene artwork.",
            "episode": episode,
        }

    # 2. Generate 7 DISTINCT 9:16 scene images (unique framing, angle & emotion per beat — no repeats!)
    ts = int(time.time())
    scenes_dir = BASE_DIR.parent / "public" / "scenes"
    scenes_dir.mkdir(parents=True, exist_ok=True)
    title = episode["meta"].get("title", "Campus Drama")
    vibe_text = req.vibe.replace("_", " ")

    scene_specs = [
        {
            "key": "opening_wide",
            "character": req.ex_boy,
            "prompt": f"wide establishing shot down a grand sunlit Indian college corridor, {title}, guy in black shirt laughing flirtatiously very close to girl in red top while students pass blurred in background, dramatic golden rays",
            "node_ids": ["intro_1"],
        },
        {
            "key": "shock_closeup",
            "character": req.protagonist,
            "prompt": f"extreme emotional close-up face shot, eyes wide in sudden shock and betrayal, parted lips, warm rim lighting in college hallway, {vibe_text}",
            "node_ids": ["intro_2", "choice_1"],
        },
        {
            "key": "excuse_twoshot",
            "character": req.ex_boy,
            "prompt": f"medium over-the-shoulder two-shot, guy shrugging defensively with sly half-smile while girl in red top leans on his arm smirking knowingly, college locker wall background",
            "node_ids": ["intro_3"],
        },
        {
            "key": "confront_tears",
            "character": req.protagonist,
            "prompt": f"dramatic tight portrait, glistening tear on cheek yet fierce determined expression, backlit golden window light, shallow depth of field",
            "node_ids": ["confront_1"],
        },
        {
            "key": "crush_rescue",
            "character": req.rival_boy,
            "prompt": f"cinematic side-angle medium shot, charming guy in crisp white shirt gently stepping forward holding out a notebook with a calm protective smile, blurred crowd staring behind him",
            "node_ids": ["rival_entry", "choice_2"],
        },
        {
            "key": "jealous_stare",
            "character": req.ex_boy,
            "prompt": f"intense low-angle close-up, guy turning sharply over his shoulder in shock and burning jealousy, jaw clenched, eyebrows furrowed, moody corridor contrast shadows",
            "node_ids": ["jealousy_beat"],
        },
        {
            "key": "finale_golden",
            "character": req.protagonist,
            "prompt": f"dreamy golden hour wide cinematic shot, girl smiling warmly with quiet confidence walking forward beside handsome guy in white shirt holding hands toward bright arched courtyard exit, lens flare",
            "node_ids": ["ending_crush"],
        },
    ]

    # Add stage-direction scene explanations so every beat builds suspense & curiosity
    scene_notes = {
        "intro_1": "12:15 PM · Golden sunlight fills the hallway — until something stops you cold.",
        "intro_2": "Your heart skips a beat. Every word you practiced suddenly vanishes.",
        "intro_3": "He shrugs too fast. Maya's smirk says this isn't the first time.",
        "confront_1": "Nearby students stop talking and turn to watch.",
        "rival_entry": "A hush falls over the corridor. The campus heartthrob just stepped in.",
        "jealousy_beat": "For the first time all semester, Rohan's smile disappears completely.",
        "ending_crush": "Everyone watches in silence as you step into golden hour — on your terms.",
        "ending_solo": "Pin-drop silence. Neither of them expected you to walk away smiling.",
    }
    for nid, note in scene_notes.items():
        if nid in episode["nodes"]:
            episode["nodes"][nid]["sceneNote"] = note

    generated_urls: dict[str, str] = {}
    t_img = time.time()
    for idx, spec in enumerate(scene_specs):
        payload = json.dumps(
            {
                "prompt": spec["prompt"],
                "character": spec["character"],
                "width": 768,
                "height": 1344,
                "steps": 8,
                "guidance_scale": 2.0,
                "seed": -1,
            }
        ).encode("utf-8")
        http_req = urllib.request.Request(
            f"{KAGGLE_LIVE_STATE['url']}/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(http_req, timeout=120) as resp:
            img_data = json.loads(resp.read().decode("utf-8"))
        filename = f"ep_{ts}_{idx}_{spec['key']}.jpg"
        (scenes_dir / filename).write_bytes(base64.b64decode(img_data["image_base64"]))
        url = f"/scenes/{filename}"
        generated_urls[spec["key"]] = url
        for nid in spec["node_ids"]:
            if nid in episode["nodes"]:
                episode["nodes"][nid]["scene"] = url

    if "opening" in generated_urls:
        episode["meta"]["coverScene"] = generated_urls["opening"]

    return {
        "ok": True,
        "elapsed_sec": round((story_data.get("elapsed_sec") or 0) + (time.time() - t_img), 2),
        "images_generated": len(generated_urls),
        "image_urls": list(generated_urls.values()),
        "episode": episode,
    }


class CustomTurnRequest(BaseModel):
    action: str
    character: str = "Rohan"
    context: str = "college hallway drama"
    current_scene: str = "/scenes/ananya_shocked.jpg"
    generate_image: bool = True


class TTSRequest(BaseModel):
    text: str
    speaker: str = "Ananya"


VOICE_MAP = {
    # Hindi Neural voices pronounce Roman-script Hinglish MUCH more warmly and naturally than en-IN!
    "Ananya": ("hi-IN-SwaraNeural", "+2%", "+4Hz"),
    "Maya": ("hi-IN-SwaraNeural", "+6%", "-3Hz"),
    "Ranbir": ("hi-IN-MadhurNeural", "-4%", "-5Hz"),
    "Rohan": ("hi-IN-MadhurNeural", "+4%", "+2Hz"),
    "": ("hi-IN-SwaraNeural", "-3%", "-2Hz"),
}


@app.post("/api/tts")
async def generate_tts(req: TTSRequest):
    """Synthesize emotional Indian Neural voiceover via Kaggle Indic Parler-TTS, falling back to edge-tts."""
    import base64
    import hashlib
    import json
    import urllib.request
    import edge_tts
    from fastapi.responses import FileResponse

    clean = req.text.replace("**", "").replace("…", "...").strip()
    if not clean:
        raise HTTPException(status_code=400, detail="Text is empty.")

    tts_dir = GENERATED_DIR / "tts"
    tts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Try emotional Indic Parler-TTS on connected Kaggle GPU first
    if KAGGLE_TTS_STATE.get("connected") and KAGGLE_TTS_STATE.get("url"):
        parler_key = hashlib.md5(f"parler|{req.speaker}|{clean}".encode("utf-8")).hexdigest()[:16]
        wav_path = tts_dir / f"{parler_key}.wav"
        if wav_path.exists():
            return FileResponse(str(wav_path), media_type="audio/wav", filename=wav_path.name)
        try:
            payload = json.dumps({"text": clean, "speaker": req.speaker}).encode("utf-8")
            http_req = urllib.request.Request(
                f"{KAGGLE_TTS_STATE['url']}/tts",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(http_req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if data.get("audio_base64"):
                wav_path.write_bytes(base64.b64decode(data["audio_base64"]))
                return FileResponse(str(wav_path), media_type="audio/wav", filename=wav_path.name)
        except Exception:
            pass

    # 2. Fallback to Hindi Neural edge-tts (unlimited, fast)
    voice, rate, pitch = VOICE_MAP.get(req.speaker, VOICE_MAP[""])
    key = hashlib.md5(f"{req.speaker}|{voice}|{clean}".encode("utf-8")).hexdigest()[:16]
    out_path = tts_dir / f"{key}.mp3"

    if not out_path.exists():
        try:
            communicate = edge_tts.Communicate(clean, voice=voice, rate=rate, pitch=pitch)
            await communicate.save(str(out_path))
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"TTS failed: {exc}")

    return FileResponse(str(out_path), media_type="audio/mpeg", filename=out_path.name)


@app.post("/api/kaggle/custom-turn")
def kaggle_custom_turn(req: CustomTurnRequest):
    """React live to a player's custom typed choice with AI-generated Hinglish dialogue + optional live 9:16 image."""
    import base64
    import json
    import time
    import urllib.request

    action = req.action.strip()
    if not action:
        raise HTTPException(status_code=400, detail="Custom choice text cannot be empty.")

    reply_line = f'Wait… "{action}"? Seriously, tumne yeh abhi bol diya?!'
    scene_url = req.current_scene
    live_image_created = False
    model_used = "local-fallback"

    # 1. Live Hinglish dialogue reaction from connected Story LLM (Gemma 2 9B)
    if KAGGLE_STORY_STATE.get("connected") and KAGGLE_STORY_STATE.get("url"):
        try:
            payload = json.dumps(
                {
                    "character": req.character,
                    "emotion": "shocked and dramatic",
                    "context": f"Player just chose: '{action}'. Scene context: {req.context}",
                }
            ).encode("utf-8")
            http_req = urllib.request.Request(
                f"{KAGGLE_STORY_STATE['url']}/generate-dialogue",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(http_req, timeout=25) as resp:
                dlg_data = json.loads(resp.read().decode("utf-8"))
            lines = dlg_data.get("lines") or []
            if lines:
                reply_line = str(lines[0]).replace("**", "").strip()
                model_used = KAGGLE_STORY_STATE.get("model", "Gemma 2 9B")
        except Exception:
            pass
    else:
        local_dlg = conv_model.generate_dialogue(
            character=req.character,
            emotion="shocked",
            context=action,
            num_suggestions=1,
        )
        if local_dlg.get("suggestions"):
            reply_line = local_dlg["suggestions"][0]["text"]
            model_used = local_dlg.get("engine_used", "PersonaDialogueNet")

    # 2. Live 9:16 scene image matching the exact custom situation
    if req.generate_image and KAGGLE_LIVE_STATE.get("connected") and KAGGLE_LIVE_STATE.get("url"):
        try:
            img_payload = json.dumps(
                {
                    "prompt": f"dramatic reaction scene in sunlit Indian college hallway after: {action}, expressive emotions, golden bokeh",
                    "character": req.character,
                    "width": 768,
                    "height": 1344,
                    "steps": 8,
                    "guidance_scale": 2.0,
                    "seed": -1,
                }
            ).encode("utf-8")
            img_req = urllib.request.Request(
                f"{KAGGLE_LIVE_STATE['url']}/generate",
                data=img_payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(img_req, timeout=45) as resp:
                img_data = json.loads(resp.read().decode("utf-8"))
            scenes_dir = BASE_DIR.parent / "public" / "scenes"
            scenes_dir.mkdir(parents=True, exist_ok=True)
            filename = f"live_turn_{int(time.time())}.jpg"
            (scenes_dir / filename).write_bytes(base64.b64decode(img_data["image_base64"]))
            scene_url = f"/scenes/{filename}"
            live_image_created = True
        except Exception:
            pass

    return {
        "ok": True,
        "speaker": req.character,
        "line": reply_line,
        "scene": scene_url,
        "live_image_created": live_image_created,
        "model_used": model_used,
    }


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
